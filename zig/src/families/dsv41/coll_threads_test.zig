//! tcp_host's gathers without a GPU: two ranks over TCP loopback with one thread a rank and with two
//! (TF_COLL_PROMPT_THREADS), on a stand-in for the HIP calls that runs a queued copy only when its rank looks at an event.
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");
const wire = @import("tcp_wire.zig");
const tcp_coll = @import("tcp_coll.zig");

const testing = std.testing;
const c = std.c;
const ms = std.time.ns_per_ms;

/// One rank's GPU: one queue in the order the calls came, a step of it run at each hipEventQuery. A copy that reads or
/// writes a buffer another call has reused by then moves wrong bytes, as on the GPU.
const FakeGpu = struct {
    driver: gpu.Driver = undefined,
    ops: [512]Op = undefined,
    head: usize = 0,
    tail: usize = 0,
    events: [80]bool = @splat(false),
    made: usize = 0,

    const Op = union(enum) { copy: struct { dst: [*]u8, src: [*]const u8, n: usize }, event: usize };
    const A = gpu.abi;
    threadlocal var mine: *FakeGpu = undefined;

    fn push(op: Op) A.Result {
        const f = mine;
        std.debug.assert(f.tail - f.head < f.ops.len);
        f.ops[f.tail % f.ops.len] = op;
        f.tail += 1;
        return 0;
    }
    fn step(f: *FakeGpu) void {
        if (f.head == f.tail) return;
        switch (f.ops[f.head % f.ops.len]) {
            .copy => |x| @memmove(x.dst[0..x.n], x.src[0..x.n]),
            .event => |i| f.events[i] = true,
        }
        f.head += 1;
    }
    fn drain(f: *FakeGpu) void {
        while (f.head != f.tail) f.step();
    }

    const F = struct {
        fn copy(dst: ?*anyopaque, src: ?*anyopaque, n: usize, _: A.Stream) callconv(.c) A.Result {
            return push(.{ .copy = .{ .dst = @ptrCast(dst.?), .src = @ptrCast(src.?), .n = n } });
        }
        fn malloc(p: *?*anyopaque, n: usize, _: c_uint) callconv(.c) A.Result {
            p.* = c.malloc(n);
            return 0;
        }
        fn free(p: ?*anyopaque) callconv(.c) A.Result {
            c.free(p);
            return 0;
        }
        fn streamCreate(s: *A.Stream, _: c_uint) callconv(.c) A.Result {
            s.* = @ptrFromInt(8);
            return 0;
        }
        fn stream(_: A.Stream) callconv(.c) A.Result {
            mine.drain();
            return 0;
        }
        fn wait(_: A.Stream, _: A.Event, _: c_uint) callconv(.c) A.Result {
            return 0; // (one queue: what is waited for is before it)
        }
        fn eventCreate(e: *A.Event, _: c_uint) callconv(.c) A.Result {
            mine.made += 1;
            e.* = @ptrFromInt(mine.made * 8);
            return 0;
        }
        fn eventDestroy(_: A.Event) callconv(.c) A.Result {
            return 0;
        }
        fn record(e: A.Event, _: A.Stream) callconv(.c) A.Result {
            const i = @intFromPtr(e.?) / 8;
            mine.events[i] = false;
            return push(.{ .event = i });
        }
        fn query(e: A.Event) callconv(.c) A.Result {
            mine.step();
            return if (mine.events[@intFromPtr(e.?) / 8]) 0 else A.error_not_ready;
        }
    };

    fn init(f: *FakeGpu) void {
        mine = f;
        const api = &f.driver.api;
        api.hipHostMalloc = F.malloc;
        api.hipHostFree = F.free;
        api.hipMemcpyDtoHAsync = F.copy;
        api.hipMemcpyHtoDAsync = F.copy;
        api.hipMemcpyDtoDAsync = F.copy;
        api.hipStreamCreateWithFlags = F.streamCreate;
        api.hipStreamDestroy = F.stream;
        api.hipStreamQuery = F.stream;
        api.hipStreamWaitEvent = F.wait;
        api.hipEventCreateWithFlags = F.eventCreate;
        api.hipEventDestroy = F.eventDestroy;
        api.hipEventRecord = F.record;
        api.hipEventQuery = F.query;
    }
};

const What = enum { whole, no_peer, peer_dies, abort };

const Rank = struct {
    rank: u32,
    port: u16,
    two: bool,
    what: What,
    err: ?anyerror = null,
    bad: usize = 0,
    shared: u64 = 0,
    ms: u64 = 0,
    close_ms: u64 = 0,

    // a follow-up's half, one whole block; full halves in 4 MiB pieces; the Engram sums; odd last pieces; a small one
    const sizes = [_]usize{ 272 * 20480, 20 << 20, 25 << 20, (4 << 20) - 16, (4 << 20) + 16, 673 * 20480, 300 << 10, (8 << 20) + 4, 6 << 20 };

    fn word(rank: usize, k: usize, i: usize) u32 {
        return @truncate((i +% 1) *% 0x9E3779B97F4A7C15 +% k *% 0x1234567 +% rank *% 0xABCDEF1 >> 7);
    }
    fn fill(buf: []u8, rank: usize, k: usize) void {
        for (std.mem.bytesAsSlice(u32, buf), 0..) |*w, i| w.* = word(rank, k, i);
    }
    fn wrong(buf: []const u8, rank: usize, k: usize) usize {
        var n: usize = 0;
        for (std.mem.bytesAsSlice(u32, buf), 0..) |w, i| n += @intFromBool(w != word(rank, k, i));
        return n;
    }

    fn run(r: *Rank) void {
        r.go() catch |e| {
            r.err = e;
        };
    }

    fn go(r: *Rank) !void {
        const a = std.heap.page_allocator;
        const f = try a.create(FakeGpu);
        defer a.destroy(f);
        f.* = .{};
        f.init();
        const s: tcp_coll.Settings = .{
            .data_port = r.port,
            .stripe = .{ 127, 0, 0, 1 },
            .opt = .{ .busy_poll_us = 0, .rto_min_us = 0, .progress_ns = 1000 * ms, .arrival_ns = 1500 * ms },
            .two_threads = r.two,
            .second_cpu = -1,
        };
        const t = try tcp_coll.openHost(a, &f.driver, r.rank, .{ .epoch = @splat(9), .addrs = @splat(.{ 127, 0, 0, 1 }), .links = 2, .settings = s }, 0);
        const g = t.coll_();
        var closed = false;
        defer if (!closed) g.close();
        const stream: gpu.Stream = .{ .d = &f.driver, .handle = @ptrFromInt(8) };
        const max = 25 << 20;
        // two gathers' buffers, as a chunk's halves have
        const mem = try a.alignedAlloc(u8, .@"16", 6 * max);
        defer a.free(mem);
        if (r.what == .no_peer and r.rank == 1) {
            var d: c.timespec = .{ .sec = 2, .nsec = 500 * ms };
            _ = c.nanosleep(&d, null);
            return;
        }
        // in the middle of a long run of gathers: this rank's are cancelled, or the peer's sockets go
        var ender: ?std.Thread = null;
        defer if (ender) |x| x.join();
        if (r.what == .abort and r.rank == 0 or r.what == .peer_dies and r.rank == 1) ender = try std.Thread.spawn(.{}, struct {
            fn run(x: coll.Coll, fds: [2]c.fd_t, what: What) void {
                var d: c.timespec = .{ .sec = 0, .nsec = 150 * ms };
                _ = c.nanosleep(&d, null);
                if (what == .abort) return x.abort(.cancelled);
                for (fds) |fd| _ = c.shutdown(fd, std.os.linux.SHUT.RDWR);
            }
        }.run, .{ g, t.w.fds, r.what });
        const rounds: usize = if (r.what == .whole) 2 else 400;
        // zipped as fillSplit does: a gather begins once the one before has ended, its recv read only after its own end
        var pend: ?struct { p: coll.Coll.Pending, k: usize, recv: []u8 } = null;
        const t0 = wire.monotonicNs();
        const failed: ?anyerror = blk: {
            for (0..rounds * sizes.len) |k| {
                const n = sizes[k % sizes.len];
                const half = mem[(k % 2) * 3 * max ..][0 .. 3 * max];
                const recv = half[max..][0 .. 2 * n];
                const in_place = k % 3 == 0;
                const send = if (in_place) recv[r.rank * n ..][0..n] else half[0..n];
                if (pend) |q| {
                    g.gatherEnd(q.p, stream) catch |e| break :blk e;
                    pend = null;
                    // (what the engine queues next reads recv behind the upload; here the queue is run to its end)
                    if (q.k % 4 == 1) {
                        f.drain();
                        r.check(q.recv, q.k);
                    }
                }
                f.drain(); // this half's own work
                fill(send, r.rank, k);
                const p = g.gatherBegin(.at(.prompt_attn, k % 40), @intFromPtr(send.ptr), @intFromPtr(recv.ptr), n, .u8, stream) catch |e| break :blk e;
                pend = .{ .p = p, .k = k, .recv = recv };
                if (k % 4 != 1) {
                    g.gatherEnd(p, stream) catch |e| break :blk e;
                    pend = null;
                    f.drain();
                    r.check(recv, k);
                }
            }
            if (pend) |q| {
                g.gatherEnd(q.p, stream) catch |e| break :blk e;
                f.drain();
                r.check(q.recv, q.k);
            }
            break :blk null;
        };
        r.ms = (wire.monotonicNs() - t0) / ms;
        if (ender) |x| x.join();
        ender = null;
        r.shared = t.second.moved + t.second.taken_back;
        const t1 = wire.monotonicNs();
        g.close();
        closed = true;
        r.close_ms = (wire.monotonicNs() - t1) / ms;
        if (failed) |e| return e;
    }

    fn check(r: *Rank, recv: []const u8, k: usize) void {
        const n = recv.len / 2;
        r.bad += wrong(@alignCast(recv[0..n]), 0, k) + wrong(@alignCast(recv[n..]), 1, k);
    }
};

fn pair(what: What, two: [2]bool) ![2]Rank {
    const S = struct {
        var next: u16 = 0;
    };
    const port = 26000 + @as(u16, @intCast(@mod(std.os.linux.getpid(), 90))) * 10 + S.next;
    S.next += 2;
    var r = [2]Rank{ .{ .rank = 0, .port = port, .two = two[0], .what = what }, .{ .rank = 1, .port = port, .two = two[1], .what = what } };
    const t = try std.Thread.spawn(.{}, Rank.run, .{&r[1]});
    r[0].run();
    t.join();
    return r;
}

test "a prompt's gathers with one thread and with two: every byte of both halves, zipped, in place and not" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    // (one rank alone with two: the bytes on the cables are the same, so its peer cannot tell; the handshake forbids it)
    for ([_][2]bool{ .{ false, false }, .{ true, true }, .{ true, false } }) |two| {
        const r = try pair(.whole, two);
        for (r, two) |x, on| {
            try testing.expectEqual(@as(?anyerror, null), x.err);
            try testing.expectEqual(@as(usize, 0), x.bad);
            // pieces of 4 MiB and more: 1 + 5 + 6 + 0 + 1 + 3 + 0 + 2 + 1, twice
            try testing.expectEqual(@as(u64, if (on) 38 else 0), x.shared);
        }
    }
}

test "a gather whose peer never comes, dies or that is cancelled ends in time, with one thread and with two" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]bool{ false, true }) |two| {
        for ([_]struct { What, anyerror }{ .{ .no_peer, error.Timeout }, .{ .peer_dies, error.PeerLost }, .{ .abort, error.Aborted } }) |x| {
            const r = try pair(x[0], .{ two, two });
            try testing.expectEqual(@as(?anyerror, x[1]), r[0].err);
            try testing.expect(r[1].err != null or x[0] == .no_peer);
            for (r) |k| try testing.expect(k.ms < 2400 and k.close_ms < 1000 and k.bad == 0);
            if (x[0] != .no_peer) try testing.expect(r[0].ms >= 100 and (r[0].shared > 0) == two);
        }
    }
}
