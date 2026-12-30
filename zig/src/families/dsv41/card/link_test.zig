//! link_core.zig over loopback, a CPU thread playing each rank's GPUs (link_play.zig). A relay on each cable between the
//! ranks cuts, delays, splits, stalls or alters the bytes. Run by zig build test-dsv41-card.
const std = @import("std");
const slab = @import("slab.zig");
const net = @import("../link.zig");
const core = @import("link_core.zig");
const play = @import("link_play.zig");
const Core = core.Core;
const c = std.c;
const t = std.testing;
pub const ms = std.time.ns_per_ms;
pub const home: [4]u8 = .{ 127, 0, 0, 1 };

var next_port: u16 = 0; // (four ports a pair)
pub fn ports() u16 {
    if (next_port == 0) next_port = 22000 + @as(u16, @intCast(core.monotonicNs() / 1000 % 9000));
    next_port += 8;
    return next_port;
}

/// One rank: its slab, its link, what it runs on them, and how that ended.
const Rank = struct {
    rank: u32,
    port: u16,
    cables: usize = 2,
    wait_ns: u64 = 2000 * ms,
    progress_ns: u64 = 1000 * ms,
    open_s: u32 = 5,
    identity: []const u8 = "build=1 plan=a",
    /// what to run; soak's arguments
    job: *const fn (*Rank, *Core, slab.Slab) anyerror!void = soak,
    epoch: u32 = 1,
    rounds: usize = 3,
    seed: u64 = 1,
    result: anyerror!void = error.NeverRan,
    opened: bool = false,
    open_ns: u64 = 0,
    /// after the job
    fault: ?slab.Fault = null,
    took_ns: u64 = 0,
    ended_at: u64 = 0,
    close_ns: u64 = 0,

    fn run(r: *Rank) void {
        r.result = r.go();
    }

    fn go(r: *Rank) !void {
        var mem = try slab.Slab.map();
        defer mem.unmap();
        mem.init(r.rank, r.wait_ns);
        const t_open = core.monotonicNs();
        defer if (!r.opened) {
            r.open_ns = core.monotonicNs() - t_open;
        };
        const l = try Core.open(std.heap.page_allocator, t.io, mem, .{ .rank = r.rank, .ip = home, .ip2 = if (r.cables == 2) home else null, .port = r.port, .open_s = r.open_s, .progress_ns = r.progress_ns, .identity = r.identity });
        r.opened = true;
        defer {
            const t0 = core.monotonicNs();
            l.close();
            r.close_ns = core.monotonicNs() - t0;
        }
        const t0 = core.monotonicNs();
        defer {
            r.ended_at = core.monotonicNs();
            r.took_ns = r.ended_at - t0;
            r.fault = mem.fault(.link);
        }
        return r.job(r, l, mem);
    }

    fn soak(r: *Rank, l: *Core, mem: slab.Slab) !void {
        return play.soak(r.rank, .{ .mem = mem, .link = l }, r.epoch, r.rounds, r.seed);
    }
};

fn pair(a: *Rank, b: *Rank) !void {
    const th = try std.Thread.spawn(.{}, Rank.run, .{b});
    a.run();
    th.join();
}

/// One cable: both of rank 1's sockets go through it to rank 0's.
pub const Relay = struct {
    port: u16 = 0, // rank 1's; rank 0 listens on `to`
    to: u16 = 0,
    /// at byte `at` of direction `way` (0: rank 0 to 1) of the sockets that carry it, hellos included
    act: enum { none, cut, stall, hush, flip, late } = .none,
    way: u1 = 0,
    at: u64 = 0,
    /// (stall: the whole cable falls silent there; hush: only that way)
    /// pieces of at most this many bytes, and a pause now and then
    piece: usize = 65536,
    pauses: bool = false,
    late_ns: u64 = 300 * ms,
    /// the relay's own end, whatever it waits for
    limit_ns: u64 = 60 * std.time.ns_per_s,
    acted: bool = false,
    acted_at: u64 = 0,
    err: ?anyerror = null,

    pub fn run(r: *Relay) void {
        r.go() catch |e| {
            r.err = e;
        };
    }

    fn go(r: *Relay) !void {
        var s: [4]net.Link = undefined; // to rank 0: 0, 1; from rank 1: 2, 3
        var ears: [2]c.fd_t = undefined;
        try core.listen(home, r.port, &ears);
        defer for (ears) |fd| {
            _ = c.close(fd);
        };
        for (0..2) |i| s[i] = try net.Link.connect(t.io, home, r.to + @as(u16, @intCast(i)), 5);
        for (0..2) |i| s[2 + i] = .{ .fd = try core.accept(ears[i], core.monotonicNs() + 5000 * ms) };
        defer for (&s) |*x| x.close();
        var prng = std.Random.DefaultPrng.init(r.at +% r.piece);
        const random = prng.random();
        var buf: [65536]u8 = undefined;
        var moved: [2]u64 = .{ 0, 0 }; // on the way's own socket
        var ended: [4]bool = @splat(false);
        const t0 = core.monotonicNs();
        while (core.monotonicNs() - t0 < r.limit_ns) {
            var p: [4]c.pollfd = undefined;
            for (&p, s) |*x, l| x.* = .{ .fd = l.fd, .events = c.POLL.IN, .revents = 0 };
            for (&p, ended) |*x, e| if (e) {
                x.fd = -1;
            };
            if (c.poll(&p, 4, 1000) <= 0) continue;
            for (p, 0..) |x, i| {
                if (x.revents == 0) continue;
                const n = c.recv(s[i].fd, &buf, 1 + random.uintLessThan(usize, r.piece), c.MSG.DONTWAIT);
                if (n < 0 and c.errno(n) == .AGAIN) continue;
                if (n <= 0) { // a rank is gone when both of its sockets have ended (the last bytes may be on the other)
                    ended[i] = true;
                    if (ended[i ^ 1]) return;
                    continue;
                }
                const len: usize = @intCast(n);
                const way: u1 = if (i < 2) 0 else 1;
                var out = len;
                if (i % 2 == way) {
                    if (r.act != .none and way == r.way and !r.acted and moved[way] + len > r.at) {
                        r.acted = true;
                        r.acted_at = core.monotonicNs();
                        const k: usize = @intCast(r.at - moved[way]);
                        switch (r.act) {
                            .flip => buf[k] ^= 0x40,
                            .late => core.sleepNs(r.late_ns),
                            else => out = k,
                        }
                    }
                    moved[way] += len;
                }
                var done: usize = 0;
                while (done < out) {
                    const to = s[(i + 2) % 4].fd;
                    const w = c.send(to, buf[done..].ptr, out - done, c.MSG.NOSIGNAL | c.MSG.DONTWAIT);
                    if (w < 0 and c.errno(w) == .AGAIN) {
                        if (core.monotonicNs() - t0 >= r.limit_ns) return error.RelayTooLong;
                        var q = [1]c.pollfd{.{ .fd = to, .events = c.POLL.OUT, .revents = 0 }};
                        _ = c.poll(&q, 1, 20);
                        continue;
                    }
                    if (w <= 0) return;
                    done += @intCast(w);
                }
                if (r.acted and r.act == .cut) return;
                if (r.acted and r.act == .hush and i % 2 == way and way == r.way) ended[i] = true;
                if (r.acted and r.act == .stall) { // silent, and open, until a rank gives up
                    var gone = false;
                    while (!gone and core.monotonicNs() - t0 < r.limit_ns) {
                        for (s) |l| gone = gone or l.peerGone();
                        // (a rank that shut down with bytes still queued shows as an error event only)
                        for (&p) |*q| q.* = .{ .fd = q.fd, .events = rdhup, .revents = 0 };
                        if (c.poll(&p, 4, 5) > 0) gone = true;
                    }
                    return;
                }
                if (r.pauses and random.uintLessThan(u32, 16) == 0) core.sleepNs(random.uintLessThan(u64, 300 * std.time.ns_per_us));
            }
        }
        return error.RelayTooLong;
    }
};
const rdhup: i16 = 0x2000; // POLLRDHUP

/// rank 1's cable k over relays[k]
pub fn through(relays: []Relay, a: *Rank, b: *Rank) !void {
    var th: [2]std.Thread = undefined;
    for (relays, 0..) |*r, k| {
        r.to = a.port + @as(u16, @intCast(2 * k));
        r.port = b.port + @as(u16, @intCast(2 * k));
        th[k] = try std.Thread.spawn(.{}, Relay.run, .{r});
    }
    a.cables = relays.len;
    b.cables = relays.len;
    try pair(a, b);
    for (th[0..relays.len]) |x| x.join();
}

/// (Time limits count from what the relay did, and leave room: with few cores the spinning threads of both ranks share
/// them, and a round alone may take a second. What ended a rank is in its fault, not in the time.)
fn show(k: usize, a: *const Rank, b: *const Rank, acted_at: u64) void {
    for ([_]*const Rank{ a, b }) |r| std.debug.print("case {d}, rank {d}: {any}, {any}, {d} ms, {d} ms after the relay's act, close {d} ms\n", .{ k, r.rank, r.result, r.fault, r.took_ns / ms, (r.ended_at -| acted_at) / ms, r.close_ns / ms });
}

/// Expected failures: their lines are not the test's result.
pub fn quiet() std.log.Level {
    const level = t.log_level;
    t.log_level = .err;
    return level;
}

test "2,000 rounds of random shapes over the epoch's wrap, and states between them, byte for byte, on two cables; 500 on one" {
    for ([_]usize{ 2, 1 }, [_]usize{ 2000, 500 }) |cables, rounds| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port, .cables = cables, .epoch = 0xffffffff - 400, .rounds = rounds, .seed = 11 };
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        try a.result;
        try b.result;
    }
}

test "over the rewrite of all flags at a multiple of 2^30" {
    const port = ports();
    var a: Rank = .{ .rank = 0, .port = port, .epoch = (1 << 30) - 20, .rounds = 40, .seed = 12 };
    var b = a;
    b.rank = 1;
    try pair(&a, &b);
    try a.result;
    try b.result;
}

test "messages in pieces, with pauses, on one cable, either of two, or both" {
    const Case = struct { piece: [2]usize, cables: usize, rounds: usize };
    for ([_]Case{
        .{ .piece = .{ 40, 0 }, .cables = 1, .rounds = 1 },
        .{ .piece = .{ 1500, 0 }, .cables = 1, .rounds = 10 },
        .{ .piece = .{ 40, 65536 }, .cables = 2, .rounds = 1 },
        .{ .piece = .{ 1500, 65536 }, .cables = 2, .rounds = 10 },
        .{ .piece = .{ 65536, 1500 }, .cables = 2, .rounds = 10 },
        .{ .piece = .{ 9000, 9000 }, .cables = 2, .rounds = 40 },
    }) |x| {
        var a: Rank = .{ .rank = 0, .port = ports(), .rounds = x.rounds, .seed = x.piece[0] };
        var b: Rank = .{ .rank = 1, .port = ports(), .rounds = x.rounds, .seed = x.piece[0] };
        if (x.piece[0] == 40) { // (headers in several pieces; one round without states)
            a.job = small;
            b.job = small;
        }
        var relays: [2]Relay = undefined;
        for (&relays, x.piece) |*r, p| r.* = .{ .piece = p, .pauses = p > 40 and p < 65536 };
        try through(relays[0..x.cables], &a, &b);
        try a.result;
        try b.result;
    }
}

fn small(r: *Rank, l: *Core, mem: slab.Slab) !void {
    return play.round(r.rank, .{ .mem = mem, .link = l }, &play.desc(1, 3, true), .{});
}

fn few(r: *Rank, l: *Core, mem: slab.Slab) !void {
    for (1..4) |e| try play.round(r.rank, .{ .mem = mem, .link = l }, &play.desc(@intCast(e), 4, true), .{});
}

/// Bytes on cable k's socket of one way before message i of few()'s first round, the opening's included.
fn before(way: u1, k: usize, i: usize) u64 {
    const d = play.desc(1, 4, true);
    var n: u64 = @sizeOf(core.Hello) + if (k == 0) @as(u64, @sizeOf(core.Accepted)) else 0;
    for (0..i) |j| {
        const m = (if (way == 0) slab.toRank1(&d, j) else slab.toRank0(&d, j)) orelse break;
        const h = core.half(m.len(), 2, k);
        n += @sizeOf(slab.Wire) + h.hi - h.lo;
    }
    return n;
}

test "either cable's connection that ends anywhere ends both ranks at once" {
    const level = quiet();
    defer t.log_level = level;
    var prng = std.Random.DefaultPrng.init(3);
    for (0..40) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2 % 2;
        const hello = before(way, cable, 0);
        // (not the third round's last taps: nobody waits for anything after them)
        const at = if (k < 4) k * 1000 else hello + prng.random().uintLessThan(u64, 2 * (before(way, cable, 1000) - hello));
        var a: Rank = .{ .rank = 0, .port = ports(), .job = few };
        var b: Rank = .{ .rank = 1, .port = ports(), .job = few };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .cut, .way = way, .at = at };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expect(relays[cable].acted);
        for ([_]*Rank{ &a, &b }) |r| {
            try t.expectEqual(k >= 4, r.opened);
            if (k < 4) {
                try t.expect(if (r.result) |_| false else |_| true);
                continue;
            }
            try t.expectError(error.PeerLost, r.result);
            try t.expectEqual(slab.Why.peer, r.fault.?.why);
            try t.expect(r.ended_at -| relays[cable].acted_at < 1000 * ms and r.close_ns < 1000 * ms);
        }
    }
}

test "either cable that falls silent anywhere ends both ranks within the limits" {
    const level = quiet();
    defer t.log_level = level;
    var prng = std.Random.DefaultPrng.init(4);
    for (0..16) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2 % 2;
        const hello = before(way, cable, 0);
        const at = hello + prng.random().uintLessThan(u64, 2 * (before(way, cable, 1000) - hello));
        var a: Rank = .{ .rank = 0, .port = ports(), .job = few, .wait_ns = 400 * ms, .progress_ns = 400 * ms };
        var b = a;
        b.rank = 1;
        b.port = ports();
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .stall, .way = way, .at = at };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expect(relays[cable].acted);
        for ([_]*Rank{ &a, &b }) |r| {
            try t.expect(if (r.result) |_| false else |_| true);
            try t.expect(r.fault.?.why == .timeout or r.fault.?.why == .peer);
            try t.expect(r.ended_at -| relays[cable].acted_at < 1800 * ms and r.close_ns < 1000 * ms);
        }
        try t.expect(a.fault.?.why == .timeout or b.fault.?.why == .timeout);
    }
}

test "a half that does not follow the other is given up after progress_ns, not after a GPU's wait; its flag stays down" {
    const level = quiet();
    defer t.log_level = level;
    for (0..4) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2;
        const i = 5 + @as(usize, way); // B of layer 2 (rank 1's first message is Engram's)
        const Watch = struct {
            var up: bool = false;
            fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
                defer if (r.seed == 1) {
                    up = mem.isUp(slab.flagAt(if (r.rank == 1) .pub_x else .r1, 1, 2), 1);
                };
                return few(r, l, mem);
            }
        };
        const receiver: u32 = 1 - @as(u32, way);
        var a: Rank = .{ .rank = 0, .port = ports(), .job = Watch.job, .wait_ns = 5000 * ms, .progress_ns = 200 * ms, .seed = @intFromBool(receiver == 0) };
        var b = a;
        b.rank = 1;
        b.port = ports();
        b.seed = @intFromBool(receiver == 1);
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .hush, .way = way, .at = before(way, cable, i) };
        try through(&relays, &a, &b);
        const r, const s = if (receiver == 0) .{ &a, &b } else .{ &b, &a };
        try t.expectError(error.Timeout, r.result);
        try t.expectEqual(slab.Fault{ .why = .timeout, .at = if (receiver == 1) .pub_x else .r1, .group = 1, .layer = 2 }, r.fault.?);
        try t.expect(!Watch.up);
        try t.expectError(error.PeerLost, s.result);
        try t.expect(r.took_ns >= 200 * ms and a.took_ns < 2500 * ms and b.took_ns < 2500 * ms);
    }
}

test "a half that is late by less than progress_ns costs only the time" {
    for (0..4) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2;
        var a: Rank = .{ .rank = 0, .port = ports(), .job = few };
        var b: Rank = .{ .rank = 1, .port = ports(), .job = few };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .late, .way = way, .at = before(way, cable, 7) + 5 * k };
        try through(&relays, &a, &b);
        try t.expect(relays[cable].acted);
        try a.result;
        try b.result;
        try t.expect(a.took_ns >= 300 * ms);
    }
}

test "a header with any byte wrong is a mismatch that names its message, and its flag stays down" {
    const level = quiet();
    defer t.log_level = level;
    for (0..@sizeOf(slab.Wire)) |k| {
        const way: u1 = @intCast(k % 2);
        const i = 5 + @as(usize, way); // B of layer 2 (rank 1's first message is Engram's)
        const cable = k / 2 % 2;
        const Watch = struct {
            var up: bool = false;
            fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
                defer if (r.seed == 1) {
                    up = mem.isUp(slab.flagAt(if (r.rank == 1) .pub_x else .r1, 1, 2), 1);
                };
                return few(r, l, mem);
            }
        };
        const receiver: u32 = 1 - @as(u32, way);
        var a: Rank = .{ .rank = 0, .port = ports(), .job = Watch.job, .seed = @intFromBool(receiver == 0) };
        var b: Rank = .{ .rank = 1, .port = ports(), .job = Watch.job, .seed = @intFromBool(receiver == 1) };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .flip, .way = way, .at = before(way, cable, i) + k };
        try through(&relays, &a, &b);
        const r, const s = if (receiver == 0) .{ &a, &b } else .{ &b, &a };
        try t.expectError(error.Mismatch, r.result);
        try t.expectEqual(slab.Fault{ .why = .mismatch, .at = if (receiver == 1) .pub_x else .r1, .group = 1, .layer = 2 }, r.fault.?);
        try t.expect(!Watch.up);
        try t.expectError(error.PeerLost, s.result);
        try t.expect(a.took_ns < 2000 * ms and b.took_ns < 2000 * ms);
    }
}

test "ranks of different builds, settings or limits refuse each other" {
    const level = quiet();
    defer t.log_level = level;
    for (0..6) |k| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port };
        var b: Rank = .{ .rank = 1, .port = port };
        switch (k) {
            0 => b.identity = "build=2 plan=a",
            1 => b.identity = "build=1",
            4 => a.cables = 1,
            5 => b.cables = 1,
            2 => b.wait_ns += 1000 * ms,
            else => b.progress_ns += 1000 * ms,
        }
        try pair(&a, &b);
        try t.expectError(error.Mismatch, a.result);
        try t.expectError(error.Mismatch, b.result);
    }
}

test "a hello wrong for one rank only: neither opens" {
    const level = quiet();
    defer t.log_level = level;
    for (0..4) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2;
        var a: Rank = .{ .rank = 0, .port = ports(), .open_s = 1, .job = few };
        var b: Rank = .{ .rank = 1, .port = ports(), .open_s = 1, .job = few };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .flip, .way = way, .at = 20 }; // (in the text)
        try through(&relays, &a, &b);
        try t.expect(relays[cable].acted and !a.opened and !b.opened);
        const refuses, const other = if (way == 0) .{ &b, &a } else .{ &a, &b };
        try t.expectError(error.Mismatch, refuses.result);
        try t.expect(if (other.result) |_| false else |_| true);
        if (cable == 1) try t.expectError(error.PeerLost, other.result);
    }
}

test "open_s is for the whole opening: cable 1's hello late, cable 2's never" {
    const level = quiet();
    defer t.log_level = level;
    var a: Rank = .{ .rank = 0, .port = ports() };
    var b: Rank = .{ .rank = 1, .port = ports(), .open_s = 2 };
    var relays: [2]Relay = .{ .{ .act = .late, .late_ns = 1200 * ms }, .{ .act = .hush } };
    try through(&relays, &a, &b);
    try t.expect(relays[0].acted and relays[1].acted);
    try t.expectError(error.Timeout, b.result);
    try t.expect(b.open_ns >= 2000 * ms and b.open_ns < 3000 * ms);
    try t.expectError(error.PeerLost, a.result);
}

test "a cable that drops the connection's first packet: open_s; and no connection there: accept does not block" {
    const level = quiet();
    defer t.log_level = level;
    var b: Rank = .{ .rank = 1, .port = ports(), .cables = 1, .open_s = 1 };
    var ears: [2]c.fd_t = undefined;
    try core.listen(home, b.port, &ears);
    defer for (ears) |fd| {
        _ = c.close(fd);
    };
    try t.expectEqual(c.E.AGAIN, c.errno(c.accept(ears[0], null, null)));
    try t.expectError(error.PeerNeverLinked, core.accept(ears[0], core.monotonicNs() + 20 * ms));
    // a full queue of connections nobody takes: the kernel drops the next one's packets
    var fill: [4]c.fd_t = undefined;
    const to: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, b.port), .addr = @bitCast(home) };
    for (&fill) |*fd| {
        fd.* = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.NONBLOCK, 0);
        _ = c.connect(fd.*, @ptrCast(&to), @sizeOf(c.sockaddr.in));
    }
    defer for (fill) |fd| {
        _ = c.close(fd);
    };
    b.run();
    try t.expectError(error.ConnectFailed, b.result);
    try t.expect(b.open_ns >= 1000 * ms and b.open_ns < 3000 * ms);
}

/// Rank 0 pushes more than the sockets hold; rank 1 reads none of it until rank 0 is done.
const Deaf = struct {
    var done: std.atomic.Value(bool) = .init(false);
    fn job(r: *Rank, l: *Core, _: slab.Slab) !void {
        if (r.rank == 0) {
            defer done.store(true, .release);
            const big = try std.heap.page_allocator.alloc(u8, 64 << 20);
            defer std.heap.page_allocator.free(big);
            @memset(big, 1);
            return l.push(.{ .kind = .state }, big);
        }
        const t0 = core.monotonicNs();
        while (!done.load(.acquire) and core.monotonicNs() - t0 < 10_000 * ms) core.sleepNs(ms);
    }
};

test "a message begun that the peer stops reading: progress_ns, not a GPU's wait too" {
    const level = quiet();
    defer t.log_level = level;
    const port = ports();
    var a: Rank = .{ .rank = 0, .port = port, .job = Deaf.job, .wait_ns = 3000 * ms, .progress_ns = 200 * ms };
    var b = a;
    b.rank = 1;
    Deaf.done.store(false, .release);
    try pair(&a, &b);
    try b.result;
    try t.expectError(error.CollectiveFailed, a.result);
    try t.expectEqual(slab.Fault{ .why = .timeout, .at = .state }, a.fault.?);
    try t.expect(a.took_ns >= 200 * ms and a.took_ns < 2500 * ms);
}

test "the relay ends at its limit though the rank it sends to reads nothing" {
    const level = quiet();
    defer t.log_level = level;
    var a: Rank = .{ .rank = 0, .port = ports(), .job = Deaf.job, .progress_ns = 5000 * ms };
    var b: Rank = .{ .rank = 1, .port = ports(), .job = Deaf.job, .progress_ns = 5000 * ms };
    var relays: [1]Relay = .{.{ .limit_ns = 1000 * ms }};
    Deaf.done.store(false, .release);
    try through(&relays, &a, &b);
    try t.expectEqual(error.RelayTooLong, relays[0].err.?);
    try t.expectError(error.CollectiveFailed, a.result);
    try t.expectEqual(slab.Why.peer, a.fault.?.why);
    try t.expect(a.took_ns < 3000 * ms);
}

/// Four threads of rank 0 give up at once, each for its own reason; then (seed 2) after another writer's fault.
const Race = struct {
    const whys = [_]slab.Why{ .timeout, .mismatch, .peer, .driver };
    var go: std.atomic.Value(bool) = .init(false);
    var wrote: [4]bool = undefined;
    fn one(l: *Core, n: usize) void {
        while (!go.load(.acquire)) std.atomic.spinLoopHint();
        wrote[n] = l.giveUp(n % 2, whys[n], .{ .kind = .x, .layer = @intCast(n) });
    }
    fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
        if (r.rank == 1) return;
        go.store(false, .release);
        if (r.seed == 2) mem.fail(.igpu, first_fault);
        var th: [4]std.Thread = undefined;
        for (&th, 0..) |*x, n| x.* = try std.Thread.spawn(.{}, one, .{ l, n });
        go.store(true, .release);
        for (th) |x| x.join();
    }
};

test "threads that give up together: one writes the fault and may log it; a socket's end after another writer's fault is .stopped" {
    const level = quiet();
    defer t.log_level = level;
    for (0..40) |k| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port, .job = Race.job, .seed = 1 + k % 2 };
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        try a.result;
        try b.result;
        try t.expectEqual(1, std.mem.count(bool, &Race.wrote, &.{true}));
        const n = std.mem.indexOfScalar(bool, &Race.wrote, true).?;
        try t.expectEqual(n, a.fault.?.layer);
        try t.expectEqual(if (a.seed == 2 and n >= 2) slab.Why.stopped else Race.whys[n], a.fault.?.why);
    }
}

const first_fault: slab.Fault = .{ .why = .data, .at = .engram, .group = 1, .layer = 9 };
var host_fault: ?slab.Fault = null;

/// Rank 0 raises nothing (seed 1), closes in the round (2), has another writer's fault (3), or that with the
/// link's line already taken (4); rank 1 plays on.
fn hold(r: *Rank, l: *Core, mem: slab.Slab) !void {
    const d = play.desc(1, 4, true);
    if (r.rank == 1) return play.round(1, .{ .mem = mem, .link = l }, &d, .{});
    mem.publish(d);
    try l.begin(&d);
    if (r.seed == 2) {
        core.sleepNs(20 * ms);
        return; // close() while both threads are in the round
    }
    if (r.seed == 4) mem.fail(.link, first_fault);
    if (r.seed >= 3) mem.fail(.host, .{ .why = .driver });
    defer if (r.seed >= 3) {
        host_fault = mem.fault(.host);
    };
    return l.finish();
}

/// A fault at a round's first wait: which thread sees the end first is chance, and so whether it stands at x or a partial of
/// layer 0, or at the Engram rows of layer 1, which go before all partials.
fn first(f: slab.Fault) bool {
    return f.group == 0 and switch (f.at) {
        .pub_x, .r1 => f.layer == 0,
        .engram => f.layer == slab.engram_at[0],
        else => false,
    };
}

test "a flag that never comes, a close in the round and another writer's fault end both ranks" {
    const level = quiet();
    defer t.log_level = level;
    for (1..5) |k| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port, .job = hold, .seed = k, .wait_ns = 150 * ms, .progress_ns = 100 * ms };
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        errdefer show(k, &a, &b, 0);
        switch (k) {
            1 => { // (both ranks wait for a flag here, no GPU does: the one that began first gives up first, and ends the
                // other, which may then have waited less than the limit)
                try t.expect(a.fault.?.why == .timeout or b.fault.?.why == .timeout);
                for ([_]*Rank{ &a, &b }) |r| {
                    try t.expect(r.fault.?.why == .timeout or r.fault.?.why == .peer);
                    try t.expect(r.took_ns < 2000 * ms and (r.fault.?.why == .peer or r.took_ns >= 250 * ms));
                }
                for ([_]*Rank{ &a, &b }) |r| try t.expect(first(r.fault.?));
                continue;
            },
            2 => try a.result,
            else => {
                try t.expectError(error.CollectiveFailed, a.result);
                try t.expectEqual(slab.Fault{ .why = .driver }, host_fault.?); // the cause, untouched
                if (k == 4) {
                    try t.expectEqual(first_fault, a.fault.?);
                } else try t.expect(a.fault.?.why == .stopped and first(a.fault.?));
            },
        }
        try t.expect(a.close_ns < 1000 * ms and b.close_ns < 1000 * ms and b.took_ns < 2000 * ms);
        try t.expectError(error.PeerLost, b.result);
        try t.expect(b.fault.?.why == .peer and first(b.fault.?));
    }
}

test "nobody comes: open ends by itself" {
    var mem = try slab.Slab.map();
    defer mem.unmap();
    mem.init(0, ms);
    try t.expectError(error.PeerNeverLinked, Core.open(t.allocator, t.io, mem, .{ .rank = 0, .ip = home, .ip2 = home, .port = ports(), .open_s = 1, .progress_ns = ms }));
}

test "between rounds the threads use no core" {
    const Idle = struct {
        var used: u64 = 0;
        fn cpu() u64 {
            var ts: c.timespec = undefined;
            _ = c.clock_gettime(c.CLOCK.PROCESS_CPUTIME_ID, &ts);
            return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        }
        fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
            const e: play.End = .{ .mem = mem, .link = l };
            try play.round(r.rank, e, &play.desc(1, 2, true), .{});
            core.sleepNs(50 * ms); // (the other rank's end of the round)
            const at_start = cpu();
            core.sleepNs(300 * ms);
            if (r.rank == 0) used = cpu() - at_start;
            core.sleepNs(50 * ms);
            try play.round(r.rank, e, &play.desc(2, 2, true), .{});
        }
    };
    const port = ports();
    var a: Rank = .{ .rank = 0, .port = port, .job = Idle.job };
    var b: Rank = .{ .rank = 1, .port = port, .job = Idle.job };
    try pair(&a, &b);
    try a.result;
    try b.result;
    try t.expect(Idle.used < 10 * ms); // eight link threads, 300 ms
}
