//! The ranks' second connection, without the engine's types: std, slab.zig and ../link.zig only, so its tests and
//! card_link_main.zig build without a GPU module. link.zig hands it out as api.Link.
//!
//! ONE CABLE, TWO SOCKETS. Port `port` carries rank 0's messages, port + 1 rank 1's, both over `ip`'s cable. A message
//! moves on one thread at each end, and there the packets' and copies' work on that core is the limit (about 1.3 GB/s a
//! TCP stream measured on the pair, against 3.6 on the cable), so a second cable helps only with a second pair of threads
//! (card_link_main.zig measures that with --ip2). A socket for each direction: the sender's copy holds its socket's lock,
//! which on a shared socket would hold up the arrivals. Both on the same cable: the receiver's busy poll serves the whole
//! interface, so it also takes in the acknowledgements the sender waits for.
//!
//! THREADS. Between rounds both sleep in a futex, which begin() wakes: that is before the round's first GPU launch, so
//! the wake (woke_ns) hides behind the embedding and layer 0. In a round neither sleeps: the sender spins on the slab's
//! flag, the receiver on its socket with SO_BUSY_POLL.
//!
//! LIMITS. A flag, and a message's first byte: head.wait_ns + progress_ns, so that the GPU's wait for the same thing, on
//! either rank, ends first and names the cause. A message begun: progress_ns without a byte moved. Whoever gives up shuts
//! both sockets down, which ends the peer at once.
const std = @import("std");
const slab = @import("slab.zig");
const net = @import("../link.zig");
const c = std.c;
const linux = std.os.linux;

extern "c" fn sendmsg(fd: c.fd_t, msg: *const linux.msghdr, flags: u32) isize;
extern "c" fn recvmsg(fd: c.fd_t, msg: *linux.msghdr, flags: u32) isize;

/// (coll.Error's members)
pub const Error = error{ CollectiveFailed, PeerLost, Timeout, Mismatch, Aborted };

pub const Options = struct {
    rank: u32,
    ip: [4]u8,
    port: u16, // and port + 1
    open_s: u32 = 60,
    progress_ns: u64,
    send_cpu: ?u16 = null,
    recv_cpu: ?u16 = null,
    /// The build and its settings as space-separated key=value pairs; both ranks' must be equal.
    identity: []const u8 = "",
};

pub fn monotonicNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// What each rank sends first on its own socket, always whole.
pub const Hello = extern struct {
    magic: u32 = slab.magic,
    version: u32 = hello_version,
    rank: u32,
    len: u32 = 0,
    text: [4080]u8 = @splat(0),
};
const hello_version: u32 = 1;

/// Every message of every round shape: where its bytes and flag are. Two builds that lay the slab out differently differ
/// here even with the same slab.version.
fn layoutHash() u64 {
    var h = std.hash.Wyhash.init(slab.version);
    for (1..slab.max_rows + 1) |rows| {
        const s = slab.split(rows);
        const d: slab.Desc = .{ .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 0, .streams = 1, .bucket = 0 };
        for ([_]*const fn (*const slab.Desc, usize) ?slab.Message{ slab.toRank1, slab.toRank0 }) |list| {
            var i: usize = 0;
            while (list(&d, i)) |m| : (i += 1) {
                h.update(std.mem.asBytes(&[_]u64{ @as(u32, @bitCast(m.site)), m.flag }));
                for (m.parts[0..m.n]) |p| h.update(std.mem.asBytes(&[_]u64{ p.off, p.len }));
            }
        }
    }
    return h.final();
}

fn find(text: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    while (it.next()) |kv| if (std.mem.eql(u8, keyOf(kv), key)) return kv;
    return null;
}

fn keyOf(kv: []const u8) []const u8 {
    return kv[0 .. std.mem.indexOfScalar(u8, kv, '=') orelse kv.len];
}

/// Whether the texts are equal; if not, a line for every key that differs.
fn sameText(rank: u32, mine: []const u8, theirs: []const u8) bool {
    if (std.mem.eql(u8, mine, theirs)) return true;
    var it = std.mem.tokenizeScalar(u8, mine, ' ');
    while (it.next()) |kv| {
        const other = find(theirs, keyOf(kv)) orelse "nothing";
        if (!std.mem.eql(u8, kv, other)) std.log.warn("dsv41: card link refused: rank {d} has {s}, rank {d} has {s}", .{ rank, kv, 1 - rank, other });
    }
    it = std.mem.tokenizeScalar(u8, theirs, ' ');
    while (it.next()) |kv| if (find(mine, keyOf(kv)) == null) std.log.warn("dsv41: card link refused: rank {d} has nothing, rank {d} has {s}", .{ rank, 1 - rank, kv });
    return false;
}

/// What is left of a header or a message's parts.
const Bytes = struct {
    v: [3]std.posix.iovec = undefined,
    n: usize = 0,
    at: usize = 0,

    fn add(b: *Bytes, s: []u8) void {
        if (s.len == 0) return;
        b.v[b.n] = .{ .base = s.ptr, .len = s.len };
        b.n += 1;
    }

    fn message(b: *Bytes) linux.msghdr {
        return .{ .name = null, .namelen = 0, .iov = b.v[b.at..].ptr, .iovlen = @intCast(b.n - b.at), .control = null, .controllen = 0, .flags = 0 };
    }

    fn moved(b: *Bytes, bytes: usize) void {
        var k = bytes;
        while (k > 0) {
            const v = &b.v[b.at];
            const m = @min(k, v.len);
            v.base += m;
            v.len -= m;
            k -= m;
            if (v.len == 0) b.at += 1;
        }
    }

    fn done(b: *const Bytes) bool {
        return b.at == b.n;
    }
};

/// A wait's clock: it starts at the first turn that found nothing.
const Wait = struct { t0: u64 = 0, turns: u32 = 0 };

pub const Core = struct {
    gpa: std.mem.Allocator,
    mem: slab.Slab,
    o: Options,
    /// for what the other side may still have to work for
    late_ns: u64,
    out: c.fd_t,
    in: c.fd_t,
    threads: [2]std.Thread = undefined,
    /// the round the threads run: written by begin before `turn` moves
    d: slab.Desc = undefined,
    /// futex: moves when there is something to do (a round, or the end)
    turn: std.atomic.Value(u32) = .init(0),
    /// futex: threads still in the round
    running: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    /// the sockets are shut down: set before they are, so an end of stream after it is this side's own doing
    down: std.atomic.Value(bool) = .init(false),
    begun: u64 = 0,
    /// begin() to each thread's (sender, receiver) first look at the last round; read after finish
    woke_ns: [2]u64 = .{ 0, 0 },

    /// Both ranks: the sockets, the hellos compared, the threads. mem.init has run (its head holds the GPU waits' limit).
    pub fn open(gpa: std.mem.Allocator, io: std.Io, mem: slab.Slab, o: Options) !*Core {
        for ([_]?u16{ o.send_cpu, o.recv_cpu }) |cpu| if (cpu) |n| if (n >= @bitSizeOf(linux.cpu_set_t)) return error.BadSetting;
        if (o.rank > 1 or o.port == std.math.maxInt(u16) or o.progress_ns == 0) return error.BadSetting;
        var s: [2]net.Link = undefined;
        for (0..2) |i| {
            errdefer if (i == 1) s[0].close();
            const port = o.port + @as(u16, @intCast(i));
            s[i] = if (o.rank == 0) try net.Link.listen(o.ip, port, o.open_s) else try net.Link.connect(io, o.ip, port, o.open_s);
        }
        errdefer for (&s) |*x| x.close();
        for (s) |x| {
            const rto_min_us: c_int = 8000; // as the collectives' sockets: the kernel's floor is 200 ms
            if (c.setsockopt(x.fd, c.IPPROTO.TCP, 45, std.mem.asBytes(&rto_min_us), @sizeOf(c_int)) != 0)
                std.log.warn("dsv41: card link: TCP_RTO_MIN_US refused; a lost packet costs the kernel's 200 ms", .{});
        }
        const l = try gpa.create(Core);
        errdefer gpa.destroy(l);
        l.* = .{ .gpa = gpa, .mem = mem, .o = o, .late_ns = mem.at(slab.Head, slab.head_off).wait_ns + o.progress_ns, .out = s[o.rank].fd, .in = s[1 - o.rank].fd };
        l.o.identity = "";
        try l.greet(o.identity);
        l.threads[0] = try std.Thread.spawn(.{}, loop, .{ l, 0 });
        errdefer {
            l.end();
            l.threads[0].join();
        }
        l.threads[1] = try std.Thread.spawn(.{}, loop, .{ l, 1 });
        return l;
    }

    fn greet(l: *Core, identity: []const u8) !void {
        const head = l.mem.at(slab.Head, slab.head_off);
        var mine: Hello = .{ .rank = l.o.rank };
        mine.len = @intCast((try std.fmt.bufPrint(&mine.text, "slab={d} slab_bytes={d} layout={x:0>16} wait_ms={d} progress_ms={d} {s}", .{ head.version, head.bytes, layoutHash(), head.wait_ns / std.time.ns_per_ms, l.o.progress_ns / std.time.ns_per_ms, identity })).len);
        var theirs: Hello = undefined;
        // (slab faults are for rounds: a refused open only returns its error)
        const t0 = monotonicNs();
        const limit = @as(u64, l.o.open_s) * std.time.ns_per_s;
        var out: Bytes = .{};
        out.add(std.mem.asBytes(&mine));
        var in: Bytes = .{};
        in.add(std.mem.asBytes(&theirs));
        while (!out.done() or !in.done()) {
            const sent = if (out.done()) Step.idle else sendSome(l.out, &out);
            const got = if (in.done()) Step.idle else recvSome(l.in, &in);
            if (sent == .closed or got == .closed) {
                std.log.warn("dsv41: card link: rank {d} closed the connection in the handshake", .{1 - l.o.rank});
                return error.PeerLost;
            }
            if (sent == .failed or got == .failed) return error.CollectiveFailed;
            if (sent == .moved or got == .moved) continue;
            if (monotonicNs() - t0 > limit) {
                std.log.warn("dsv41: card link: no hello from rank {d} within {d} s", .{ 1 - l.o.rank, l.o.open_s });
                return error.Timeout;
            }
            sleepNs(100 * std.time.ns_per_us);
        }
        if (theirs.magic != slab.magic or theirs.version != hello_version or theirs.rank != 1 - l.o.rank or theirs.len > theirs.text.len) {
            std.log.warn("dsv41: card link refused: what answered on port {d} is not rank {d} of this build (magic {x}, version {d}, rank {d})", .{ l.o.port, 1 - l.o.rank, theirs.magic, theirs.version, theirs.rank });
            return error.Mismatch;
        }
        if (!sameText(l.o.rank, mine.text[0..mine.len], theirs.text[0..theirs.len])) return error.Mismatch;
    }

    // ---- the host thread's calls ----

    pub fn begin(l: *Core, d: *const slab.Desc) Error!void {
        std.debug.assert(l.running.load(.acquire) == 0);
        try l.status();
        l.d = d.*;
        l.begun = monotonicNs();
        l.running.store(2, .monotonic);
        _ = l.turn.fetchAdd(1, .release);
        futexWake(&l.turn);
    }

    /// Bounded, since every wait in the threads is.
    pub fn finish(l: *Core) Error!void {
        var turns: u32 = 0;
        while (true) {
            const n = l.running.load(.acquire);
            if (n == 0) break;
            turns +|= 1;
            if (turns > 2000) futexWait(&l.running, n) else std.atomic.spinLoopHint();
        }
        return l.status();
    }

    pub fn push(l: *Core, site: slab.Site, bytes: []const u8) Error!void {
        std.debug.assert(l.running.load(.acquire) == 0 and site.kind == .state);
        try l.status();
        var parts: Bytes = .{};
        parts.add(@constCast(bytes)); // (only read)
        return l.send(site, l.mem.desc().epoch, &parts, bytes.len);
    }

    pub fn pull(l: *Core, site: slab.Site, out: []u8) Error!void {
        std.debug.assert(l.running.load(.acquire) == 0 and site.kind == .state);
        try l.status();
        var parts: Bytes = .{};
        parts.add(out);
        return l.receive(site, l.mem.desc().epoch, &parts, out.len);
    }

    pub fn close(l: *Core) void {
        if (l.running.load(.acquire) != 0) l.giveUp(.closed, .{ .why = .closed });
        l.end();
        for (l.threads) |t| t.join();
        _ = c.close(l.out);
        _ = c.close(l.in);
        l.gpa.destroy(l);
    }

    fn end(l: *Core) void {
        l.stop.store(true, .release);
        l.hangUp();
        _ = l.turn.fetchAdd(1, .release);
        futexWake(&l.turn);
    }

    fn status(l: *Core) Error!void {
        if (l.mem.fault(.link)) |f| return switch (f.why) {
            .peer => error.PeerLost,
            .timeout => error.Timeout,
            .mismatch => error.Mismatch,
            .closed => error.Aborted,
            else => error.CollectiveFailed,
        };
        if (l.down.load(.acquire) or l.mem.failed()) return error.CollectiveFailed;
    }

    // ---- the threads ----

    fn loop(l: *Core, side: u1) void {
        if (if (side == 0) l.o.send_cpu else l.o.recv_cpu) |cpu| {
            var set: linux.cpu_set_t = @splat(0);
            set[cpu / @bitSizeOf(usize)] = @as(usize, 1) << @intCast(cpu % @bitSizeOf(usize));
            linux.sched_setaffinity(0, &set) catch std.log.warn("dsv41: card link: the {s} may not run on core {d}: not pinned", .{ if (side == 0) "sender" else "receiver", cpu });
        }
        var seen: u32 = 0;
        while (true) {
            while (l.turn.load(.acquire) == seen) futexWait(&l.turn, seen);
            seen = l.turn.load(.acquire);
            if (l.stop.load(.acquire)) return;
            l.woke_ns[side] = monotonicNs() - l.begun;
            (if (side == 0) l.sendRound() else l.receiveRound()) catch {}; // (the fault is in the slab, finish returns it)
            if (l.running.fetchSub(1, .acq_rel) == 1) futexWake(&l.running);
        }
    }

    fn sendRound(l: *Core) Error!void {
        var i: usize = 0;
        while (if (l.o.rank == 0) slab.toRank1(&l.d, i) else slab.toRank0(&l.d, i)) |m| : (i += 1) {
            var w: Wait = .{};
            while (!l.mem.isUp(m.flag, l.d.epoch)) try l.turnOver(&w, 1024, l.late_ns, m.site);
            var parts = l.partsOf(&m);
            try l.send(m.site, l.d.epoch, &parts, m.len());
        }
    }

    fn receiveRound(l: *Core) Error!void {
        var i: usize = 0;
        while (if (l.o.rank == 0) slab.toRank0(&l.d, i) else slab.toRank1(&l.d, i)) |m| : (i += 1) {
            var parts = l.partsOf(&m);
            try l.receive(m.site, l.d.epoch, &parts, m.len());
            l.mem.raise(m.flag, l.d.epoch);
        }
    }

    fn partsOf(l: *Core, m: *const slab.Message) Bytes {
        var b: Bytes = .{};
        for (m.parts[0..m.n]) |p| b.add(l.mem.span(p));
        return b;
    }

    fn send(l: *Core, site: slab.Site, epoch: u32, parts: *Bytes, len: usize) Error!void {
        var wire: slab.Wire = .{ .site = @bitCast(site), .epoch = epoch, .len = @intCast(len) };
        // one call for the header and the parts: one burst on the wire
        var v: [4]std.posix.iovec = undefined;
        v[0] = .{ .base = std.mem.asBytes(&wire), .len = @sizeOf(slab.Wire) };
        @memcpy(v[1..][0..parts.n], parts.v[0..parts.n]);
        // a peer that has not begun this round yet reads nothing: layer 0's and a state's messages may wait for it
        const limit = if (site.kind == .state or (site.kind == .x and site.layer == 0)) l.late_ns else l.o.progress_ns;
        var head: usize = @sizeOf(slab.Wire);
        var w: Wait = .{};
        while (head > 0 or !parts.done()) {
            var m = parts.message();
            if (head > 0) {
                v[0] = .{ .base = std.mem.asBytes(&wire)[@sizeOf(slab.Wire) - head ..].ptr, .len = head };
                m.iov = &v;
                m.iovlen = @intCast(1 + parts.n);
            }
            const r = sendmsg(l.out, &m, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
            switch (step(r, false)) {
                .moved => {
                    const k: usize = @intCast(r);
                    const h = @min(head, k);
                    head -= h;
                    parts.moved(k - h);
                    w = .{};
                },
                .idle => try l.turnOver(&w, 64, limit, site),
                .closed => return l.fail(.peer, faultAt(site)),
                .failed => return l.fail(.driver, faultAt(site)),
            }
        }
    }

    fn receive(l: *Core, site: slab.Site, epoch: u32, parts: *Bytes, len: usize) Error!void {
        const want: slab.Wire = .{ .site = @bitCast(site), .epoch = epoch, .len = @intCast(len) };
        var wire: slab.Wire = undefined;
        var head: Bytes = .{};
        head.add(std.mem.asBytes(&wire));
        try l.fill(&head, l.late_ns, site);
        if (!std.meta.eql(wire, want)) {
            const got: slab.Site = @bitCast(wire.site);
            if (!l.down.load(.acquire)) std.log.warn("dsv41: card link: rank {d} expected kind {d} group {d} layer {d} of round {d}, {d} bytes; the peer sent kind {d} group {d} layer {d} of round {d}, {d} bytes (magic {x})", .{
                l.o.rank, @backingInt(site.kind), site.group, site.layer, epoch, len, @backingInt(got.kind), got.group, got.layer, wire.epoch, wire.len, wire.magic,
            });
            return l.fail(.mismatch, faultAt(site));
        }
        return l.fill(parts, l.o.progress_ns, site);
    }

    /// Reads all of `b`; `first_ns` for its first byte.
    fn fill(l: *Core, b: *Bytes, first_ns: u64, site: slab.Site) Error!void {
        var limit = first_ns;
        var w: Wait = .{};
        while (!b.done()) switch (recvSome(l.in, b)) {
            .moved => {
                limit = l.o.progress_ns;
                w = .{};
            },
            .idle => try l.turnOver(&w, 64, limit, site),
            .closed => return l.fail(.peer, faultAt(site)),
            .failed => return l.fail(.driver, faultAt(site)),
        };
    }

    /// One turn of a wait that found nothing; every `every` turns it looks at the faults and the clock.
    fn turnOver(l: *Core, w: *Wait, comptime every: u32, limit_ns: u64, site: slab.Site) Error!void {
        if (w.turns % every == 0) {
            if (l.down.load(.acquire)) return error.Aborted;
            if (l.mem.failed()) { // another writer gave up: the peer must hear of it
                l.hangUp();
                return error.CollectiveFailed;
            }
            const now = monotonicNs();
            if (w.t0 == 0) w.t0 = now;
            if (now - w.t0 > limit_ns) return l.fail(.timeout, faultAt(site));
        }
        w.turns +%= 1;
        std.atomic.spinLoopHint();
    }

    fn fail(l: *Core, why: slab.Why, at: slab.Fault) Error {
        l.giveUp(why, at);
        return error.CollectiveFailed;
    }

    /// The link's fault, unless this side already shut down, and the end of both sockets.
    fn giveUp(l: *Core, why: slab.Why, at: slab.Fault) void {
        if (l.down.load(.acquire)) return;
        var f = at;
        f.why = why;
        l.mem.fail(.link, f);
        l.hangUp();
    }

    fn hangUp(l: *Core) void {
        if (l.down.swap(true, .acq_rel)) return;
        for ([_]c.fd_t{ l.out, l.in }) |fd| _ = c.shutdown(fd, linux.SHUT.RDWR);
    }
};

/// (`why` is set by fail)
fn faultAt(site: slab.Site) slab.Fault {
    return .{ .why = .driver, .at = switch (site.kind) {
        .x => .pub_x,
        .part1 => .r1,
        .taps => .taps,
        .state => .state,
        else => .none,
    }, .group = site.group, .layer = site.layer };
}

const Step = enum { moved, idle, closed, failed };

fn step(r: isize, reading: bool) Step {
    if (r > 0) return .moved;
    if (r == 0) return if (reading) .closed else .idle;
    return switch (c.errno(r)) {
        .AGAIN, .INTR => .idle,
        .PIPE, .CONNRESET, .TIMEDOUT => .closed,
        else => .failed,
    };
}

fn sendSome(fd: c.fd_t, b: *Bytes) Step {
    const m = b.message();
    const r = sendmsg(fd, &m, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
    if (r > 0) b.moved(@intCast(r));
    return step(r, false);
}

fn recvSome(fd: c.fd_t, b: *Bytes) Step {
    var m = b.message();
    const r = recvmsg(fd, &m, linux.MSG.DONTWAIT);
    if (r > 0) b.moved(@intCast(r));
    return step(r, true);
}

fn futexWait(v: *const std.atomic.Value(u32), old: u32) void {
    _ = linux.futex_4arg(v, .{ .cmd = .WAIT, .private = true }, old, null);
}

fn futexWake(v: *const std.atomic.Value(u32)) void {
    _ = linux.futex_3arg(v, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
}

pub fn sleepNs(ns: u64) void {
    var ts: c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = c.nanosleep(&ts, null);
}
