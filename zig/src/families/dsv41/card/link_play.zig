//! Stand-ins for the GPUs around link_core.zig, for its tests and card_link_main.zig: a CPU thread on each rank raises
//! the flags the kernels would, in the kernels' order, and checks every byte the link brought.
const std = @import("std");
const slab = @import("slab.zig");
const core = @import("link_core.zig");
const now = core.monotonicNs;

/// When a message's flag went up, shared by two ranks in one process (loopback): one-way times.
pub const Clock = struct {
    x: [slab.max_groups][slab.layers]std.atomic.Value(u64) = @splat(@splat(.init(0))),
    part: [slab.max_groups][slab.layers]std.atomic.Value(u64) = @splat(@splat(.init(0))),
    /// x's one-way times: rank 1 adds them, rank 0 takes them between rounds
    x_took: std.array_list.Managed(u64),
};

pub const Times = struct {
    const List = std.array_list.Managed(u64);
    /// rank 0: x's flag up to part 1's flag up, layers 1 to 39
    trip: List,
    /// the same of layer 0, where the threads' wake can show
    first: List,
    /// one way (Clock)
    part: List,
    wake: [2]List,

    pub fn init(a: std.mem.Allocator) Times {
        return .{ .trip = .init(a), .first = .init(a), .part = .init(a), .wake = .{ .init(a), .init(a) } };
    }
    pub fn clear(t: *Times) void {
        inline for (.{ &t.trip, &t.first, &t.part, &t.wake[0], &t.wake[1] }) |l| l.clearRetainingCapacity();
    }
};

pub const How = struct {
    check: bool = true,
    /// rank 0 waits this long after a part before the group's next x (the card's and the iGPU's work)
    gap_ns: u64 = 0,
    clock: ?*Clock = null,
    times: ?*Times = null,
    limit_ns: u64 = 10 * std.time.ns_per_s,
};

/// One rank's end of one link; a rank with a link on each cable has two, and a layer is done when both are.
pub const End = struct { mem: slab.Slab, link: *core.Core };

fn word(epoch: u32, m: *const slab.Message, part: usize, i: usize) u64 {
    const seed = (@as(u64, epoch) << 32 | @as(u32, @bitCast(m.site))) *% 0x9E3779B97F4A7C15 +% part;
    return (seed ^ seed >> 29) +% i *% 0xD6E8FEB86659FD93;
}

fn fill(mem: slab.Slab, epoch: u32, m: *const slab.Message) void {
    for (m.parts[0..m.n], 0..) |p, k| {
        const w: []u64 = @alignCast(std.mem.bytesAsSlice(u64, mem.span(p)));
        for (w, 0..) |*x, i| x.* = word(epoch, m, k, i);
    }
}

fn holds(mem: slab.Slab, epoch: u32, m: *const slab.Message) bool {
    for (m.parts[0..m.n], 0..) |p, k| {
        const w: []const u64 = @alignCast(std.mem.bytesAsSlice(u64, mem.span(p)));
        var bad: u64 = 0;
        for (w, 0..) |x, i| bad |= x ^ word(epoch, m, k, i);
        if (bad != 0) return false;
    }
    return true;
}

fn publish(ends: []const End, ds: []const slab.Desc, epoch: u32, i: usize, check: bool, comptime list: anytype) void {
    for (ends, ds) |e, *d| {
        const x = list(d, i).?;
        if (check) fill(e.mem, epoch, &x);
    }
    for (ends, ds) |e, *d| e.mem.raise(list(d, i).?.flag, epoch);
}

fn allUp(ends: []const End, flag: usize, epoch: u32) bool {
    for (ends) |e| if (!e.mem.isUp(flag, epoch)) return false;
    return true;
}

fn broken(ends: []const End, t0: u64, limit: u64) bool {
    for (ends) |e| if (e.mem.failed()) return true;
    return now() - t0 > limit;
}

/// The card and rank 0's iGPU: both groups' x of layer 0; a group's next x once its part 1 is there; then the taps.
fn card(ends: []const End, ds: []const slab.Desc, how: How) !void {
    const d = &ds[0];
    const g_n: usize = d.groups;
    var at: [slab.max_groups]usize = @splat(0); // the layer whose part is awaited
    var up: [slab.max_groups]u64 = undefined;
    var due: [slab.max_groups]?u64 = @splat(null);
    var left = g_n * slab.layers;
    const t0 = now();
    for (0..g_n) |g| {
        up[g] = now();
        if (how.clock) |k| k.x[g][0].store(up[g], .release);
        publish(ends, ds, d.epoch, g, how.check, slab.toRank1);
    }
    var turns: u32 = 0;
    while (left > 0) {
        for (0..g_n) |g| {
            if (due[g]) |t| {
                if (now() < t) continue;
                due[g] = null;
                if (how.check) for (ends, ds) |e, *x| fill(e.mem, d.epoch, &slab.toRank1(x, at[g] * g_n + g).?);
                up[g] = now();
                if (how.clock) |k| k.x[g][at[g]].store(up[g], .release);
                publish(ends, ds, d.epoch, at[g] * g_n + g, false, slab.toRank1);
            }
            if (at[g] == slab.layers) continue;
            const i = at[g] * g_n + g;
            if (!allUp(ends, slab.flagAt(.r1, g, at[g]), d.epoch)) continue;
            const t = now();
            if (how.times) |s| {
                try (if (at[g] == 0) &s.first else &s.trip).append(t - up[g]);
                if (how.clock) |k| try s.part.append(t - k.part[g][at[g]].load(.acquire));
            }
            if (how.check) for (ends, ds) |e, *x| if (!holds(e.mem, d.epoch, &slab.toRank0(x, i).?)) return error.WrongBytes;
            left -= 1;
            at[g] += 1;
            if (at[g] < slab.layers) due[g] = t + how.gap_ns;
        }
        turns +%= 1;
        if (turns % 1024 == 0 and broken(ends, t0, how.limit_ns)) return error.Broken;
        std.atomic.spinLoopHint();
    }
    if (d.taps != 0) for (0..g_n) |g| publish(ends, ds, d.epoch, g_n * slab.layers + g, how.check, slab.toRank1);
}

/// Rank 1's iGPU: a part for every x.
fn experts(ends: []const End, ds: []const slab.Desc, how: How) !void {
    const d = &ds[0];
    var turns: u32 = 0;
    var i: usize = 0;
    const t0 = now();
    // (the link brings A0, B0, A1, ..: each group's next is never behind the other's by more than its own work)
    while (slab.toRank0(d, i)) |m| {
        const g = m.site.group;
        const l = m.site.layer;
        if (allUp(ends, slab.flagAt(.pub_x, g, l), d.epoch)) {
            const t = now();
            if (how.times != null) if (how.clock) |k| try k.x_took.append(t - k.x[g][l].load(.acquire));
            if (how.check) for (ends, ds) |e, *x| if (!holds(e.mem, d.epoch, &slab.toRank1(x, i).?)) return error.WrongBytes;
            if (how.check) for (ends, ds) |e, *x| fill(e.mem, d.epoch, &slab.toRank0(x, i).?);
            if (how.clock) |k| k.part[g][l].store(now(), .release);
            publish(ends, ds, d.epoch, i, false, slab.toRank0);
            i += 1;
            continue;
        }
        turns +%= 1;
        if (turns % 1024 == 0 and broken(ends, t0, how.limit_ns)) return error.Broken;
        std.atomic.spinLoopHint();
    }
}

/// A whole round on this rank, as forward.zig will run it. ds: a descriptor for each link, equal but for the rows.
pub fn round(rank: u32, ends: []const End, ds: []const slab.Desc, how: How) !void {
    for (ends, ds) |e, d| e.mem.publish(d);
    for (ends, ds) |e, *d| try e.link.begin(d);
    const played = if (rank == 0) card(ends, ds, how) else experts(ends, ds, how);
    if (played == error.WrongBytes) for (ends) |e| e.mem.fail(.host, .{ .why = .data });
    var done: core.Error!void = {};
    for (ends) |e| e.link.finish() catch |err| {
        done = err;
    };
    if (played == error.WrongBytes) return played;
    try done;
    try played;
    if (how.times) |s| for (ends) |e| for (&s.wake, e.link.woke_ns) |*w, ns| try w.append(ns);
    if (rank == 1 and how.check and ds[0].taps != 0) for (ends, ds) |e, *d| for (0..d.groups) |g| {
        if (!holds(e.mem, d.epoch, &slab.toRank1(d, d.groups * slab.layers + g).?)) return error.WrongBytes;
    };
}

pub fn desc(epoch: u32, rows: usize, taps: bool) slab.Desc {
    const s = slab.split(rows);
    return .{ .epoch = epoch, .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 0, .taps = @intFromBool(taps), .streams = 1, .bucket = 0 };
}

/// `n` rounds of random shapes from round `epoch` on, every byte checked; before one in eight, a state's transfer.
pub fn soak(rank: u32, end: End, epoch: u32, n: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    end.mem.setFlags(epoch -% 1);
    end.mem.raise(slab.desc_off, epoch -% 1);
    for (0..n) |k| {
        if (r.uintLessThan(u32, 8) == 0) {
            const sizes = [_]usize{ 32, slab.image_bytes, 1 + r.uintLessThan(usize, slab.state_step) };
            for (sizes, 0..) |len, j| {
                const site: slab.Site = .{ .kind = .state, .group = @intCast(j) };
                const m: slab.Message = .{ .site = site, .flag = 0, .parts = .{ .{ .off = slab.state_off, .len = len & ~@as(usize, 7) }, undefined, undefined }, .n = 1 };
                const e = end.mem.desc().epoch;
                const bytes = end.mem.span(.{ .off = slab.state_off, .len = len });
                if (rank == 0) {
                    fill(end.mem, e, &m);
                    @memset(bytes[m.len()..], 0xA5);
                    try end.link.push(site, bytes);
                } else {
                    @memset(bytes, 0);
                    try end.link.pull(site, bytes);
                    if (!holds(end.mem, e, &m) or !std.mem.allEqual(u8, bytes[m.len()..], 0xA5)) return error.WrongBytes;
                }
            }
        }
        try round(rank, &.{end}, &.{desc(epoch +% @as(u32, @intCast(k)), 1 + r.uintLessThan(usize, slab.max_rows), r.uintLessThan(u32, 4) != 0)}, .{});
    }
}
