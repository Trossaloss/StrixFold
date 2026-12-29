//! tf-dsv41-card-link: the card rounds' connection measured with their message pattern and no GPU: a CPU thread on each
//! rank raises the flags the kernels would. First random rounds with every byte checked, then times.
//!   tf-dsv41-card-link loopback [--cpus S,R,S1,R1] [--rounds N] (S1, R1: rank 1's)
//!   tf-dsv41-card-link rank0 --ip A [--ip2 B] [--port P] [--cpus S,R[,S2,R2]] [--play-cpu N] [--rounds N]
//!   tf-dsv41-card-link rank1 (the same)
//! ip: rank 0's address on the cable, ip2 the one on the second cable. Ports: P to P + 1, and with --ip2 to P + 3
//! (default 29720). cpus: the sender's and the receiver's cores, then those of the second cable's threads. Start the two
//! in any order, within 60 s; both run the same script and end by themselves. Exit 0: every byte right, no fault.
//! A trip: x's flag up on rank 0 until part 1's flag is up there, so one message each way and rank 1's turn-around.
const std = @import("std");
const slab = @import("card/slab.zig");
const net = @import("link.zig");
const core = @import("card/link_core.zig");
const play = @import("card/link_play.zig");
const linux = std.os.linux;
const us = std.time.ns_per_us;

const Args = struct {
    rank: ?u32 = null, // null: loopback, both
    ip: ?[4]u8 = null,
    ip2: ?[4]u8 = null,
    port: u16 = 29720,
    cpus: [4]?u16 = @splat(null),
    play_cpu: ?u16 = null,
    rounds: usize = 300,
};

fn usage() u8 {
    std.debug.print("usage: tf-dsv41-card-link loopback|rank0|rank1 [--ip A] [--ip2 B] [--port P] [--cpus S,R[,S2,R2]] [--play-cpu N] [--rounds N]\n", .{});
    return 2;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    if (argv.len < 2) return usage();
    var o: Args = .{};
    if (std.mem.eql(u8, argv[1], "rank0")) o.rank = 0 else if (std.mem.eql(u8, argv[1], "rank1")) o.rank = 1 else if (!std.mem.eql(u8, argv[1], "loopback")) return usage();
    var i: usize = 2;
    while (i + 1 < argv.len) : (i += 2) {
        const k = argv[i];
        const v = argv[i + 1];
        if (std.mem.eql(u8, k, "--ip")) {
            o.ip = try net.parseIp(v);
        } else if (std.mem.eql(u8, k, "--ip2")) {
            o.ip2 = try net.parseIp(v);
        } else if (std.mem.eql(u8, k, "--port")) {
            o.port = try std.fmt.parseInt(u16, v, 10);
        } else if (std.mem.eql(u8, k, "--play-cpu")) {
            o.play_cpu = try std.fmt.parseInt(u16, v, 10);
        } else if (std.mem.eql(u8, k, "--rounds")) {
            o.rounds = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "--cpus")) {
            var it = std.mem.splitScalar(u8, v, ',');
            for (&o.cpus) |*c| c.* = if (it.next()) |n| try std.fmt.parseInt(u16, n, 10) else break;
        } else return usage();
    }
    if (i != argv.len or (o.rank == null) != (o.ip == null) or (o.rank == null and o.ip2 != null)) return usage();
    if (o.rank) |r| {
        try run(init.io, r, &o, null);
        return 0;
    }
    var clock: play.Clock = .{ .x_took = .init(std.heap.c_allocator) };
    var other: anyerror!void = {};
    const th = try std.Thread.spawn(.{}, struct {
        fn f(io: std.Io, x: *const Args, c: *play.Clock, e: *anyerror!void) void {
            e.* = run(io, 1, x, c);
        }
    }.f, .{ init.io, &o, &clock, &other });
    const mine = run(init.io, 0, &o, &clock);
    th.join();
    try mine;
    try other;
    return 0;
}

const Pattern = struct { name: []const u8, groups: u32, gap_ns: u64, rounds: u32 };
/// The gap stands for a layer's work on the GPUs; with one, 5 ms between rounds stand for the drafter.
const patterns = [_]Pattern{
    .{ .name = "one group, 300 us of work a layer", .groups = 1, .gap_ns = 300 * us, .rounds = 40 },
    .{ .name = "two groups, 300 us of work a layer", .groups = 2, .gap_ns = 300 * us, .rounds = 40 },
    .{ .name = "two groups, no work", .groups = 2, .gap_ns = 0, .rounds = 80 },
};

fn groupsOf(epoch: u32, groups: u32, rows: u32) slab.Desc {
    var d = play.desc(epoch, groups * rows, true);
    d.groups = groups;
    d.start = .{ 0, rows };
    d.count = .{ rows, if (groups == 2) rows else 0 };
    return d;
}

fn run(io: std.Io, rank: u32, o: *const Args, clock: ?*play.Clock) !void {
    if (o.play_cpu) |cpu| {
        var set: linux.cpu_set_t = @splat(0);
        set[cpu / @bitSizeOf(usize)] = @as(usize, 1) << @intCast(cpu % @bitSizeOf(usize));
        try linux.sched_setaffinity(0, &set);
    }
    const gpa = std.heap.c_allocator;
    const n: usize = if (o.ip2 != null) 2 else 1;
    var mem: [2]slab.Slab = undefined;
    var ends: [2]play.End = undefined;
    const own: usize = if (o.rank == null) 2 * rank else 0; // (loopback: rank 1's threads on S2 and R2)
    for (0..n) |k| {
        mem[k] = try slab.Slab.map(); // (the process' end unmaps it)
        mem[k].init(rank, 10 * std.time.ns_per_s);
        ends[k] = .{ .mem = mem[k], .link = core.Core.open(gpa, io, mem[k], .{
            .rank = rank,
            .ip = if (k == 0) o.ip orelse .{ 127, 0, 0, 1 } else o.ip2.?,
            .port = o.port + @as(u16, @intCast(2 * k)),
            .progress_ns = 2 * std.time.ns_per_s,
            .send_cpu = o.cpus[own + 2 * k],
            .recv_cpu = o.cpus[own + 2 * k + 1],
            .identity = try std.fmt.allocPrint(gpa, "bench=1 rounds={d} cables={d}", .{ o.rounds, n }),
        }) catch |e| {
            for (ends[0..k]) |x| x.link.close();
            return e;
        } };
    }
    defer for (ends[0..n]) |e| e.link.close();
    errdefer for (mem[0..n]) |m| if (m.fault(.link)) |f| std.debug.print("rank {d}: link fault: {s} at {s}, group {d}, layer {d}, round {d}\n", .{ rank, @tagName(f.why), @tagName(f.at), f.group, f.layer, m.desc().epoch });

    const t0 = core.monotonicNs();
    for (ends[0..n], 0..) |e, k| try play.soak(rank, e, 1, o.rounds, 77 + k);
    var epoch: u32 = @intCast(o.rounds);
    if (rank == 0) std.debug.print("{d} random rounds a cable with states between them, every byte right: {d} ms\n", .{ o.rounds, (core.monotonicNs() - t0) / std.time.ns_per_ms });

    var t = play.Times.init(gpa);
    var wake = play.Times.init(gpa);
    for (patterns) |p| {
        if (rank == 0) std.debug.print("\n{s}; us, p50 / p99 / max\n", .{p.name});
        for ([_]u32{ 1, 2, 3, 4, 6, 8 }) |rows| {
            for ([_]usize{ 1, 2 }) |cables| {
                // both cables: half of each group's rows on each, a pair of threads a cable
                if (cables > n or rows % cables != 0) continue;
                t.clear();
                for (0..p.rounds + 2) |k| {
                    epoch += 1;
                    if (p.gap_ns > 0) core.sleepNs(5 * std.time.ns_per_ms);
                    const d = groupsOf(epoch, p.groups, @intCast(rows / cables));
                    // (the first two rounds of a shape only warm it)
                    try play.round(rank, ends[0..cables], (&[_]slab.Desc{ d, d })[0..cables], .{ .check = false, .gap_ns = p.gap_ns, .clock = clock, .times = if (k < 2) null else &t });
                }
                if (p.gap_ns > 0) for (&wake.wake, &t.wake) |*w, x| try w.appendSlice(x.items);
                if (rank == 1) continue;
                std.debug.print("{d} rows, {d} cable(s): x {d} B, part {d} B: trip", .{ rows, cables, rows * (slab.x_row + 2 * slab.pick_row), rows * slab.part_row });
                show(&t.trip);
                std.debug.print("; layer 0", .{});
                show(&t.first);
                if (clock) |c| {
                    std.debug.print("; one way x", .{});
                    show(&c.x_took);
                    std.debug.print(", part", .{});
                    show(&t.part);
                    c.x_took.clearRetainingCapacity();
                }
                std.debug.print("\n", .{});
            }
        }
    }
    std.debug.print("rank {d}: begin() to the sender's first look", .{rank});
    show(&wake.wake[0]);
    std.debug.print(", the receiver's", .{});
    show(&wake.wake[1]);
    std.debug.print(" us after 5 ms asleep; {d} ms in all\n", .{(core.monotonicNs() - t0) / std.time.ns_per_ms});
}

fn show(l: anytype) void {
    const v = l.items;
    if (v.len == 0) return std.debug.print(" -", .{});
    std.mem.sort(u64, v, {}, std.sort.asc(u64));
    std.debug.print(" {d:.1} / {d:.1} / {d:.1}", .{ micros(v[v.len / 2]), micros(v[v.len * 99 / 100]), micros(v[v.len - 1]) });
}

fn micros(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / us;
}

test {
    _ = @import("card/link_test.zig");
}
