//! tf-dsv41-card-cache RANK0_CACHE RANK1_CACHE OUT_FILE [--rate MB_S] [--no-read-back]: the card's weight file (cache.zig)
//! from both ranks' cache files (rank{r}of2-<key>.bin). A good OUT_FILE of the same sources is checked and kept, a damaged
//! one or one of an older format replaced, anything else refused. That it is of the same sources is told by a sample of
//! each source tensor: only --verify with the rank caches proves every byte.
//! tf-dsv41-card-cache --verify FILE [RANK0_CACHE RANK1_CACHE] [--rate MB_S]: every byte of FILE against its checksums;
//! with the rank caches, every tensor made again from them and compared, nothing written.
//! --rate: a limit on the megabytes read and written a second, together. No GPU; some tens of MB of memory for the data,
//! and what it reads and writes does not stay in the page cache, so it may run beside a serving engine.
const std = @import("std");
const dsv41 = @import("dsv41");
const cache = dsv41.card_cache;

const usage =
    \\usage: tf-dsv41-card-cache RANK0_CACHE RANK1_CACHE OUT_FILE [--rate MB_S] [--no-read-back]
    \\       tf-dsv41-card-cache --verify FILE [RANK0_CACHE RANK1_CACHE] [--rate MB_S]
    \\A run and an engine's start compare a sample of each source tensor. Only --verify proves every byte: FILE against its
    \\own checksums, and with the rank caches also against the weights in them.
    \\
;

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var names: std.ArrayList([]const u8) = .empty;
    var verify = false;
    var read_back = true;
    var rate: u64 = 0;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--verify")) {
            verify = true;
        } else if (std.mem.eql(u8, args[i], "--no-read-back")) {
            read_back = false;
        } else if (std.mem.eql(u8, args[i], "--rate") and i + 1 < args.len) {
            i += 1;
            rate = std.fmt.parseInt(u32, args[i], 10) catch 0;
            if (rate == 0) return help();
        } else if (std.mem.startsWith(u8, args[i], "-")) {
            return help();
        } else try names.append(a, args[i]);
    }
    const n = names.items;
    if (if (verify) n.len != 1 and n.len != 3 else n.len != 3) return help();

    var why: cache.Why = .{};
    const path = if (verify) n[0] else n[2];
    const done = run(init.gpa, io, path, if (verify) n[1..] else n[0..2], verify, read_back, rate * 1_000_000, &why) catch |err| {
        std.debug.print("{s}: {s} ({t})\n", .{ path, if (why.len > 0) why.text() else "stopped", err });
        return 1;
    };
    var buf: [1024]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &buf);
    try out.interface.print("{{\"file\": \"{s}\", \"result\": \"{s}\", \"tensors\": {d}, \"file_bytes\": {d}, \"data_bytes\": {d}, \"rank0\": \"{s}\", \"rank1\": \"{s}\", \"moved_bytes\": {d}, \"seconds\": {d:.1}}}\n", .{ path, done.result, done.header.tensors, done.header.file_bytes, done.header.file_bytes - done.header.data_offset, &done.header.keys[0], &done.header.keys[1], done.moved, done.seconds });
    try out.interface.flush();
    return 0;
}

fn help() u8 {
    std.debug.print("{s}", .{usage});
    return 2;
}

const Done = struct { result: []const u8, header: @FieldType(cache.File, "header"), moved: u64, seconds: f64 };

fn run(gpa: std.mem.Allocator, io: std.Io, path: []const u8, ranks: []const []const u8, verify: bool, read_back: bool, rate: u64, why: *cache.Why) !Done {
    var pace: cache.Pace = .init(io, rate);
    var result: []const u8 = "good";
    var sources: ?cache.Sources = if (ranks.len == 2) try .open(gpa, io, .{ ranks[0], ranks[1] }, .flash, why) else null;
    defer if (sources) |*s| s.close(io);
    if (!verify) result = @tagName(try cache.write(gpa, io, path, .flash, &sources.?, &pace, .{ .read_back = read_back }, why));
    var f = try cache.File.open(gpa, io, path, .{}, why);
    defer f.close(io);
    if (verify) {
        const buf = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(buf);
        try f.verify(io, buf, &pace, why);
        if (sources) |*s| {
            try cache.compare(gpa, io, &f, s, &pace, why);
            result = "good, equal to its sources";
        }
    }
    const ns = std.Io.Clock.awake.now(io).toNanoseconds() - pace.start;
    return .{ .result = result, .header = f.header, .moved = pace.done, .seconds = @as(f64, @floatFromInt(ns)) / 1e9 };
}
