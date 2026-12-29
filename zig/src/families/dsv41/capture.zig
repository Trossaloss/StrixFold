//! TF_DS_CAPTURE_DIR=<dir>, TF_DS_CAPTURE=PASS:ROUNDS:ROWS:MINPOS (test settings, both ranks alike; serve_lib.sh refuses
//! them on the production port; unset: nothing here runs). A few verify rounds of one stream write what every layer read
//! and made, both ranks, for tools/dsv41-cuda/chain/capture.py: the numbers the CUDA card's kernels are compared with.
//!
//! PASS: a stream's rounds at MINPOS or later advance; the first that does not opens the next pass (the same request sent
//! again). In pass PASS the first ROUNDS rounds of one window of ROWS rows are captured, if their head gathers the full
//! logits (ROUND_LOGITS_SHA=1). Both ranks see the same rounds, so both take the same ones; no frame or plan changes.
//!
//! A captured round runs its stretches eagerly (as TF_DS_GRAPHS_EAGER's do) with round.zig's Probe, whose hooks synchronize the
//! stream and copy buffers to the host: the same kernels and wire bytes, but the gathers are not folded into the next launch.
//! The round's logits digests against the other passes' show that nothing changed.
//!
//! Files, created exclusively: r<n>.rank<k>.bin, the tensors at 64-byte steps, then r<n>.rank<k>.json: the round's rows
//! and [name, layer, dtype, shape, offset, bytes] a tensor, the .bin's sha256, the rows whose index work this rank did
//! (own; the other rows of its cblk are stale: only a rank's own rows of the pool are made or read there). A failure stops the capture, not the round.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const round = @import("round.zig");
const tri_norm = @import("tri_norm.zig");

/// Which rounds are captured (TF_DS_CAPTURE).
pub const Rule = struct {
    pass: u32,
    rounds: u32,
    rows: u32,
    min_pos: u64,
    seen: u32 = 0,
    last: u64 = std.math.maxInt(u64),
    taken: u32 = 0,

    pub fn parse(text: []const u8) !Rule {
        var v: [4]u32 = undefined;
        var it = std.mem.splitScalar(u8, text, ':');
        for (&v) |*x| x.* = std.fmt.parseInt(u32, it.next() orelse return error.BadCapture, 10) catch return error.BadCapture;
        if (it.next() != null or v[0] == 0 or v[1] == 0 or v[1] > 16 or v[2] == 0 or v[2] > 8) return error.BadCapture;
        return .{ .pass = v[0], .rounds = v[1], .rows = v[2], .min_pos = v[3] };
    }

    /// Whether the round of `rows` rows in `windows` windows from position `start` on is captured (called once a round).
    pub fn takes(r: *Rule, start: u64, rows: usize, windows: usize, full: bool) bool {
        if (windows != 1 or start < r.min_pos) return false;
        if (r.seen == 0 or start <= r.last) r.seen += 1;
        r.last = start;
        if (r.seen != r.pass or rows != r.rows or !full or r.taken == r.rounds) return false;
        r.taken += 1;
        return true;
    }
};

pub const Capture = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    rule: Rule,
    n: u32 = 0, // rounds begun
    dead: bool = false, // a step failed: no more captures
    bytes: std.ArrayList(u8) = .empty,
    index: std.ArrayList(u8) = .empty,
    items: usize = 0,
    // the round being captured
    e: *const prompt.Engine = undefined,
    rd: *const round.Round = undefined,
    cs: *const prompt.Caches = undefined,
    rings: []const u64 = &.{},
    rows: round.Rows = undefined,

    /// From the environment: null when TF_DS_CAPTURE_DIR is unset or empty.
    pub fn open(gpa: std.mem.Allocator, io: std.Io) !?Capture {
        const dir = std.mem.span(std.c.getenv("TF_DS_CAPTURE_DIR") orelse return null);
        if (dir.len == 0) return null;
        const rule = try Rule.parse(std.mem.span(std.c.getenv("TF_DS_CAPTURE") orelse return error.BadCapture));
        std.log.info("dsv41: CAPTURE on (a test setting): pass {d}, {d} rounds of {d} rows from position {d} on, into {s}", .{ rule.pass, rule.rounds, rule.rows, rule.min_pos, dir });
        return .{ .gpa = gpa, .io = io, .dir = dir, .rule = rule };
    }

    pub fn deinit(c: *Capture) void {
        c.bytes.deinit(c.gpa);
        c.index.deinit(c.gpa);
    }

    /// The probe of a round to capture, or null.
    pub fn begin(c: *Capture, e: *const prompt.Engine, rd: *const round.Round, cs: *const prompt.Caches, rings: []const u64, rows: round.Rows) ?round.Probe {
        const windows = if (rows.windows) |w| w.len else 1;
        if (!c.rule.takes(@intCast(rows.pos[0]), rows.ids.len, windows, rd.head == .full) or c.dead or e.world != 2) return null;
        c.e = e;
        c.rd = rd;
        c.cs = cs;
        c.rings = rings;
        c.rows = rows;
        c.n += 1;
        c.items = 0;
        c.bytes.clearRetainingCapacity();
        c.index.clearRetainingCapacity();
        return .{ .ctx = c, .at = at, .anchor = anchor, .streams = streams };
    }

    fn fail(c: *Capture, err: anyerror) void {
        std.log.warn("dsv41: CAPTURE: rank {d} round {d}: {s}; no more captures", .{ c.e.comm.rank, c.n, @errorName(err) });
        c.dead = true;
    }

    /// One buffer (its bytes on the host in the round's order).
    fn take(c: *Capture, name: []const u8, layer: usize, dtype: []const u8, shape: []const usize, dev: u64) !void {
        var n: usize = if (std.mem.eql(u8, dtype, "uint8")) 1 else if (std.mem.eql(u8, dtype, "int64")) 8 else if (std.mem.eql(u8, dtype, "bfloat16") or std.mem.eql(u8, dtype, "float16")) 2 else 4;
        for (shape) |x| n *= x;
        const off = std.mem.alignForward(usize, c.bytes.items.len, 64);
        try c.bytes.resize(c.gpa, off + n);
        try gpu.copyD2H(c.e.d, c.bytes.items[off..][0..n], dev);
        try c.index.print(c.gpa, "{s}[\"{s}\", {d}, \"{s}\", [", .{ if (c.items == 0) "" else ",\n", name, layer, dtype });
        for (shape, 0..) |x, i| try c.index.print(c.gpa, "{s}{d}", .{ if (i == 0) "" else ", ", x });
        try c.index.print(c.gpa, "], {d}, {d}]", .{ off, n });
        c.items += 1;
    }

    fn slot(c: *const Capture) u64 {
        return if (c.rows.slots) |v| @intCast(v[0]) else 0;
    }

    /// Before a layer: what it reads that no step before it made (its window, the pairs' raw rows, the Engram rows).
    fn anchor(ctx: *anyopaque, l: usize, h: u64, pre: u64) anyerror!bool {
        const c: *Capture = @ptrCast(@alignCast(ctx));
        if (!c.dead) c.before(l, h, pre) catch |err| c.fail(err);
        return false;
    }

    fn before(c: *Capture, l: usize, h: u64, pre: u64) !void {
        const e = c.e;
        const lay = e.w.layers[l];
        const R = c.rd.r;
        const hd = e.c.head_dim;
        try e.s.synchronize();
        if (l == 0 or lay.engram_wkv != null) {
            try c.take("h_in", l, "bfloat16", &.{ R, e.c.hc, e.c.hidden }, h);
            try c.take("pre_in", l, "float32", &.{ R, e.c.hc }, pre);
        }
        if (lay.engram_wkv) |ew| try c.take("e_in", l, "bfloat16", &.{ R, ew.k }, try c.rd.engramIn(e, l, ew.k));
        const rows = e.ringBytes() / (hd * 2);
        try c.take("ring", l, "bfloat16", &.{ rows, hd }, c.rings[l] + c.slot() * e.ringBytes());
        if (lay.comp_wkv != null and c.cs.raw_kv[l] != 0) {
            const off = c.slot() * prompt.raw_rows * hd * 4;
            try c.take("raw_kv", l, "float32", &.{ prompt.raw_rows, hd }, c.cs.raw_kv[l] + off);
            try c.take("raw_sc", l, "float32", &.{ prompt.raw_rows, hd }, c.cs.raw_score[l] + off);
        }
    }

    /// The streams after a step that made them, with the coefficients it left.
    fn streams(ctx: *anyopaque, what: round.StreamsAt, l: usize, h: u64, pre: u64) anyerror!void {
        const c: *Capture = @ptrCast(@alignCast(ctx));
        if (!c.dead) c.mixed(what, l, h, pre) catch |err| c.fail(err);
    }

    fn mixed(c: *Capture, what: round.StreamsAt, l: usize, h: u64, pre: u64) !void {
        const e = c.e;
        const rd = c.rd;
        const R = rd.r;
        const hc = e.c.hc;
        try e.s.synchronize();
        const names: [5][]const u8 = switch (what) {
            .gate => .{ "h_gate", "", "", "", "" },
            .attn => .{ "h1", "pre_a", "post_a", "comb_a", "xA" },
            .ffn => .{ "h2", "pre_f", "post_f", "comb_f", "xF" },
            .last => .{ "h_last", "pre_last", "", "", "" },
        };
        try c.take(names[0], l, "bfloat16", &.{ R, hc, e.c.hidden }, h);
        if (what == .gate) return c.take("ekv", l, "bfloat16", &.{ R, e.w.layers[l].engram_wkv.?.n }, rd.ekv);
        try c.take(names[1], l, "float32", &.{ R, hc }, pre);
        if (what == .last) return;
        try c.take(names[2], l, "float32", &.{ R, hc }, rd.post);
        try c.take(names[3], l, "float32", &.{ R, hc, hc }, rd.comb);
        try c.take(names[4], l, "bfloat16", &.{ R, e.c.hidden }, rd.x);
    }

    fn at(ctx: *anyopaque, what: round.Point, l: usize, dev: u64) anyerror!bool {
        const c: *Capture = @ptrCast(@alignCast(ctx));
        if (!c.dead) c.point(what, l, dev) catch |err| c.fail(err);
        return true;
    }

    fn point(c: *Capture, what: round.Point, l: usize, dev: u64) !void {
        const e = c.e;
        const R = c.rd.r;
        const d = e.c.hidden;
        const slots = e.slots();
        switch (what) {
            .attn_out, .attn_gather, .moe_gather, .route_in, .route_pick, .route_wts, .logits => try e.s.synchronize(),
            else => return,
        }
        switch (what) {
            .attn_out => try c.attention(l),
            .attn_gather => try c.take("ga", l, "float32", &.{ 2, R, d }, dev),
            .moe_gather => try c.take("gm", l, "float32", &.{ 2, R, d }, dev),
            .route_in => try c.take("gl", l, "float32", &.{ R, @max(tri_norm.gateParts(R, d, e.c.experts), 1), e.c.experts }, dev),
            .route_pick => try c.take("pick", l, "int32", &.{ R, slots }, dev),
            .route_wts => try c.take("wts", l, "float32", &.{ R, slots }, dev),
            .logits => {
                try c.take("xc", l, "bfloat16", &.{ R, d }, c.rd.xc);
                try c.take("logits", l, "float32", &.{ R, 2 * @as(usize, e.w.head.n) }, dev);
            },
            else => unreachable,
        }
    }

    /// What a layer's attention left in the round's buffers, this rank's heads.
    fn attention(c: *Capture, l: usize) !void {
        const e = c.e;
        const rd = c.rd;
        const lay = e.w.layers[l];
        const R = rd.r;
        const hd = e.c.head_dim;
        const ql = e.c.q_lora;
        const ih: usize = e.c.index_heads;
        const id: usize = e.c.index_head_dim;
        try c.take("qa", l, "bfloat16", &.{ R, ql }, rd.qa);
        try c.take("ykv", l, "bfloat16", &.{ R, hd }, rd.ykv);
        try c.take("qr", l, "bfloat16", &.{ R, ql }, rd.qr);
        try c.take("kout", l, "bfloat16", &.{ R, hd }, rd.kout);
        try c.take("xq", l, "float16", &.{ R, ql }, rd.xhq);
        try c.take("q", l, "bfloat16", &.{ R, e.heads(), hd }, rd.q);
        try c.take("o", l, "bfloat16", &.{ R, e.heads(), hd }, rd.o);
        try c.take("xo", l, "float16", &.{ lay.groups, R, lay.wo_a[0].k }, rd.xhwo);
        try c.take("u", l, "bfloat16", &.{ R, lay.groups * lay.wo_a[0].n }, rd.u);
        try c.take("xb", l, "float16", &.{ R, lay.wo_b.k }, rd.xb);
        if (lay.comp_wkv != null) {
            try c.take("ckv", l, if (lay.ratio == 1) "bfloat16" else "float32", &.{ R, hd }, rd.ckv);
            if (lay.comp_wgate != null) try c.take("cgate", l, "float32", &.{ R, hd }, rd.cgate);
            try c.take("lat_roped", l, "bfloat16", &.{ R, hd }, rd.lat);
            try c.take("ikp", l, "bfloat16", &.{ R, id }, rd.ikp);
        }
        if (lay.ratio != 0 and lay.idx_wq_b != null) {
            try c.take("xiq", l, "float16", &.{ R, ql }, rd.xhq + R * ql * 2);
            try c.take("iq4", l, "bfloat16", &.{ R, ih, id }, rd.iq4);
            try c.take("iw", l, "bfloat16", &.{ R, ih }, rd.iw);
            if (l == e.c.candidate_source and rd.has_cblk) try c.take("cblk", l, "int32", &.{ R, e.c.candidate_blocks }, rd.cblk);
        }
        if (lay.ratio != 0) try c.take("top", l, "int64", &.{ R, rd.kk }, rd.cidx);
    }

    /// After the round (its stream synchronized): the stored compressed rows and index keys, then the two files.
    pub fn finish(c: *Capture) void {
        if (!c.dead) c.end() catch |err| c.fail(err);
    }

    fn end(c: *Capture) !void {
        const e = c.e;
        const hd = e.c.head_dim;
        const id = e.c.index_head_dim;
        const R = c.rows.ids.len;
        const base: u64 = @intCast(if (c.rows.bases) |v| v[0] else c.rows.base);
        const deepest: u64 = @intCast(c.rows.pos[R - 1]);
        try e.s.synchronize();
        for (e.w.layers, 0..) |lay, l| {
            if (lay.comp_wkv == null) continue;
            const r: u64 = lay.ratio;
            const n: usize = @intCast(deepest / r + 1);
            const b = base / r;
            try c.take("comp", l, "uint8", &.{ n, hd / 2 }, c.cs.comp_codes[l] + b * (hd / 2));
            try c.take("comp_s", l, "uint8", &.{ n, hd / 16 }, c.cs.comp_scales[l] + b * (hd / 16));
            if (lay.idx_wk == null) continue;
            try c.take("ikeys", l, "uint8", &.{ n, id / 2 }, c.cs.idx_codes[l] + b * (id / 2));
            try c.take("ikeys_s", l, "uint8", &.{ n, id / 32 }, c.cs.idx_scales[l] + b * (id / 32));
        }
        try c.write(e.comm.rank, base);
    }

    fn write(c: *Capture, rank: u32, base: u64) !void {
        var dg: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(c.bytes.items, &dg, .{});
        var j: std.ArrayList(u8) = .empty;
        defer j.deinit(c.gpa);
        try j.print(c.gpa, "{{\"schema\": \"dsv41-capture/1\", \"rank\": {d}, \"round\": {d}, \"ids\": {f}, \"pos\": {f}, \"slot\": {d}, \"base\": {d}, \"bucket\": {d}, \"own\": [{d}, {d}], \"split_keys\": {},\n\"bytes\": {d}, \"sha256\": \"{s}\",\n\"tensors\": [\n{s}\n]}}\n", .{
            rank, c.n, std.json.fmt(c.rows.ids, .{}), std.json.fmt(c.rows.pos, .{}), c.slot(), base, c.rd.bucket, if (c.rd.own) |o| o.first else 0, if (c.rd.own) |o| o.end else c.rows.ids.len, c.rd.by_keys, c.bytes.items.len, std.fmt.bytesToHex(dg, .lower), c.index.items,
        });
        const cwd = std.Io.Dir.cwd();
        var nb: [1024]u8 = undefined;
        try cwd.writeFile(c.io, .{ .sub_path = try std.fmt.bufPrint(&nb, "{s}/r{d}.rank{d}.bin", .{ c.dir, c.n, rank }), .data = c.bytes.items, .flags = .{ .exclusive = true } });
        try cwd.writeFile(c.io, .{ .sub_path = try std.fmt.bufPrint(&nb, "{s}/r{d}.rank{d}.json", .{ c.dir, c.n, rank }), .data = j.items, .flags = .{ .exclusive = true } });
        std.log.info("dsv41: CAPTURE: rank {d} round {d}: {d} rows at {d}, {d} tensors, {d} bytes", .{ rank, c.n, c.rows.ids.len, c.rows.pos[0], c.items, c.bytes.items.len });
    }
};

test "TF_DS_CAPTURE: the rounds taken are the first full ones of the asked width in the asked pass" {
    var r = try Rule.parse("2:2:3:1000");
    const Case = struct { start: u64, rows: usize = 3, windows: usize = 1, full: bool = true, want: bool = false };
    for ([_]Case{
        .{ .start = 12 }, // the start probe, below MINPOS
        .{ .start = 1000 }, .{ .start = 1003 }, .{ .start = 1004 }, // the first pass
        .{ .start = 900, .rows = 1 }, // another short request between them
        .{ .start = 1000, .rows = 2 }, // the second pass opens on a narrower round
        .{ .start = 1002, .full = false },
        .{ .start = 1003, .windows = 2 },
        .{ .start = 1005, .want = true },
        .{ .start = 1006, .want = true },
        .{ .start = 1009 }, // enough
        .{ .start = 1000 }, // the third pass
    }) |x| try std.testing.expectEqual(x.want, r.takes(x.start, x.rows, x.windows, x.full));
    for ([_][]const u8{ "", "1", "1:2:3", "0:1:3:5", "1:0:3:5", "1:17:3:5", "1:1:0:5", "1:1:9:5", "1:1:3:x", "1:1:3:5:6" }) |t| try std.testing.expectError(error.BadCapture, Rule.parse(t));
}

/// A device whose every copy to the host brings the source's address, then zeros.
const FakeDevice = struct {
    var driver: gpu.Driver = undefined;
    var fail_at: usize = 0; // this copy and those after it fail (0: none)
    var copies: usize = 0;

    fn copy(dst: gpu.abi.Ptr, src: gpu.abi.Ptr, n: usize) callconv(.c) gpu.abi.Result {
        copies += 1;
        if (fail_at != 0 and copies >= fail_at) return 600;
        const to = @as([*]u8, @ptrCast(dst.?))[0..n];
        @memset(to, 0);
        @memcpy(to[0..8], std.mem.asBytes(&@as(u64, @intFromPtr(src))));
        return 0;
    }
    fn sync(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
};

test "a captured round's files: each tensor once at its place with its buffer's bytes, both ranks; a failed copy ends the captures" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the fake device is HIP's
    const weights = @import("weights.zig");
    const coll = @import("coll.zig");
    const F = FakeDevice;
    const io = std.testing.io;
    var state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    F.driver.api.hipMemcpyDtoH = F.copy;
    F.driver.api.hipStreamSynchronize = F.sync;
    var c: @import("config.zig").Config = undefined;
    inline for (.{ .{ "hidden", 5120 }, .{ "heads", 64 }, .{ "head_dim", 512 }, .{ "q_lora", 1280 }, .{ "window", 128 }, .{ "experts", 384 }, .{ "top_k", 6 }, .{ "index_heads", 32 }, .{ "index_head_dim", 128 }, .{ "index_topk", 512 }, .{ "candidate_source", 20 }, .{ "candidate_blocks", 2048 }, .{ "hc", 4 } }) |x| @field(c, x[0]) = x[1];
    const lin = struct {
        fn f(k: u32, n: u32) weights.Linear {
            return .{ .words = 0, .suh = 0, .svh = 0, .k = k, .n = n, .k2 = 10 };
        }
    }.f;
    var layers: [40]weights.Layer = undefined;
    var rings: [40]u64 = undefined;
    var cs: prompt.Caches = .{ .slots = 4 };
    for (&layers, &rings, 0..) |*lay, *ring, l| {
        lay.* = .{ .idx = @intCast(l), .ratio = if (l < 2) 0 else if (l < 20) 2 else 1, .wo_b = lin(4096, 5120) };
        lay.wo_a = @splat(lin(4096, 1024));
        if (l == 1 or l == 14) lay.engram_wkv = lin(3072, 25600);
        if (l == 2 or l == 8 or l == 14 or l == 20) {
            lay.comp_wkv = lin(5120, 512);
            lay.idx_wk = lin(512, 128);
            if (l < 20) lay.comp_wgate = lin(5120, 512);
            const at = (0x100 + l) << 32;
            cs.comp_codes[l] = at;
            cs.comp_scales[l] = at + 0x1000_0000;
            cs.idx_codes[l] = at + 0x2000_0000;
            cs.idx_scales[l] = at + 0x3000_0000;
            if (l < 20) cs.raw_kv[l] = at + 0x4000_0000;
            if (l < 20) cs.raw_score[l] = at + 0x5000_0000;
        }
        if (l == 2 or l == 8 or l == 14 or (l >= 20 and l % 4 == 0)) lay.idx_wq_b = lin(1280, 4096);
        ring.* = (0x200 + l) << 32;
    }
    var w: weights.Weights = undefined;
    w.layers = &layers;
    w.head = lin(5120, 64640);
    var rd: round.Round = undefined;
    inline for (.{ "post", "comb", "x", "ekv", "e_in", "ekg", "qa", "ykv", "qr", "kout", "xhq", "q", "o", "xhwo", "u", "xb", "ckv", "cgate", "lat", "ikp", "iq4", "iw", "cblk", "cidx", "xc" }, 1..) |n, i| @field(rd, n) = @as(u64, i) << 40;
    rd.r = 3;
    rd.kk = 512;
    rd.has_cblk = true;
    rd.head = .full;
    rd.bucket = 1024;
    rd.own = null;
    rd.by_keys = false;
    const ids = [_]i64{ 5, 6, 7 };
    const pos = [_]i64{ 901, 902, 903 };
    const rows: round.Rows = .{ .ids = &ids, .pos = &pos, .slots = &.{ 2, 2, 2 }, .bases = &.{ 4096, 4096, 4096 }, .ends = &.{ 8192, 8192, 8192 } };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // TF_CAPTURE_TEST_OUT keeps the files (capture.py layout reads them)
    const dir = if (std.c.getenv("TF_CAPTURE_TEST_OUT")) |v| std.mem.span(v) else try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    for (0..2) |rank| {
        var fake: u8 = 0;
        const cm: coll.Coll = .{ .ptr = &fake, .vtable = undefined, .rank = @intCast(rank), .world = 2, .capturable = true };
        var e: prompt.Engine = undefined;
        e.d = &F.driver;
        e.s = .{ .d = &F.driver, .handle = null };
        e.c = &c;
        e.w = &w;
        e.comm = &cm;
        e.world = 2;
        e.two = null;
        e.round_engram = .off;
        var cap: Capture = .{ .gpa = a, .io = io, .dir = dir, .rule = try .parse("1:2:3:0") };
        const p = cap.begin(&e, &rd, &cs, &rings, rows).?;
        const h: u64 = 0x80 << 40;
        const H = struct {
            fn round_(q: round.Probe, ls: []const weights.Layer) !void {
                for (ls, 0..) |lay, l| {
                    const x = h + (@as(u64, l) << 32);
                    try std.testing.expect(!try q.anchor.?(q.ctx, l, x, x + 1));
                    if (lay.engram_wkv != null) try q.streams.?(q.ctx, .gate, l, x + 2, x + 1);
                    try q.streams.?(q.ctx, .attn, l, x + 3, x + 4);
                    for ([_]round.Point{ .attn_in, .attn_out, .attn_gather }) |at| try std.testing.expect(try q.at(q.ctx, at, l, x + 5));
                    try q.streams.?(q.ctx, .ffn, l, x + 6, x + 7);
                    for ([_]round.Point{ .moe_in, .moe_out, .route_in, .route_pick, .route_wts, .moe_gather }) |at| try std.testing.expect(try q.at(q.ctx, at, l, x + 0x10 + @backingInt(at)));
                }
                try q.streams.?(q.ctx, .last, ls.len, h + 8, h + 9);
                for ([_]round.Point{ .head_cols, .logits, .taps }) |at| try std.testing.expect(try q.at(q.ctx, at, ls.len, h + 0x10 + @backingInt(at)));
            }
        };
        try H.round_(p, &layers);
        cap.finish();
        try std.testing.expect(!cap.dead);
        const cwd = std.Io.Dir.cwd();
        const bin = try cwd.readFileAllocOptions(io, try std.fmt.allocPrint(a, "{s}/r1.rank{d}.bin", .{ dir, rank }), a, .unlimited, .@"64", null);
        const text = try cwd.readFileAllocOptions(io, try std.fmt.allocPrint(a, "{s}/r1.rank{d}.json", .{ dir, rank }), a, .unlimited, .@"8", null);
        const j = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        try std.testing.expectEqual(@as(i64, @intCast(bin.len)), j.value.object.get("bytes").?.integer);
        const list = j.value.object.get("tensors").?.array.items;
        try std.testing.expectEqual(cap.items, list.len);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var end: usize = 0;
        for (list) |t| {
            const f = t.array.items;
            const name = f[0].string;
            const l: u64 = @intCast(f[1].integer);
            const off: usize = @intCast(f[4].integer);
            const n: usize = @intCast(f[5].integer);
            try std.testing.expect(off % 64 == 0 and off >= end and off + n <= bin.len);
            end = off + n;
            try std.testing.expect(!(try seen.getOrPut(a, try std.fmt.allocPrint(a, "{s}.{d}", .{ name, l }))).found_existing);
            const x = h + (l << 32);
            const src = (0x100 + l) << 32;
            const from = std.mem.bytesToValue(u64, bin[off..][0..8]);
            const Want = struct { []const u8, u64 };
            const want: ?u64 = for ([_]Want{
                .{ "h_in", x },        .{ "pre_in", x + 1 }, .{ "h_gate", x + 2 },  .{ "h1", x + 3 },    .{ "pre_a", x + 4 }, .{ "ga", x + 5 },     .{ "h2", x + 6 },       .{ "pre_f", x + 7 },
                .{ "h_last", h + 8 },  .{ "pre_last", h + 9 }, .{ "post_a", rd.post }, .{ "post_f", rd.post }, .{ "comb_a", rd.comb }, .{ "comb_f", rd.comb }, .{ "xA", rd.x }, .{ "xF", rd.x },
                .{ "e_in", rd.e_in },  .{ "ekv", rd.ekv },   .{ "xo", rd.xhwo },    .{ "top", rd.cidx }, .{ "xq", rd.xhq },    .{ "xiq", rd.xhq + 3 * 1280 * 2 }, .{ "lat_roped", rd.lat },
                .{ "logits", h + 0x10 + @backingInt(round.Point.logits) }, .{ "gm", x + 0x10 + @backingInt(round.Point.moe_gather) }, .{ "gl", x + 0x10 + @backingInt(round.Point.route_in) },
                .{ "pick", x + 0x10 + @backingInt(round.Point.route_pick) }, .{ "wts", x + 0x10 + @backingInt(round.Point.route_wts) },
                .{ "ring", (0x200 + l) << 32 | 2 * 144 * 1024 }, .{ "raw_kv", src + 0x4000_0000 + 2 * 64 * 2048 }, .{ "raw_sc", src + 0x5000_0000 + 2 * 64 * 2048 },
                .{ "comp", src + (if (l < 20) @as(u64, 2048) else 4096) * 256 }, .{ "comp_s", src + 0x1000_0000 + (if (l < 20) @as(u64, 2048) else 4096) * 32 },
                .{ "ikeys", src + 0x2000_0000 + (if (l < 20) @as(u64, 2048) else 4096) * 64 }, .{ "ikeys_s", src + 0x3000_0000 + (if (l < 20) @as(u64, 2048) else 4096) * 4 },
            }) |x_| {
                if (std.mem.eql(u8, x_[0], name)) break x_[1];
            } else null;
            const same = inline for (.{ "qa", "ykv", "qr", "kout", "q", "o", "u", "xb", "ckv", "cgate", "ikp", "iq4", "iw", "cblk", "xc" }) |n_| {
                if (std.mem.eql(u8, n_, name)) break @field(rd, n_);
            } else null;
            try std.testing.expectEqual(want orelse same orelse return error.UnknownTensor, from);
        }
        // the files are never written over, and a failed step ends the captures without an error
        cap.n = 0;
        cap.end() catch |err| try std.testing.expectEqual(error.PathAlreadyExists, err);
        const q = cap.begin(&e, &rd, &cs, &rings, .{ .ids = &ids, .pos = &.{ 905, 906, 907 }, .slots = rows.slots, .bases = rows.bases, .ends = rows.ends }).?;
        F.copies = 0;
        F.fail_at = 9;
        defer F.fail_at = 0;
        try H.round_(q, &layers);
        cap.finish();
        try std.testing.expect(cap.dead and F.copies == 9);
        cap.rule.taken = 0;
        try std.testing.expect(cap.begin(&e, &rd, &cs, &rings, .{ .ids = &ids, .pos = &.{ 909, 910, 911 } }) == null);
    }
}
