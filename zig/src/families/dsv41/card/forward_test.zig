//! forward.zig through Model.verify on either rank, with a fake card and a fake link that write down who was called when,
//! a HIP runtime that only counts, and real Engram tables (small ones) read by the real queue. No GPU work.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const forward = @import("forward.zig");
const state = @import("state.zig");
const engram = @import("../engram.zig");
const engram_io = @import("../engram_io.zig");
const engram_aio = @import("../engram_aio.zig");
const exl3_experts = @import("../exl3_experts.zig");
const prompt = @import("../prompt.zig");
const round = @import("../round.zig");
const config = @import("../config.zig");
const coll = @import("../coll.zig");
const model = @import("../model.zig");
const lanes = @import("../lanes.zig");
const link = @import("../link.zig");
const lanes_core = @import("lanes");
const Stream = lanes_core.Stream;
const fill_api = @import("fill_api.zig");
const slab = api.slab;
const Model = model.Model;
const t = std.testing;
const gpa = std.heap.c_allocator;

const Ev = enum { image, pool, begin, queue_round, launches, card_finish, link_finish, card_check, coll_check, card_logits, upload, sync, image_back, pool_back, push, pull, kept };

/// What happened, a run of equal events once, and the call to fail.
pub const Log = struct {
    var got: [64]Ev = undefined;
    var n: usize = 0;
    var launches: usize = 0;
    var fail: ?Ev = null;
    var fail_launch: ?usize = null;

    fn note(e: Ev) error{Refused}!void {
        if (n == 0 or got[n - 1] != e) {
            got[n] = e;
            n += 1;
        }
        if (fail == e) return error.Refused;
    }
    pub fn reset() void {
        n = 0;
        launches = 0;
        fail = null;
        fail_launch = null;
    }
    fn expect(want: []const Ev) !void {
        try t.expectEqualSlices(Ev, want, got[0..n]);
    }
};

const rows_a_table = 24 * 7;
const cap = 4 * slab.piece_positions;

pub const Rig = struct {
    f: exl3_experts.FakeDecode,
    log: @import("../tri.zig").Log,
    c: config.Config,
    w: @import("../weights.zig").Weights,
    layers: [slab.layers]@import("../weights.zig").Layer,
    cc: coll.Coll,
    rings: [slab.layers]u64,
    tmp: std.testing.TmpDir,
    tables: engram_io.Tables,
    pool: *engram_io.Pool,
    arena: std.heap.ArenaAllocator,
    embed: []u16,
    cand: [slab.max_rows * 2 * round.cand_stride]u8 align(64),
    ctx: gpu.Context,
    m: Model,
    j: forward.Join,

    /// Asked of the card in the middle of a round: what must and must not be there yet.
    var now: *Rig = undefined;

    pub fn init(r: *Rig, rank: u32) !void {
        now = r;
        Log.reset();
        r.arena = .init(gpa);
        const a = r.arena.allocator();
        var y: config.Why = .{};
        r.c = try config.parse(a, config.test_config, &y);
        r.f.init();
        gpu.launch.before = before;
        r.f.driver.api.hipMemcpyHtoDAsync = upload;
        r.f.driver.api.hipMemcpyDtoHAsync = download;
        r.f.driver.api.hipMemcpyDtoH = copyBack;
        r.f.driver.api.hipMemcpyDtoDAsync = across;
        r.f.driver.api.hipMalloc = malloc;
        r.f.driver.api.hipFree = free;
        r.f.driver.api.hipStreamQuery = idle;
        r.f.driver.api.hipStreamSynchronize = synchronize;
        r.log = .{ .gpa = gpa };
        r.m = undefined;
        const m = &r.m;
        r.f.engine(&m.eng, &r.c, &r.log);
        for (&r.layers, 0..) |*l, i| l.* = .{ .idx = @intCast(i), .ratio = 1, .experts = exl3_experts.FakeDecode.table };
        r.w.layers = &r.layers;
        m.eng.w = &r.w;
        m.eng.d = &r.f.driver;
        m.eng.world = 2;
        m.eng.experts_split = .{ .layers = 12 };
        r.f.comm.rank = rank;
        r.cc = .{ .ptr = r, .vtable = &.{ .all_gather = undefined, .abort = undefined, .close = undefined, .check = collCheck }, .rank = rank, .world = 2, .capturable = false };
        m.coll = r.cc;
        m.stream = m.eng.s;
        m.ch.xsd = exl3_experts.FakeDecode.scratch;
        // the Round as round.Part.card leaves it: every other buffer 0
        inline for (@typeInfo(round.Round).@"struct".field_names) |name| if (@FieldType(round.Round, name) == u64) {
            @field(m.rd, name) = 0;
        };
        m.rd.left_out = 1;
        inline for (round.card_fields, 1..) |name, i| @field(m.rd, name) = i << 24;
        m.amax = 0x9000000;
        m.io = t.io;
        m.head_argmax = .on;
        m.tile_select = .off;
        m.dense_fuse = .off;
        m.round_index = .off;
        m.split_keys = .off;
        m.round_engram = .off;
        m.prof = false;
        m.graphs = null;
        m.eh = null;
        m.dr = null;
        m.ev_head = null;
        m.vocab = slab.vocab;
        m.context_cap = cap;
        m.streams = 4;
        m.spans = .empty;
        r.ctx = .{ .d = &r.f.driver, .device = 0 };
        m.ctx = &r.ctx;
        m.logits = try a.alloc(f32, slab.max_rows * slab.vocab);
        r.cand = @splat(0);
        m.cand_buf = .{ .d = &r.f.driver, .bytes = &r.cand };
        r.rings = @splat(0x100000);
        m.rings = &r.rings;
        m.ring_view = try a.alloc(u64, slab.layers);
        m.caches = .{ .cap = cap, .slots = 4 };
        for (slab.pool_layers, slab.pool_ratio) |l, ratio| {
            m.caches.comp_codes[l] = 0x200000;
            m.caches.comp_scales[l] = 0x200000;
            m.caches.idx_codes[l] = 0x200000;
            m.caches.idx_scales[l] = 0x200000;
            if (ratio == 2) {
                m.caches.raw_kv[l] = 0x300000;
                m.caches.raw_score[l] = 0x300000;
            }
        }
        const fun = struct {
            fn at(d: *gpu.Driver, h: usize) gpu.Function {
                return .{ .d = d, .handle = @ptrFromInt(h) };
            }
        }.at;
        r.embed = try a.alloc(u16, 64 * slab.hidden);
        for (r.embed, 0..) |*v, i| v.* = @truncate(i *% 40503);
        const mem = try api.Slab.map();
        mem.init(rank, 500 * std.time.ns_per_ms);
        r.j = .{ .pinned = undefined, .side = .{
            .gpa = gpa,
            .rank = rank,
            .mem = mem,
            .hip = 0x40000000,
            .kernels = .{ .take = fun(&r.f.driver, 0x100), .give = fun(&r.f.driver, 0x200), .give1 = fun(&r.f.driver, 0x300), .tail = fun(&r.f.driver, 0x400) },
            .link = .{ .ptr = r, .vtable = &.{ .begin = begin, .finish = linkFinish, .push = push, .pull = pull, .close = nothing } },
            .card = if (rank == 0) .{ .ptr = r, .vtable = &.{ .queueRound = queueRound, .finish = cardFinish, .check = cardCheck, .logits = cardLogits, .image = image, .pool = poolRows, .close = nothing } } else null,
            .embed = r.embed,
        } };
        m.card = &r.j;
        m.card_fill = null;
        try r.openEngram(a);
    }

    fn openEngram(r: *Rig, a: std.mem.Allocator) !void {
        r.tmp = t.tmpDir(.{ .iterate = true });
        const n = rows_a_table;
        const l = r.c.engram_layers.slice();
        const one = n * 264;
        const json = try std.fmt.allocPrint(a, "{{\"layers.{d}.engram.embed.weight\":{{\"dtype\":\"U8\",\"shape\":[{d},256],\"data_offsets\":[0,{d}]}},\"layers.{d}.engram.embed.scale\":{{\"dtype\":\"U8\",\"shape\":[{d},8],\"data_offsets\":[{d},{d}]}}," ++
            "\"layers.{d}.engram.embed.weight\":{{\"dtype\":\"U8\",\"shape\":[{d},256],\"data_offsets\":[{d},{d}]}},\"layers.{d}.engram.embed.scale\":{{\"dtype\":\"U8\",\"shape\":[{d},8],\"data_offsets\":[{d},{d}]}}}}", .{ l[0], n, n * 256, l[0], n, n * 256, one, l[1], n, one, one + n * 256, l[1], n, one + n * 256, 2 * one });
        const file = try a.alloc(u8, 8 + json.len + 2 * one);
        std.mem.writeInt(u64, file[0..8], json.len, .little);
        @memcpy(file[8..][0..json.len], json);
        for (file[8 + json.len ..], 0..) |*b, i| b.* = @intCast(100 + (i * 7 + i / 251) % 60);
        try r.tmp.dir.writeFile(t.io, .{ .sub_path = "e.safetensors", .data = file });
        r.tables = try engram_io.Tables.open(gpa, t.io, try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &r.tmp.sub_path }));
        r.pool = try engram_io.Pool.init(gpa, t.io, 2);
        const map = try a.alloc(i32, 64);
        for (map, 0..) |*x, i| x.* = @intCast(i);
        var h: engram.Hasher = .{ .layers = 2, .ngram = r.c.engram_ngram, .heads = r.c.engram_heads, .mult = @splat(@splat(0)), .map = map, .pad = 0 };
        for (0..2) |x| {
            for (0..h.ngram) |i| h.mult[x][i] = @intCast(2 * (i + 3 * x) + 1);
            for (0..h.cols()) |k| {
                h.primes[x][k] = 7;
                h.offsets[x][k] = @intCast(7 * k);
            }
        }
        r.j.eh = try prompt.EngramHost.init(a, &r.c, h, &r.tables, r.pool, 0, 1, 2 * slab.max_rows);
        r.j.aio = try engram_aio.Aio.init(gpa, t.io, 2048);
        r.j.eh.aio = r.j.aio;
    }

    pub fn deinit(r: *Rig) void {
        r.j.aio.?.deinit();
        r.pool.deinit(gpa);
        r.tables.close();
        r.tmp.cleanup();
        r.j.side.mem.unmap();
        r.log.deinit();
        r.f.deinit();
        r.arena.deinit();
    }

    // the fakes
    fn before(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
        if (Log.fail_launch == Log.launches) return error.Invalid;
        Log.launches += 1;
        Log.note(.launches) catch return error.Invalid;
        std.debug.assert(!now.engramUp(0) and !now.engramUp(1)); // (never waited for before the iGPU has its work)
    }
    fn upload(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        if (now.j.live or Log.n > 0 and Log.got[Log.n - 1] == .card_logits) Log.note(.upload) catch {};
        return 0;
    }
    fn download(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn copyBack(_: ?*anyopaque, _: ?*anyopaque, _: usize) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn idle(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn synchronize(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        Log.note(.sync) catch return gpu.abi.error_not_ready; // (the one result Driver.check does not log)
        return 0;
    }
    fn engramUp(r: *Rig, l: usize) bool {
        return r.j.side.mem.isUp(slab.flagAt(.engram, 0, l), r.j.side.epoch);
    }
    fn published(r: *Rig) bool {
        return r.j.side.epoch != 0 and r.j.side.mem.desc().epoch == r.j.side.epoch;
    }
    fn begin(_: *anyopaque, d: *const slab.Desc) anyerror!void {
        std.debug.assert(now.published() and d.epoch == now.j.side.epoch);
        try Log.note(.begin);
    }
    fn queueRound(_: *anyopaque, d: *const slab.Desc) anyerror!void {
        std.debug.assert(now.published() and !now.engramUp(0));
        for (0..d.rows) |i| std.debug.assert(std.mem.eql(u8, now.j.side.mem.mem[slab.emb_off + i * slab.x_row ..][0..slab.x_row], std.mem.sliceAsBytes(now.embed[@as(usize, @intCast(d.id[i])) * slab.hidden ..][0..slab.hidden])));
        try Log.note(.queue_round);
    }
    fn cardFinish(_: *anyopaque) anyerror!void {
        try Log.note(.card_finish);
    }
    fn linkFinish(_: *anyopaque) coll.Error!void {
        Log.note(.link_finish) catch return error.PeerLost;
    }
    fn cardCheck(_: *anyopaque) coll.Error!void {
        Log.note(.card_check) catch return error.CollectiveFailed;
    }
    fn cardLogits(_: *anyopaque, rows: usize) anyerror!void {
        try Log.note(.card_logits);
        for (std.mem.bytesAsSlice(f32, now.j.side.mem.mem[slab.logits_off..][0 .. rows * slab.logits_row]), 0..) |*v, i| v.* = @floatFromInt(i % 1000);
    }
    fn image(_: *anyopaque, dir: api.Card.Dir, _: usize, _: usize) anyerror!void {
        try Log.note(if (dir == .to_card) .image else .image_back);
    }
    fn poolRows(_: *anyopaque, dir: api.Card.Dir, _: usize, _: usize, _: usize, _: usize) anyerror!void {
        try Log.note(if (dir == .to_card) .pool else .pool_back);
    }
    fn collCheck(_: *anyopaque) coll.Error!void {
        Log.note(.coll_check) catch return error.CollectiveFailed;
    }
    fn nothing(_: *anyopaque) void {}
    fn across(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        Log.note(.kept) catch return gpu.abi.error_not_ready;
        return 0;
    }
    fn malloc(p: *?*anyopaque, _: usize) callconv(.c) gpu.abi.Result {
        p.* = @ptrFromInt(0x50000000);
        return 0;
    }
    fn free(_: ?*anyopaque) callconv(.c) gpu.abi.Result {
        return 0;
    }

    // rank 0's messages on the card's link, as rank 1 finds them
    const Msg = struct { site: slab.Site, len: usize, head: [32]u8 };
    var wire: std.ArrayList(Msg) = .empty;
    /// The end of the control link where rank 1 reads: the frame must be in it before the first message.
    var control: std.c.fd_t = -1;

    fn push(_: *anyopaque, site: slab.Site, bytes: []const u8) coll.Error!void {
        var b: [1]u8 = undefined;
        std.debug.assert(std.c.recv(control, &b, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT) == 1);
        Log.note(.push) catch return error.PeerLost;
        var m: Msg = .{ .site = site, .len = bytes.len, .head = @splat(0) };
        @memcpy(m.head[0..@min(32, bytes.len)], bytes[0..@min(32, bytes.len)]);
        wire.append(gpa, m) catch return error.CollectiveFailed;
    }
    fn pull(_: *anyopaque, site: slab.Site, out: []u8) coll.Error!void {
        Log.note(.pull) catch return error.PeerLost;
        if (wire.items.len == 0) return error.Timeout;
        const m = wire.orderedRemove(0);
        if (m.site != site or m.len != out.len) return error.Mismatch;
        @memcpy(out[0..@min(32, out.len)], m.head[0..@min(32, out.len)]);
    }

    fn verify(r: *Rig, rows: round.Rows, head: round.HeadMode) !void {
        return r.m.verify(rows, &.{ false, false }, .none, head);
    }
};

/// Two streams: 2 rows of slot 3 at position 100, 3 rows of slot 0 at 40.
const Two = struct {
    var a: [102]i32 = undefined;
    var b: [43]i32 = undefined;
    var wins: [2]round.Window = undefined;
    fn rows() round.Rows {
        for (&a, 0..) |*x, i| x.* = @intCast(1 + i % 60);
        for (&b, 0..) |*x, i| x.* = @intCast(1 + (i * 5) % 60);
        wins = .{ .{ .row = 0, .n = 2, .seq = &a }, .{ .row = 2, .n = 3, .seq = &b } };
        const s = struct {
            var ids: [5]i64 = undefined;
        };
        s.ids = .{ a[100], a[101], b[40], b[41], b[42] };
        return .{ .ids = &s.ids, .pos = &.{ 100, 101, 40, 41, 42 }, .slots = &.{ 3, 3, 0, 0, 0 }, .bases = &.{ 8192, 8192, 0, 0, 0 }, .ends = &.{ 10240, 10240, 8192, 8192, 8192 }, .windows = &wins, .want = 24 };
    }
};

const rank0_order = [_]Ev{ .image, .pool, .image, .pool, .begin, .queue_round, .launches, .sync, .card_finish, .link_finish, .card_check, .coll_check };

test "a round through Model.verify: the calls' order on both ranks, the state moved once, Engram's rows of both halves" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(0);
    defer r.deinit();
    const rows = Two.rows();
    try r.verify(rows, .argmax);
    try Log.expect(&rank0_order);
    try t.expectEqual(322, Log.launches);
    const s = &r.j.side;
    try t.expect(s.epoch == 1 and !r.j.live and r.m.rd.r == 5 and r.m.rd.head == .argmax and r.m.rd.amax == r.m.amax);
    try t.expect(s.slots[3].owner == .card and s.slots[3].base == 8192 and s.slots[3].hip_to == 100 and s.slots[0].hip_to == 40 and s.slots[1].owner == .hip);
    for (0..2) |l| try t.expect(!s.mem.isUp(slab.flagAt(.engram, 0, l), 1)); // (the link raises them here: rank 1 reads)
    const d0 = s.mem.desc().*;
    // the next round: the card has the state already
    Log.reset();
    try r.verify(rows, .argmax);
    try Log.expect(rank0_order[4..]);
    // a new prompt in slot 3: HIP's until its first round, which moves it again, and only it
    try r.m.fillBegin(3, 8192);
    try t.expect(s.slots[3].owner == .hip and s.slots[0].owner == .card);
    Log.reset();
    try r.verify(rows, .argmax);
    try Log.expect(rank0_order[2..]);

    var q: Rig = undefined;
    try q.init(1);
    defer q.deinit();
    try q.verify(Two.rows(), .argmax);
    try Log.expect(&.{ .begin, .launches, .sync, .link_finish, .coll_check });
    try t.expectEqual(322, Log.launches);
    try t.expectEqualSlices(u8, std.mem.asBytes(&d0), std.mem.asBytes(q.j.side.mem.desc())); // the ranks' descriptors
    try t.expect(q.j.side.slots[3].owner == .card and q.j.side.slots[3].hip_to == 100);
    // each row's 24 columns: hashed alone, read by the pool, decoded, as the slab must have them
    const eh = &q.j.eh;
    const per = 2 * 24;
    for ([_][2]usize{ .{ 0, 100 }, .{ 1, 101 }, .{ 2, 40 }, .{ 3, 41 }, .{ 4, 42 } }) |x| {
        var h: [per]i64 = undefined;
        eh.hasher.hashes(if (x[0] < 2) &Two.a else &Two.b, x[1], 1, &h);
        for (q.c.engram_layers.slice(), 0..) |li, l| {
            var w: [24 * 256]u8 = undefined;
            var sc: [24 * 8]u8 = undefined;
            try q.pool.gather(q.tables.layers.get(li).?, h[l * 24 ..][0..24], &w, &sc);
            var want: [24 * 256]u16 = undefined;
            for (0..24) |k| engram.decodeRow(w[k * 256 ..][0..256], sc[k * 8 ..][0..8], want[k * 256 ..][0..256]);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), q.j.side.mem.mem[slab.engram_off + l * slab.engram_step + x[0] * slab.engram_row ..][0..slab.engram_row]);
            try t.expect(q.j.side.mem.isUp(slab.flagAt(.engram, 0, l), 1) and !q.j.side.mem.isUp(slab.flagAt(.engram, 0, l), 2));
        }
    }
}

test "the iGPUs' own round on a Round without its buffers is refused before any launch or copy, on either rank" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| {
        var r: Rig = undefined;
        try r.init(rank);
        defer r.deinit();
        for ([_]round.HeadMode{ .full, .argmax, .candidates }) |head| {
            r.m.card = null; // round.forward's branch of verify
            try t.expectError(error.RoundBuffersLeftOut, r.verify(Two.rows(), head));
            try t.expect(Log.launches == 0 and Log.n == 0);
        }
        // and the card's round goes on as ever with what is left
        r.m.card = &r.j;
        try r.verify(Two.rows(), .argmax);
        try t.expectEqual(322, Log.launches);
    }
}

test "the check mode alone keeps the iGPUs' own round's buffers with the card on" {
    var x: forward.Settings = .{ .port = 1, .send_cpu = 2, .recv_cpu = 3, .send_cpu2 = 4, .recv_cpu2 = 5, .lib = null, .weights = null, .check = false };
    try t.expectEqual(round.Part.all, forward.Settings.roundPart(null));
    try t.expectEqual(round.Part.card, forward.Settings.roundPart(x));
    x.check = true;
    try t.expectEqual(round.Part.all, forward.Settings.roundPart(x));
}

test "a flagged candidate row reads the card's full logits, never the ranks' gather; rank 1 does nothing for it" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(0);
    defer r.deinit();
    const rows = Two.rows();
    try r.verify(rows, .candidates);
    try t.expect(!r.m.headFellBack() and r.m.rd.want == 24);
    // rank 0's flag on row 1 (the fake copies leave the host's buffer as the test wrote it)
    const at = for (0..r.cand.len) |i| {
        r.cand[i] = 1;
        if (round.candFlag(&r.cand, 0, 5, 1) != 0) break i;
        r.cand[i] = 0;
    } else unreachable;
    Log.reset();
    try r.verify(rows, .candidates);
    try t.expect(r.m.headFellBack());
    try Log.expect(&(rank0_order[4..].* ++ [_]Ev{ .card_logits, .upload, .sync }));
    const l = try r.m.roundLogits(5);
    try t.expect(l.len == 5 * slab.vocab and l[1234] == 234 and l[l.len - 1] == @as(f32, @floatFromInt((l.len - 1) % 1000)));
    r.cand[at] = 0;
    try r.verify(rows, .full);
    try t.expect((try r.m.roundLogits(5)).len == 5 * slab.vocab);
}

test "TF_DS_FORCE: a text's window of sixteen rows, and one that its end cuts, go through Lanes.verify and the card; their logits to its records" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const forced = @import("../forced.zig");
    var r: Rig = undefined;
    try r.init(0);
    defer r.deinit();
    const a = r.arena.allocator();
    var json: std.Io.Writer.Allocating = .init(a);
    try json.writer.writeAll("{\"k\": 8, \"full_every\": 100, \"texts\": [{\"name\": \"x\", \"prompt\": [1, 2, 3], \"rows\": [16], \"tokens\": [10");
    for (11..30) |i| try json.writer.print(", {d}", .{i});
    try json.writer.writeAll("]}]}");
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "texts.json", .data = json.written() });
    const at = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/", .{&dir.sub_path});
    const x = try forced.Forced.open(gpa, t.io, try std.mem.concat(a, u8, &.{ at, "texts.json" }), try std.mem.concat(a, u8, &.{ at, "a" }), null, slab.vocab, 16);
    defer x.close();
    r.m.world = 1;
    r.m.eng.round_rows = 16;
    var ln: lanes.Lanes = .{ .gpa = gpa, .m = &r.m, .peer = null, .forced = x };
    defer ln.streams.deinit(gpa);
    defer for (&ln.seqs) |*q| q.deinit(gpa);
    var s: Stream = try .init(gpa, .{ .id = "x", .prompt = &.{ 1, 2, 3 }, .max_new = 20, .eos = &.{} });
    defer s.deinit(gpa);
    try ln.streams.put(gpa, &s, .{ .slot = 0, .base = 0, .end = 8192, .forced = try x.begin(gpa, &s) });
    try t.expect(s.force.items.len == 20 and s.forcedWidth(6) == 16);
    try ln.seqs[0].appendSlice(gpa, &.{ 1, 2, 3 });
    // (the fake copies leave the host's logits as the test wrote them)
    for (0..16) |i| for (r.m.logits[i * slab.vocab ..][0..slab.vocab], 0..) |*v, id| {
        v.* = if (id == 1000 + i) 20 else -@as(f32, @floatFromInt(id % 7));
    };
    var ids: [15]u32 = undefined;
    for (&ids, 11..) |*v, i| v.* = @intCast(i);
    var pos: [16]u64 = undefined;
    for (&pos, 4..) |*v, i| v.* = i;
    var sampled: [16]u32 = undefined;
    var drafts: [15]u32 = undefined;
    var out = [_]lanes_core.backend.Verified{.{ .sampled = &sampled, .drafts = &drafts }};
    s.cache_len = 3;
    try ln.backend().verify(&.{.{ .stream = &s, .pending = 10, .held = 0, .tokens = &ids, .parents = null, .positions = &pos }}, &out);
    try t.expect(r.m.rd.head == .full and r.m.rd.r == 16 and r.j.side.epoch == 1 and x.rounds == 1);
    for (sampled, 0..) |v, i| try t.expectEqual(@as(u32, @intCast(1000 + i)), v);
    try t.expectEqualSlices(u32, &ids, &drafts);
    s.cache_len = 19;
    for (&pos, 20..) |*v, i| v.* = i;
    out[0] = .{ .sampled = sampled[0..4], .drafts = drafts[0..3] };
    try ln.backend().verify(&.{.{ .stream = &s, .pending = 26, .held = 0, .tokens = &.{ 27, 28, 29 }, .parents = null, .positions = pos[0..4] }}, &out);
    const all = try dir.dir.readFileAllocOptions(t.io, "a", a, .limited(1 << 20), .@"4", null);
    for (0..19) |j| {
        const m: *const forced.Meta = @ptrCast(@alignCast(all[forced.head_bytes + j * forced.Forced.recordBytes(8, false) ..].ptr));
        const row = if (j < 16) j else j - 16;
        try t.expect(m.done == 1 and m.j == j and m.round == @intFromBool(j >= 16) and m.row == row and m.top[0] == 1000 + row and m.target == 11 + j);
    }
}

test "what is refused before publish leaves no trace, alike on both ranks" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| {
        var r: Rig = undefined;
        try r.init(rank);
        defer r.deinit();
        const good = Two.rows();
        var bad = good;
        bad.windows = null;
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        bad = good;
        bad.ids = &.{ 1, 2, slab.vocab, 3, 4 };
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        bad = good;
        bad.windows = &.{ .{ .row = 0, .n = 2, .seq = &Two.a }, .{ .row = 2, .n = 3, .seq = Two.b[0..42] } };
        try t.expectError(error.ShortSequence, r.verify(bad, .argmax));
        bad = good;
        bad.windows = &.{.{ .row = 0, .n = 2, .seq = &Two.a }};
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        bad = good;
        bad.slots = &.{ 3, 3, 9, 9, 9 };
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        try t.expect(Log.n == 0 and r.j.side.epoch == 0 and !r.j.side.mem.failed() and r.j.side.slots[3].owner == .hip);
        try r.verify(good, .argmax); // and the next round runs
    }
}

test "every failure of a round ends the pair, with nothing of the round left and no later round" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Case = struct { rank: u32 = 0, ev: ?Ev = null, launch: ?usize = null, fault: ?slab.By = null, reads: bool = false, at: slab.At = .none };
    for ([_]Case{
        .{ .ev = .begin },
        .{ .ev = .queue_round },
        .{ .launch = 0 },
        .{ .launch = 200 },
        .{ .rank = 1, .reads = true, .at = .engram },
        .{ .ev = .card_finish },
        .{ .ev = .link_finish },
        .{ .ev = .card_check },
        .{ .fault = .igpu },
        .{ .fault = .link },
        .{ .rank = 1, .ev = .begin },
        .{ .rank = 1, .launch = 7 },
        .{ .rank = 1, .ev = .link_finish },
        .{ .rank = 1, .fault = .link },
    }) |x| {
        var r: Rig = undefined;
        try r.init(x.rank);
        defer r.deinit();
        const rows = Two.rows();
        try r.verify(rows, .argmax);
        Log.reset();
        Log.fail = x.ev;
        Log.fail_launch = x.launch;
        if (x.reads) r.j.eh.hasher.offsets[1][5] = 1 << 40;
        if (x.fault) |b| {
            // it gives up while the round runs: the driver's wait for the stream comes back, then the lines are read
            const Late = struct {
                var by: slab.By = undefined;
                fn sync(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
                    Rig.now.j.side.mem.fail(by, .{ .why = .timeout, .at = .pub_x, .group = 1, .layer = 12 });
                    return 0;
                }
            };
            Late.by = b;
            r.f.driver.api.hipStreamSynchronize = Late.sync;
        }
        try t.expectError(error.CollectiveFailed, r.verify(rows, .argmax));
        const s = &r.j.side;
        try t.expect(s.mem.failed() and !r.j.live);
        // both waited for, on every path, before the error left
        try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .link_finish) != null);
        if (x.rank == 0) try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .card_finish) != null);
        try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .coll_check) == null); // no result was read
        try t.expectEqual(x.at, s.mem.fault(.host).?.at);
        const epoch = s.epoch;
        Log.reset();
        try t.expectError(error.CollectiveFailed, r.verify(rows, .argmax));
        try t.expect(Log.n == 0 and s.epoch == epoch);
    }
}

test "any error of verify after the round is published ends the pair, the fault raised before the stream is waited for" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Order = struct {
        var raised = false;
        fn query(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            raised = Rig.now.j.side.mem.failed();
            return 0;
        }
    };
    for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |absorb| {
        var r: Rig = undefined;
        try r.init(rank);
        defer r.deinit();
        r.f.driver.api.hipStreamQuery = Order.query;
        Order.raised = false;
        if (absorb) {
            // the drafter's rings refuse the round's rows (no slot): a recoverable error by itself
            r.m.dr = undefined;
            r.m.dr.?.taps_w = 1;
            r.m.dpool = undefined;
            r.m.dpool.?.slots = 0;
        } else Log.fail = .sync; // the engine's own call fails
        try t.expectError(error.CollectiveFailed, r.m.verify(Two.rows(), &.{ true, true }, .none, .argmax));
        try t.expect(Order.raised and !r.j.live and r.j.side.mem.failed());
        try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .link_finish) != null);
        Log.reset();
        try t.expectError(error.CollectiveFailed, r.verify(Two.rows(), .argmax));
        try t.expectEqual(0, Log.n);
    };
}

test "a close with a round still queued raises the fault first" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(1);
    defer r.deinit();
    r.j.stop();
    try t.expect(!r.j.side.mem.failed()); // (no round)
    r.m.rd.head = .argmax;
    try r.j.queue(&r.m, Two.rows());
    r.j.stop();
    try t.expectEqual(slab.Why.closed, r.j.side.mem.fault(.host).?.why);
}

/// Both ranks after a first round, slot 3 a reply past its prompt of 100, the control link a socket pair.
const Chat = struct {
    r: [2]Rig,
    sv: [2]std.c.fd_t,
    ln: lanes.Lanes,
    s: Stream,

    fn init(x: *Chat) !void {
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &x.sv));
        Rig.control = x.sv[1];
        Rig.wire = .empty;
        for (&x.r, 0..) |*r, rank| {
            try r.init(@intCast(rank));
            try r.verify(Two.rows(), .argmax);
            const m = &r.m;
            m.cfg = r.c;
            m.world = 2;
            m.fan = .{};
            m.fan.links[0] = .{ .fd = x.sv[rank] };
            m.pool_cap = cap;
            m.snap_spare = null;
            m.snap_reuse = false;
            m.short = null;
            m.eprefetch = null;
            m.ahead = null;
            m.ahead_planned = false;
            m.fill_seq = &.{};
        }
        x.ln = .{ .gpa = gpa, .m = &x.r[0].m, .peer = x.r[0].m.fan.links[0] };
        x.s = try Stream.init(gpa, .{ .id = "chat", .prompt = &@as([100]u32, @splat(5)), .max_new = 1000 });
        try x.s.context.appendNTimes(gpa, 6, 400);
        try x.ln.streams.put(gpa, &x.s, .{ .slot = 3, .base = 8192, .end = 10240 });
        x.on(0);
    }

    fn deinit(x: *Chat) void {
        for (x.ln.snaps.items) |sn| {
            sn.buf.free();
            gpa.destroy(sn);
        }
        x.ln.snaps.deinit(gpa);
        x.ln.streams.deinit(gpa);
        x.ln.wire.deinit(gpa);
        x.s.deinit(gpa);
        Rig.wire.deinit(gpa);
        for ([_]usize{ 1, 0 }) |i| x.r[i].deinit();
        for (x.sv) |fd| _ = std.c.close(fd);
    }

    fn on(x: *Chat, rank: usize) void {
        Rig.now = &x.r[rank];
        Log.reset();
    }

    /// The reply reached cache_len, and the lane core keeps its state at `at`.
    fn save(x: *Chat, cache_len: usize, at: u32) !void {
        x.s.cache_len = cache_len;
        _ = try lanes.Lanes.snapSave(&x.ln, &x.s, at);
    }

    /// Rank 1 takes what rank 0 sent so far, by its own loop, and stops.
    fn follow(x: *Chat) !void {
        var done: [9]u8 = undefined;
        done[0] = 9;
        std.mem.writeInt(u64, done[1..], x.ln.step, .little);
        try x.r[0].m.fan.links[0].?.send(&done);
        x.on(1);
        try lanes.follow(gpa, &x.r[1].m);
    }

    fn move(i: usize) api.state.Move {
        return std.mem.bytesToValue(api.state.Move, &Rig.wire.items[i].head);
    }
};

test "a state kept inside a reply: the card's rows since the last one reach both ranks' HIP before it is copied" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var x: Chat = undefined;
    try x.init();
    defer x.deinit();
    try x.save(130, 128);
    // (push checks that rank 1 has the frame already)
    try Log.expect(&.{ .push, .image_back, .push, .pool_back, .push, .kept });
    try t.expectEqual(3, Rig.wire.items.len);
    try t.expectEqual(api.state.Move{ .slot = 3, .base = 8192, .from = 100, .to = 128 }, Chat.move(0));
    Log.reset();
    try x.save(258, 256);
    try Log.expect(&.{ .push, .image_back, .push, .pool_back, .push, .kept });
    try t.expectEqual(api.state.Move{ .slot = 3, .base = 8192, .from = 128, .to = 256 }, Chat.move(3));
    try x.follow();
    try Log.expect(&.{ .pull, .kept, .pull, .kept }); // each state's bytes first, then its copy
    try t.expectEqual(0, Rig.wire.items.len);
    for (&x.r) |*r| try t.expect(r.j.side.slots[3].owner == .card and r.j.side.slots[3].hip_to == 256 and !r.j.side.mem.failed());
}

test "a state of a prompt, or with the card off, is copied as ever: no byte on the card's link" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]bool{ true, false }) |card| {
        var x: Chat = undefined;
        try x.init();
        defer x.deinit();
        for (&x.r) |*r| if (card) try r.m.fillBegin(3, 8192) else {
            r.m.card = null;
        };
        x.on(0);
        try x.save(130, 128);
        try Log.expect(&.{.kept});
        try x.follow();
        try t.expectEqual(0, Rig.wire.items.len);
        try t.expect(Log.got[0] == .kept);
    }
}

/// Rank 0 with a state move that fails and a device that never comes to its end: every free would wait forever.
fn failedMove() noreturn {
    var x: Chat = undefined;
    x.init() catch std.c._exit(90);
    x.r[0].f.driver.api.hipFree = struct {
        fn never(_: ?*anyopaque) callconv(.c) gpu.abi.Result {
            for (Log.got[0..Log.n]) |e| if (e == .kept) std.c._exit(91); // (copied all the same)
            while (true) _ = std.c.nanosleep(&.{ .sec = 60, .nsec = 0 }, null);
        }
    }.never;
    Log.fail = .image_back;
    x.save(130, 128) catch {};
    std.c._exit(92);
}

test "rank 0: a move that fails while a reply's state is kept ends the pair before anything waits for the device" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const pair_exit = @import("../pair_exit.zig");
    try t.expectEqual(@as(?u8, pair_exit.code), try pair_exit.statusUnderHeldFini(failedMove, 10_000));
}

test "rank 1: a move that fails keeps nothing and takes no buffer; with its stream stuck the device counts as failed" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Stuck = struct {
        var on = false;
        var buffers: usize = 0;
        fn query(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return if (on) gpu.abi.error_not_ready else 0;
        }
        fn take(p: *?*anyopaque, n: usize) callconv(.c) gpu.abi.Result {
            buffers += 1;
            return Rig.malloc(p, n);
        }
    };
    for ([_]bool{ false, true }) |stuck| {
        var x: Chat = undefined;
        try x.init();
        defer x.deinit();
        try x.save(130, 128);
        if (!stuck) Rig.wire.items.len = 1; // rank 1 gets the Move and no more
        Stuck.on = stuck;
        Stuck.buffers = 0;
        x.r[1].f.driver.api.hipStreamQuery = Stuck.query;
        x.r[1].f.driver.api.hipMalloc = Stuck.take;
        try t.expect(!x.r[1].m.contextFailed());
        try t.expectError(error.CollectiveFailed, x.follow());
        try t.expect(Stuck.buffers == 0 and x.r[1].j.side.mem.failed());
        for (Log.got[0..Log.n]) |e| try t.expect(e != .kept);
        try t.expectEqual(stuck, x.r[1].m.contextFailed()); // (lanes_main then leaves without Model.close)
    }
}

test "rank 1: a state's own copy that fails after the move ends the pair: rank 0 may have kept it" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var x: Chat = undefined;
    try x.init();
    defer x.deinit();
    try x.save(130, 128);
    x.r[1].f.driver.api.hipMemcpyDtoDAsync = struct {
        fn no(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return gpu.abi.error_not_ready;
        }
    }.no;
    try t.expectError(error.CollectiveFailed, x.follow());
}

test "land's limit: Engram reads that do not come end the round at the slab's limit" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(1);
    defer r.deinit();
    // a batch that waits for one read more than were sent: as a drive that never answers
    const Stuck = struct {
        fn launch(f: gpu.Function, c: gpu.Config, a: *const gpu.Args) gpu.Error!void {
            if (Log.launches == 0) {
                var it = Rig.now.j.aio.?.batches.valueIterator();
                while (it.next()) |b| b.left += 1;
            }
            return Rig.before(f, c, a);
        }
    };
    gpu.launch.before = Stuck.launch;
    const t0 = std.Io.Timestamp.now(t.io, .awake);
    try t.expectError(error.CollectiveFailed, r.verify(Two.rows(), .argmax));
    const ms = @divTrunc(t0.durationTo(std.Io.Timestamp.now(t.io, .awake)).nanoseconds, std.time.ns_per_ms);
    try t.expect(ms >= 500 and ms < 10_000);
    const f = r.j.side.mem.fault(.host).?;
    try t.expect(f.why == .timeout and f.at == .engram and f.layer == r.c.engram_layers.slice()[0]);
    var it = r.j.aio.?.batches.valueIterator();
    while (it.next()) |b| b.left -= 1; // (deinit waits for the rest)
}

test "while the ranks open, a rank whose peer ends hears it at once; a frame of another length is refused" {
    var sv: [2]std.c.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &sv));
    const a: link.Link = .{ .fd = sv[0] };
    const b: link.Link = .{ .fd = sv[1] };
    var out: [9]u8 = undefined;
    try a.send("card open");
    try forward.peerFrame(b, &out, "a test", 1);
    try t.expectEqualStrings("card open", &out);
    try a.send("card");
    try t.expectError(error.Mismatch, forward.peerFrame(b, &out, "a test", 1));
    try t.expectEqual(4, std.c.recv(b.fd, &out, out.len, 0)); // (its bytes)
    // a length, or a length and some bytes, and then nothing
    for ([_][]const u8{ &.{ 9, 0 }, &.{ 9, 0, 0, 0, 'c', 'a' } }) |part| {
        try t.expectEqual(@as(isize, @intCast(part.len)), std.c.send(a.fd, part.ptr, part.len, 0));
        const t0 = std.Io.Timestamp.now(t.io, .awake);
        try t.expectError(error.Timeout, forward.peerFrame(b, &out, "a test", 1));
        try t.expect(@divTrunc(t0.durationTo(std.Io.Timestamp.now(t.io, .awake)).nanoseconds, std.time.ns_per_ms) < 5000);
    }
    _ = std.c.close(sv[0]);
    try t.expectError(error.PeerDown, forward.peerFrame(b, &out, "a test", 1));
    _ = std.c.close(sv[1]);
}

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

test "TF_DS_CARD: off reads nothing else and says nothing in the plan; on takes the start scripts' names" {
    const names = [_][*:0]const u8{ "TF_DS_CARD", "TF_DS_CARD_PORT", "TF_DS_CARD_SEND_CPU", "TF_DS_CARD_RECV_CPU", "TF_DS_CARD_SEND_CPU2", "TF_DS_CARD_RECV_CPU2", "TF_DS_CARD_LIB", "TF_DS_CARD_WEIGHTS", "TF_DS_CARD_CHECK" };
    defer _ = c_env.unsetenv("TF_DS_CARD_PREFILL");
    defer for (names) |n| {
        _ = c_env.unsetenv(n);
    };
    _ = c_env.setenv("TF_DS_CARD_PORT", "nonsense", 1);
    for ([_]?[*:0]const u8{ null, "", "0" }) |v| {
        if (v) |x| _ = c_env.setenv("TF_DS_CARD", x, 1);
        try t.expectEqual(null, try forward.settings(29620));
    }
    try t.expectEqualStrings("", forward.Settings.plan(null));
    _ = c_env.unsetenv("TF_DS_CARD_PORT");
    _ = c_env.setenv("TF_DS_CARD", "1", 1);
    const plain = (try forward.settings(29620)).?;
    try t.expect(plain.port == 29652 and plain.send_cpu == 2 and plain.recv_cpu == 3 and plain.send_cpu2 == 4 and plain.recv_cpu2 == 5 and plain.lib == null and !plain.check);
    try t.expectEqualStrings(" card=1", forward.Settings.plan(plain));
    for (names[1..], [_][*:0]const u8{ "30000", "22", "23", "20", "21", "/x/libcuda.so.1", "/x/card.bin", "1" }) |n, v| _ = c_env.setenv(n, v, 1);
    const all = (try forward.settings(29620)).?;
    try t.expect(all.port == 30000 and all.send_cpu == 22 and all.recv_cpu == 23 and all.send_cpu2 == 20 and all.recv_cpu2 == 21 and all.check);
    try t.expect(std.mem.eql(u8, all.lib.?, "/x/libcuda.so.1") and std.mem.eql(u8, all.weights.?, "/x/card.bin"));
    try t.expectEqualStrings(" card=check", forward.Settings.plan(all));
    // prompt chunks on the card: off in every way it can be off, a token of its own after card=1, never without the card
    try t.expect(!plain.prefill and !all.prefill);
    _ = c_env.unsetenv("TF_DS_CARD_CHECK");
    for ([_][*:0]const u8{ "", "0" }) |v| {
        _ = c_env.setenv("TF_DS_CARD_PREFILL", v, 1);
        try t.expectEqualStrings(" card=1", forward.Settings.plan(try forward.settings(29620)));
    }
    _ = c_env.setenv("TF_DS_CARD_PREFILL", "1", 1);
    try t.expectEqualStrings(" card=1 card_prefill=1", forward.Settings.plan(try forward.settings(29620)));
    _ = c_env.setenv("TF_DS_CARD", "0", 1);
    try t.expectError(error.BadSetting, forward.settings(29620));
    _ = c_env.setenv("TF_DS_CARD_PREFILL", "0", 1);
    try t.expectEqual(null, try forward.settings(29620));
    _ = c_env.setenv("TF_DS_CARD_PREFILL", "yes", 1);
    try t.expectError(error.BadSetting, forward.settings(29620));
}

fn noCard(_: std.mem.Allocator, _: std.Io, _: api.Slab, _: *const api.CardOptions) anyerror!api.Card {
    return error.NoCard;
}
fn noFillCard(_: std.mem.Allocator, _: std.Io, _: api.Card, _: fill_api.Fill) anyerror!fill_api.Card {
    return error.Refused;
}
fn noFillLink(_: api.Link, _: fill_api.Fill) anyerror!fill_api.Link {
    return error.Refused;
}
fn noLink(_: std.mem.Allocator, _: std.Io, _: api.Slab, _: *const api.LinkOptions) anyerror!api.Link {
    return error.NoCard;
}

test "a start with the card on is refused beside whatever needs the iGPUs' own rounds, and nothing is with it off" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const floor = prompt.replay_floor;
    defer prompt.replay_floor = floor;
    prompt.replay_floor = true;
    var m: Model = undefined;
    m.head_argmax = .on;
    inline for (.{ "tile_select", "round_index", "split_keys", "round_engram", "dense_fuse" }) |n| @field(m, n) = .off;
    m.window_dir = null;
    m.index_rows = .off;
    m.prefill_chunk = model.chunk_rows;
    m.card_set = .{ .port = 1, .send_cpu = 2, .recv_cpu = 3, .send_cpu2 = 4, .recv_cpu2 = 5, .lib = "/l", .weights = "/w", .check = false };
    const good: model.Options = .{ .model_dir = "", .cache_dir = "", .kit_dir = "", .rank = 0, .world = 2, .master = @splat(0), .port = 1, .engram_dir = "/e", .round_rows = 16, .streams = 16, .open_card = noCard, .open_link = noLink, .open_fill_card = noFillCard, .open_fill_link = noFillLink };
    try forward.conflicts(&m, &good);
    const Bad = struct {
        fn is(x: *const Model, o: model.Options) !void {
            try t.expectError(error.BadSetting, forward.conflicts(x, &o));
        }
    };
    inline for (.{ .{ "world", 4 }, .{ "round_rows", 17 }, .{ "streams", 17 }, .{ "open_card", null }, .{ "open_link", null }, .{ "engram_dir", null }, .{ "phase_timer", true } }) |x| {
        var o = good;
        @field(o, x[0]) = x[1];
        try Bad.is(&m, o);
    }
    var second = good; // rank 1 has no card and needs none of its files
    second.rank = 1;
    second.open_card = null;
    second.engram_dir = null;
    try forward.conflicts(&m, &second);
    inline for (.{ "head_argmax", "tile_select", "round_index", "split_keys", "round_engram", "dense_fuse" }) |n| {
        const was = @field(m, n);
        @field(m, n) = .check;
        try Bad.is(&m, good);
        @field(m, n) = was;
    }
    m.window_dir = "/w";
    try Bad.is(&m, good);
    m.window_dir = null;
    _ = c_env.setenv("TF_DS_EDIT", "/edit", 1);
    try Bad.is(&m, good);
    _ = c_env.unsetenv("TF_DS_EDIT");
    // what only prompt chunks on the card mind: nothing while they are off
    const alone = [_]struct { index_rows: @TypeOf(m.index_rows), chunk: usize, check: bool }{
        .{ .index_rows = .check, .chunk = 2048, .check = false },
        .{ .index_rows = .split, .chunk = 4096, .check = false },
        .{ .index_rows = .split, .chunk = 2048, .check = true },
    };
    for (alone) |x| {
        m.index_rows = x.index_rows;
        m.prefill_chunk = x.chunk;
        m.card_set.?.check = x.check;
        m.card_set.?.prefill = false;
        try forward.conflicts(&m, &good);
        m.card_set.?.prefill = true;
        try Bad.is(&m, good);
    }
    m.index_rows = .split;
    m.prefill_chunk = model.chunk_rows;
    m.card_set.?.check = false;
    if (fill_api.built) try forward.conflicts(&m, &good) else try Bad.is(&m, good); // ("not built yet")
    // a build without the prompt's kernels on the card, or without their link; rank 1 needs the link alone
    inline for (.{ "open_fill_card", "open_fill_link" }) |n| {
        var o = good;
        @field(o, n) = null;
        try Bad.is(&m, o);
        m.card_set.?.prefill = false;
        try forward.conflicts(&m, &o);
        m.card_set.?.prefill = true;
        o.rank = 1;
        if (fill_api.built and comptime std.mem.eql(u8, n, "open_fill_card")) try forward.conflicts(&m, &o) else try Bad.is(&m, o);
    }
    m.card_set.?.prefill = false;
    try forward.conflicts(&m, &good);
    prompt.replay_floor = false;
    try Bad.is(&m, good);
    m.card_set = null; // off: the same settings are nobody's business
    try forward.conflicts(&m, &good);
}
