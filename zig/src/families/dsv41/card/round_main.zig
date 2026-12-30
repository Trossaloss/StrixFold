//! tf-dsv41-card-round MODE --weights FILE --tables DIR --cubins DIR [..]: the card of card.zig with no pair: a host thread
//! plays the iGPU (it answers each layer's published x with the case's routed sum, and raises the Engram rows' flags).
//!   check   --case DIR --rounds rounds.so --chain DIR   whole rounds through sched.zig and through rounds.cpp from one state,
//!           bit for bit: 1 to 16 rows, split and not, with Engram and without; then the three heads, 1 to 4 streams at
//!           their own slots and extents against each alone, the state's copies there and back
//!   replay  --case DIR     a captured round (tools/dsv41-cuda/chain/round_case.py); its results to DIR/*.out
//!   time    --case DIR     the host's time to queue a round, the round's own time
//!   memory                 opens with the start's checks, prints the card memory in use, closes
//!   weights N              reads the weights and tables back from the card N times, against their files
//!   kit     --case SYNTH --replays DIR,DIR.. --expect FILE   for a machine without rounds.cpp, in one process: check, the captured
//!           rounds, every result against the hashes in FILE (--record FILE writes them), the memory in use, then the times with the
//!           card's launch thread free and on core --cpu
//!   fault   KIND --case DIR   timeout, peer, gpu, refused, round, index, nan, inf, engram0, engram1: each must end in check()'s error, then close()
//! Options: --arch 86|89, --streams N, --pool N, --context N, --wait-ms N, --lib libcuda, --key K, --print HEX, --print1 HEX (default: the file's own).
//! --cache0 FILE: rank 0's own cache, its fingerprint made as the engine makes it. No --rounds: check compares no round with rounds.cpp.
//! No --cubins: the kernels built into the program (step tf-dsv41-card-kit), through the engine's own open.
//! The cubins: DIR/<mix|dense|attn|index|route|link>.<arch>.cubin.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const api = dsv41.card;
const cache = dsv41.card_cache;
const slab = api.slab;
const cardz = dsv41.card_cuda;
const glue = cardz.glue;
const sched = cardz.sched;
const Io = std.Io;

const D = slab.hidden;
const most = slab.max_rows;
const piece = slab.piece_positions;
const engram_len = slab.engram_layers * most * slab.engram_k;

pub const Opts = struct {
    mode: []const u8 = "",
    kind: []const u8 = "",
    weights: []const u8 = "",
    tables: []const u8 = "",
    cubins: []const u8 = "",
    case: []const u8 = "",
    rounds: [:0]const u8 = "",
    chain: [:0]const u8 = "",
    print: []const u8 = "",
    print1: []const u8 = "",
    key: []const u8 = "",
    cache0: []const u8 = "",
    replays: []const u8 = "",
    expect: []const u8 = "",
    record: []const u8 = "",
    cpu: []const u8 = "18",
    lib: [:0]const u8 = "libcuda.so.1",
    arch: []const u8 = "89",
    streams: []const u8 = "4",
    pool: []const u8 = "1048576",
    context: []const u8 = "262144",
    @"wait-ms": []const u8 = "5000",
};

/// A case's files, whole.
pub const Case = struct {
    rows: usize,
    pos0: usize,
    state: usize,
    layers: usize,
    emb: []const u8,
    eg: []const u8,
    sum: []const u8,
    image: []const u8,
    pool: []const u8,

    pub fn load(a: std.mem.Allocator, io: Io, dir: []const u8) !Case {
        const J = struct { rows: usize, pos0: usize, state: usize, layers: usize };
        const j = try std.json.parseFromSliceLeaky(J, a, try file(a, io, dir, "case.json"), .{});
        const c: Case = .{ .rows = j.rows, .pos0 = j.pos0, .state = j.state, .layers = j.layers, .emb = try file(a, io, dir, "emb.bin"), .eg = try file(a, io, dir, "eg.bin"), .sum = try file(a, io, dir, "sum.bin"), .image = try file(a, io, dir, "image.bin"), .pool = try file(a, io, dir, "pool.bin") };
        if (c.emb.len != c.rows * slab.x_row or c.eg.len != 2 * c.rows * slab.engram_row or c.sum.len != c.layers * c.rows * slab.part_row or c.image.len != slab.image_bytes) return error.BadCase;
        return c;
    }

    fn sumRow(c: *const Case, l: usize, row: usize) []const u8 {
        return c.sum[((if (c.layers == 1) 0 else l) * c.rows + row) * slab.part_row ..][0..slab.part_row];
    }

    /// The pool file's place of piece k, and its length.
    fn pieceAt(c: *const Case, k: usize) struct { off: usize, from: usize, to: usize, len: usize } {
        var list: [slab.pool_spans]slab.PoolSpan = undefined;
        const full = slab.poolSpans(0, 0, piece, &list) catch unreachable;
        const from = k * piece;
        const to = @min(from + piece, c.state);
        return .{ .off = k * full, .from = from, .to = to, .len = slab.poolSpans(0, from, to, &list) catch unreachable };
    }
};

pub fn file(a: std.mem.Allocator, io: Io, dir: []const u8, name: []const u8) ![]align(8) u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    errdefer std.log.err("{s}", .{path});
    const f = try Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const out = try a.alignedAlloc(u8, .@"8", @intCast(try f.length(io)));
    if (try f.readPositionalAll(io, out, 0) != out.len) return error.ShortRead;
    return out;
}

/// Rows of one stream in a round: `n` of the case's rows from its first, at positions shifted down by `shift`.
pub const Part = struct { shift: usize = 0, first: usize = 0, n: usize, slot: usize = 0, base: usize = 0 };

pub const Round = struct {
    parts: []const Part,
    /// Rows of the first group; null: slab.split's. All of them: one group.
    a: ?usize = null,
    head: slab.HeadOut = .argmax,
    engram: bool = true,
    bucket: ?usize = null,
    /// The host thread's longest random delay before an answer, us.
    jitter: u32 = 0,
    /// Every answer to group A this much later, us: B's launches of a layer are ready before A's.
    hold_a: u32 = 0,
    /// The iGPU's work for an answer, us, one after the other as on its one stream.
    work: u32 = 0,
    /// When the iGPU's side begins, and with it the Engram rows: at once; `igpu_queue` us after the round's start; as long after
    /// queueRound's return (rounds.forward's order).
    begin: enum { at_once, beside, after } = .at_once,
    /// The card held until everything is queued, the time taken from its release: a round that loses nothing to queueing.
    held: bool = false,
};
/// igpu.queue's 322 launches on superai, us.
const igpu_queue = 250;

/// What a round leaves for the host, a row after the other.
pub const Result = struct {
    rows: usize = 0,
    logits: []f32,
    x: []u8, // [layers][rows] x, pick, wts as published
    taps: []u8,
    tok: [most]u32 = undefined,
    cand: [most * slab.cand_stride]u8 = undefined,

    const row_len = slab.x_row + 2 * slab.pick_row;

    pub fn init(a: std.mem.Allocator) !Result {
        return .{ .logits = try a.alloc(f32, most * slab.vocab), .x = try a.alloc(u8, slab.layers * most * row_len), .taps = try a.alloc(u8, most * slab.taps_row) };
    }
    fn xRow(r: *const Result, l: usize, row: usize) []u8 {
        return r.x[(l * most + row) * row_len ..][0..row_len];
    }
    fn logitRow(r: *const Result, row: usize) []f32 {
        return r.logits[row * slab.vocab ..][0..slab.vocab];
    }
    fn tapRow(r: *const Result, row: usize) []u8 {
        return r.taps[row * slab.taps_row ..][0..slab.taps_row];
    }
    /// The first thing in which row i of r is not row j of o.
    pub fn differs(r: *const Result, i: usize, o: *const Result, j: usize) ?[]const u8 {
        for (0..slab.layers) |l| if (!cardz.same(r.xRow(l, i), o.xRow(l, j))) return "a published x or choice";
        if (!cardz.same(r.tapRow(i), o.tapRow(j))) return "the taps";
        if (!cardz.same(std.mem.sliceAsBytes(r.logitRow(i)), std.mem.sliceAsBytes(o.logitRow(j)))) return "the logits";
        return null;
    }
};

/// Hashes of results by name, one a line: compared with a file's, or written to one.
const Marks = struct {
    a: std.mem.Allocator,
    want: std.StringArrayHashMapUnmanaged([]const u8) = .empty,
    out: std.ArrayList(u8) = .empty,
    comparing: bool = false,
    seen: usize = 0,
    bad: usize = 0,

    fn read(m: *Marks, text: []const u8) !void {
        m.comparing = true;
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line| {
            if (line.len < 34 or line[32] != ' ') return error.BadExpectFile;
            try m.want.put(m.a, line[33..], line[0..32]);
        }
    }

    fn put(m: *Marks, comptime fmt: []const u8, args: anytype, parts: []const []const u8) !void {
        const name = try std.fmt.allocPrint(m.a, fmt, args);
        var s: std.crypto.hash.sha2.Sha256 = .init(.{});
        for (parts) |x| s.update(x);
        var d: [32]u8 = undefined;
        s.final(&d);
        const hex = std.fmt.bytesToHex(d[0..16].*, .lower);
        try m.out.print(m.a, "{s} {s}\n", .{ &hex, name });
        m.seen += 1;
        if (!m.comparing) return;
        const want = m.want.get(name) orelse "nothing";
        if (std.mem.eql(u8, want, &hex)) return;
        m.bad += 1;
        std.debug.print("{s}: {s}, recorded {s}\n", .{ name, &hex, want });
    }

    /// The published x and choices, the taps and the logits of the first rows.
    fn result(m: *Marks, comptime fmt: []const u8, args: anytype, r: *const Result, rows: usize) !void {
        var parts: std.ArrayList([]const u8) = .empty;
        for (0..rows) |i| {
            for (0..slab.layers) |l| try parts.append(m.a, r.xRow(l, i));
            try parts.append(m.a, r.tapRow(i));
            try parts.append(m.a, std.mem.sliceAsBytes(r.logitRow(i)));
        }
        try m.put(fmt, args, parts.items);
    }
};

pub const Host = struct {
    a: std.mem.Allocator,
    io: Io,
    mem: api.Slab,
    c: *cardz.Impl,
    card: api.Card,
    case: *const Case,
    epoch: u32 = 0,
    seed: u64 = 1,
    /// Positions a stream's extent was written at since its pools were loaded: [slot] -> (base, position).
    dirty: [api.max_streams]?struct { base: usize, pos: usize } = @splat(null),
    queue_us: f64 = 0,
    round_us: f64 = 0,
    /// From queueRound's call until the card's thread has queued the round, us (`watch`: only then is it waited for).
    launch_us: f64 = 0,
    watch: bool = false,
    marks: Marks,
    /// false: the thread gives no answer (the fault tests).
    answer: bool = true,
    /// The Engram layer (0, 1) whose rows never come (a fault test).
    withheld: ?usize = null,
    returned: std.atomic.Value(bool) = .init(false),

    pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: Io, o: *const Opts, case: *const Case, selftest: bool) !Host {
        var images: cardz.Images = undefined;
        if (o.cubins.len > 0) for (std.enums.values(sched.Kernel.Mod)) |m| images.set(m, try file(a, io, o.cubins, try std.fmt.allocPrint(a, "{t}.{s}.cubin", .{ m, o.arch })));
        var mem = try api.Slab.map();
        errdefer mem.unmap();
        mem.init(0, try std.fmt.parseInt(u64, o.@"wait-ms", 10) * 1_000_000);
        var why: cache.Why = .{};
        var f = try cache.File.open(gpa, io, o.weights, .{}, &why);
        const own = try std.mem.concat(a, u8, &.{ &f.header.keys[0], &f.header.keys[1] });
        const print = if (o.print.len > 0) try std.fmt.parseInt(u64, o.print, 16) else if (o.cache0.len > 0) try printOf(gpa, io, o.cache0) else f.header.prints[0];
        const print1 = if (o.print1.len > 0) try std.fmt.parseInt(u64, o.print1, 16) else f.header.prints[1];
        f.close(io);
        const opts: api.CardOptions = .{ .lib = o.lib, .weights = o.weights, .key = if (o.key.len > 0) o.key else own, .streams = try std.fmt.parseInt(usize, o.streams, 10), .pool = try std.fmt.parseInt(usize, o.pool, 10), .context = try std.fmt.parseInt(usize, o.context, 10), .tables = o.tables, .print = print, .print1 = print1 };
        const c: *cardz.Impl = if (o.cubins.len > 0) try cardz.openImpl(gpa, io, mem, &opts, &.{ .images = &images, .selftest = selftest }) else @ptrCast(@alignCast((try cardz.open(gpa, io, mem, &opts)).ptr));
        if (c.s.broken != .no) return error.SchedulerNotWhole;
        return .{ .a = a, .io = io, .mem = mem, .c = c, .card = c.card(), .case = case, .marks = .{ .a = a } };
    }

    fn printOf(gpa: std.mem.Allocator, io: Io, path: []const u8) !u64 {
        const t = Io.Timestamp.now(io, .awake);
        var ix = try dsv41.rank_cache.open(gpa, io, .cwd(), path);
        defer ix.deinit();
        const f = try Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        var why: cache.Why = .{};
        const p = cache.fingerprint(gpa, io, f, &ix, 0, .flash, &why) catch |err| {
            std.debug.print("{s}: {s}\n", .{ path, why.text() });
            return err;
        };
        std.debug.print("rank 0's cache: fingerprint {x:0>16}, {d} ms\n", .{ p, @divTrunc(t.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds, 1_000_000) });
        return p;
    }

    pub fn close(h: *Host) void {
        h.card.close();
        h.mem.unmap();
    }

    pub fn now(h: *Host) Io.Timestamp {
        return Io.Timestamp.now(h.io, .awake);
    }
    pub fn since(h: *Host, t: Io.Timestamp) f64 {
        return @as(f64, @floatFromInt(t.durationTo(h.now()).nanoseconds)) / 1e3;
    }

    /// A stream's image and pool rows, whole (all of them the first time), the rows from its first position on spoilt:
    /// what the round must write itself.
    fn place(h: *Host, p: Part) !void {
        const c = h.case;
        const pos = c.pos0 - p.shift;
        const img = h.mem.span(.{ .off = slab.state_off, .len = slab.image_bytes });
        @memcpy(img, c.image);
        spoilImage(img, pos);
        try h.card.image(.to_card, p.slot, 0);
        const was = h.dirty[p.slot];
        const all = was == null or was.?.base != p.base;
        const n = (c.state + piece - 1) / piece;
        for (0..n) |k| {
            const at = c.pieceAt(k);
            const touched = (all or near(at.from, at.to, was.?.pos) or near(at.from, at.to, pos));
            if (!touched) continue;
            const to = h.mem.span(.{ .off = slab.state_off + slab.state_step, .len = at.len });
            @memcpy(to, c.pool[at.off..][0..at.len]);
            var list: [slab.pool_spans]slab.PoolSpan = undefined;
            _ = try slab.poolSpans(0, at.from, at.to, &list);
            for (list) |s| for (pos..pos + most) |q| {
                const row = q / slab.pool_ratio[s.pool];
                if (row >= s.first and row < s.first + s.n) @memset(to[s.off + (row - s.first) * slab.plane_row[s.plane] ..][0..slab.plane_row[s.plane]], 0x3c);
            };
            try h.card.pool(.to_card, p.base, at.from, at.to, 1);
        }
        h.dirty[p.slot] = .{ .base = p.base, .pos = pos };
    }

    fn near(from: usize, to: usize, pos: usize) bool {
        return pos < to and pos + most > from;
    }

    fn spoilImage(img: []u8, pos: usize) void {
        for (pos..pos + most) |q| {
            for (0..slab.layers) |l| @memset(img[l * slab.ring_bytes + q % slab.ring_rows * 1024 ..][0..1024], 0x3c);
            for (0..6) |k| @memset(img[slab.layers * slab.ring_bytes + k * slab.raw_bytes + q % slab.raw_rows * 2048 ..][0..2048], 0x3c);
        }
    }

    fn desc(h: *Host, r: *const Round) !api.Desc {
        var n: usize = 0;
        for (r.parts) |p| n += p.n;
        const s = slab.split(n);
        const a = r.a orelse s.count[0];
        h.epoch += 1;
        var d: api.Desc = .{ .epoch = h.epoch, .rows = @intCast(n), .groups = if (a == n) 1 else 2, .start = .{ 0, @intCast(if (a == n) 0 else a) }, .count = .{ @intCast(a), @intCast(n - a) }, .head = @backingInt(r.head), .want = if (r.head == .candidates) 24 else 0, .taps = 1, .engram = if (r.engram) slab.engram_layers else 0, .streams = @intCast(r.parts.len), .bucket = 0 };
        var i: usize = 0;
        var deepest: usize = 0;
        for (r.parts) |p| for (0..p.n) |j| {
            const pos = h.case.pos0 - p.shift + p.first + j;
            d.pos[i] = @intCast(pos);
            d.slot[i] = @intCast(p.slot);
            d.base[i] = @intCast(p.base);
            d.end[i] = @intCast(@min(p.base + 262144, h.c.pool));
            deepest = @max(deepest, pos + 1);
            i += 1;
        };
        d.bucket = @intCast(r.bucket orelse dsv41.round.bucketFor(deepest, h.c.context));
        return d;
    }

    /// Case row of the round's row i.
    fn caseRow(r: *const Round, i: usize) usize {
        var k = i;
        for (r.parts) |p| {
            if (k < p.n) return p.first + k;
            k -= p.n;
        }
        unreachable;
    }

    pub fn run(h: *Host, r: *const Round, out: ?*Result) !void {
        for (r.parts) |p| if (p.first == 0) try h.place(p);
        try h.runOnly(r, out);
    }

    /// The round alone, on the state as it is.
    fn runOnly(h: *Host, r: *const Round, out: ?*Result) !void {
        const d = try h.desc(r);
        const m = h.mem;
        for (0..d.rows) |i| @memcpy(m.span(.{ .off = slab.emb_off + i * slab.x_row, .len = slab.x_row }), h.case.emb[caseRow(r, i) * slab.x_row ..][0..slab.x_row]);
        m.publish(d);
        h.returned.store(false, .release);
        if (r.held) for (0..d.groups) |g| { // (R1's flag of layer 39: unused on the card)
            var gate = glue.pollSum(.{ .slab = h.c.s.slab_at, .state = h.c.s.status, .wait_ns = h.c.s.wait_ns, .epoch = d.epoch, .group = @intCast(g), .start = d.start[g], .rows = d.count[g] }, slab.layers - 1, h.c.s.grp[g].xd);
            gate.flag = @intCast(slab.flagAt(.r1, g, slab.layers - 1));
            gate.bytes = 16;
            try h.c.ctx.makeCurrent();
            try h.c.s.poll(g, gate);
        };
        const t = try std.Thread.spawn(.{}, igpu, .{ h, r, &d, out });
        var t0 = h.now();
        const queued = h.card.queueRound(&d);
        h.queue_us = h.since(t0);
        h.returned.store(true, .release);
        if (h.watch) {
            while (h.c.busy.load(.acquire) != 0) std.atomic.spinLoopHint();
            h.launch_us = h.since(t0);
        }
        if (r.held) {
            h.pause(5000);
            t0 = h.now();
            for (0..d.groups) |g| m.raise(slab.flagAt(.r1, g, slab.layers - 1), d.epoch);
        }
        queued catch |err| {
            t.join();
            h.card.finish() catch {};
            h.card.check() catch {};
            return err;
        };
        try h.card.finish();
        h.round_us = h.since(t0);
        t.join();
        try h.card.check();
        const o = out orelse return;
        o.rows = d.rows;
        for (0..d.rows) |i| @memcpy(o.tapRow(i), m.span(.{ .off = slab.taps_off + i * slab.taps_row, .len = slab.taps_row }));
        @memcpy(o.tok[0..d.rows], m.at([most]u32, slab.tok_off)[0..d.rows]);
        @memcpy(o.cand[0 .. d.rows * slab.cand_stride], m.span(.{ .off = slab.cand_off, .len = d.rows * slab.cand_stride }));
        const logits = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(m.span(.{ .off = slab.logits_off, .len = d.rows * slab.logits_row }))));
        if (r.head == .full) @memcpy(o.logits[0..logits.len], logits);
        @memset(logits, -1);
        try h.card.logits(d.rows);
        if (r.head == .full and !cardz.same(std.mem.sliceAsBytes(o.logits[0..logits.len]), std.mem.sliceAsBytes(logits))) return error.LogitsDiffer;
        @memcpy(o.logits[0..logits.len], logits);
    }

    /// The iGPU, the link and rank 1 in one: takes a layer's x, answers with the routed sum.
    fn igpu(h: *Host, r: *const Round, d: *const api.Desc, out: ?*Result) void {
        const m = h.mem;
        if (!h.answer) return;
        h.seed += 1;
        var rng: std.Random.DefaultPrng = .init(h.seed);
        switch (r.begin) {
            .at_once => {},
            .beside => h.pause(igpu_queue),
            .after => {
                while (!h.returned.load(.acquire)) std.atomic.spinLoopHint();
                h.pause(igpu_queue);
            },
        }
        var next: [slab.max_groups]usize = @splat(0);
        var due: ?Io.Timestamp = null;
        var engram: usize = if (d.engram != 0) 0 else slab.engram_layers;
        while (next[0] < slab.layers or (d.groups > 1 and next[1] < slab.layers)) {
            if (m.failed()) return;
            if (engram < slab.engram_layers and h.withheld != engram) {
                if (r.jitter > 0) h.pause(rng.random().uintLessThan(u32, r.jitter));
                for (0..d.rows) |i| @memcpy(m.span(.{ .off = slab.engram_off + engram * slab.engram_step + i * slab.engram_row, .len = slab.engram_row }), h.case.eg[(engram * h.case.rows + caseRow(r, i)) * slab.engram_row ..][0..slab.engram_row]);
                m.raise(slab.flagAt(.engram, 0, engram), d.epoch);
                engram += 1;
            }
            // (sched's broken order: A's stores wait until B is through the layer)
            if (h.c.s.broken == .early) for (slab.pool_layers) |l| if (m.isUp(slab.flagAt(.pub_x, 1, l), d.epoch)) m.raise(slab.flagAt(.r1, 0, l), d.epoch);
            for (0..d.groups) |g| {
                const l = next[g];
                if (l == slab.layers or !m.isUp(slab.flagAt(.pub_x, g, l), d.epoch)) continue;
                const at = d.group(g);
                for (0..at.n) |i| {
                    const row = at.start + i;
                    if (out) |o| {
                        const to = o.xRow(l, row);
                        @memcpy(to[0..slab.x_row], m.span(.{ .off = slab.x_off + g * slab.x_step + i * slab.x_row, .len = slab.x_row }));
                        @memcpy(to[slab.x_row..][0..slab.pick_row], m.span(.{ .off = slab.pick_off + g * slab.x_step + i * slab.pick_row, .len = slab.pick_row }));
                        @memcpy(to[slab.x_row + slab.pick_row ..][0..slab.pick_row], m.span(.{ .off = slab.wts_off + g * slab.x_step + i * slab.pick_row, .len = slab.pick_row }));
                    }
                    @memcpy(m.span(.{ .off = slab.sum_off + g * slab.part_step + i * slab.part_row, .len = slab.part_row }), h.case.sumRow(l, caseRow(r, row)));
                }
                if (r.jitter > 0) h.pause(rng.random().uintLessThan(u32, r.jitter));
                if (g == 0 and r.hold_a > 0 and next[1] < slab.layers) {
                    // B's answer first when it is due
                    if (due == null) due = h.now();
                    if (h.since(due.?) < @as(f64, @floatFromInt(r.hold_a))) continue;
                    due = null;
                }
                if (r.work > 0) h.pause(r.work);
                m.raise(slab.flagAt(.ret, g, l), d.epoch);
                next[g] += 1;
            }
            std.atomic.spinLoopHint();
        }
    }

    fn pause(h: *Host, us: u32) void {
        const t = h.now();
        while (h.since(t) < @as(f64, @floatFromInt(us))) std.atomic.spinLoopHint();
    }
};

// ---- rounds.cpp ----

const RlLin = extern struct { T: u64 = 0, suh: u64 = 0, svh: u64 = 0, K: i32 = 0, N: i32 = 0, K2: i32 = 0, pad0: i32 = 0 };
const RlLayer = extern struct {
    wqa: RlLin,
    wkv: RlLin,
    cwkv: RlLin,
    cgate: RlLin,
    wqb: RlLin,
    iwqb: RlLin,
    iwk: RlLin,
    woa: [8]RlLin,
    wob: RlLin,
    w1: RlLin,
    w3: RlLin,
    w2: RlLin,
    eng: RlLin,
    an: u64,
    fn_a: u64,
    sc_a: u64,
    ba_a: u64,
    fnw: u64,
    fn_f: u64,
    sc_f: u64,
    ba_f: u64,
    qn: u64,
    kvn: u64,
    cn: u64,
    ikn: u64,
    sink: u64,
    woa_suh: u64,
    gate: u64,
    bias: u64,
    wproj: u64,
    qk: u64,
    ring: u64,
    codes: u64,
    scales: u64,
    ikeys: u64,
    iscales: u64,
    raw_kv: u64,
    raw_sc: u64,
    l: i32,
    ratio: i32,
    src: i32,
    index: i32,
};
const RlGlob = extern struct { head: RlLin, head_nw: u64, cosp: u64, sinp: u64, cosc: u64, sinc: u64, ctx: i32, p0: i32 };

/// rounds.cpp on the card's weights and tables, with rings and pools of its own.
const Reference = struct {
    h: *Host,
    lib: std.DynLib,
    check: *const fn (c_int, c_int, c_int, c_int) callconv(.c) void,
    opt: *const fn (c_int, c_int, c_int, c_int) callconv(.c) void,
    ptr: *const fn (c_int, [*:0]const u8) callconv(.c) u64,
    ring: cuda.DeviceBuffer,
    raws: cuda.DeviceBuffer,
    planes: [4][4]cuda.DeviceBuffer,
    h0: []u16,

    fn init(h: *Host, o: *const Opts) !Reference {
        const c = h.c;
        try c.ctx.makeCurrent();
        var r: Reference = undefined;
        r.h = h;
        r.lib = try std.DynLib.open(o.rounds);
        r.check = r.lib.lookup(@TypeOf(r.check), "rl_check") orelse return error.MissingSymbol;
        r.opt = r.lib.lookup(@TypeOf(r.opt), "rl_opt") orelse return error.MissingSymbol;
        r.ptr = r.lib.lookup(@TypeOf(r.ptr), "rl_ptr") orelse return error.MissingSymbol;
        const start = r.lib.lookup(*const fn ([*:0]const u8, c_int, [*]const RlLayer, *const RlGlob, [*]const u16, [*]const u8, [*]const u8) callconv(.c) void, "rl_init") orelse return error.MissingSymbol;
        const cs = h.case;
        const d = &c.d;
        r.ring = try .fromHost(d, cs.image[0 .. slab.layers * slab.ring_bytes]);
        r.raws = try .fromHost(d, cs.image[slab.layers * slab.ring_bytes ..]);
        for (&r.planes, slab.pool_ratio) |*p, ratio| for (p, slab.plane_row) |*b, row| {
            b.* = try .alloc(d, cs.state / ratio * row);
        };
        for (0..(cs.state + piece - 1) / piece) |k| {
            const at = cs.pieceAt(k);
            var list: [slab.pool_spans]slab.PoolSpan = undefined;
            _ = try slab.poolSpans(0, at.from, at.to, &list);
            for (list) |s| try r.planes[s.pool][s.plane].upload(s.first * slab.plane_row[s.plane], cs.pool[at.off + s.off ..][0..s.len]);
        }
        const table = try h.a.alloc(RlLayer, 2 * slab.layers);
        for (table, 0..) |*t, i| {
            const l = i % slab.layers;
            const w = &c.s.w.layers[l];
            t.* = std.mem.zeroes(RlLayer);
            inline for (@typeInfo(sched.Layer).@"struct".field_names) |f| {
                const v = @field(w, f);
                if (@TypeOf(v) == u64) @field(t, f) = v else if (@TypeOf(v) == glue.Lin) @field(t, f) = lin(v) else for (v, &@field(t, f)) |x, *y| {
                    y.* = lin(x);
                }
            }
            t.ring = r.ring.ptr + l * slab.ring_bytes;
            t.l = @intCast(l);
            t.index = @intFromBool(w.iwqb.T != 0);
            if (sched.poolOf(l)) |p| {
                t.ratio = slab.pool_ratio[p];
                t.src = @intFromBool(slab.pool_layers[p] == l);
                t.codes = r.planes[p][0].ptr;
                t.scales = r.planes[p][1].ptr;
                t.ikeys = r.planes[p][2].ptr;
                t.iscales = r.planes[p][3].ptr;
                if (p < 3) {
                    t.raw_kv = r.raws.ptr + 2 * p * slab.raw_bytes;
                    t.raw_sc = r.raws.ptr + (2 * p + 1) * slab.raw_bytes;
                }
            }
        }
        const g: RlGlob = .{ .head = lin(c.s.w.head), .head_nw = c.s.w.norm, .cosp = c.s.st.cos[0], .sinp = c.s.st.sin[0], .cosc = c.s.st.cos[1], .sinc = c.s.st.sin[1], .ctx = @intCast(cs.state), .p0 = @intCast(cs.pos0) };
        r.h0 = try h.a.alloc(u16, most * 4 * D);
        for (0..most) |i| for (0..4) |j| @memcpy(std.mem.sliceAsBytes(r.h0[(i * 4 + j) * D ..][0..D]), cs.emb[i * slab.x_row ..][0..slab.x_row]);
        start(o.chain, try std.fmt.parseInt(c_int, o.arch, 10), table.ptr, &g, r.h0.ptr, cs.sum.ptr, cs.eg.ptr);
        return r;
    }

    fn lin(v: glue.Lin) RlLin {
        return .{ .T = v.T, .suh = v.suh, .svh = v.svh, .K = v.K, .N = v.N, .K2 = v.K2 };
    }

    fn run(r: *Reference, a: usize, b: usize, engram: bool) !void {
        try r.h.c.ctx.makeCurrent();
        const pos = r.h.case.pos0;
        const bad: [2048]u8 = @splat(0x3c);
        for (pos..pos + most) |q| {
            for (0..slab.layers) |l| try r.ring.upload(l * slab.ring_bytes + q % slab.ring_rows * 1024, bad[0..1024]);
            for (0..6) |k| try r.raws.upload(k * slab.raw_bytes + q % slab.raw_rows * 2048, &bad);
            for (r.planes, slab.pool_ratio) |p, ratio| for (p, slab.plane_row) |buf, row| try buf.upload(q / ratio * row, bad[0..row]);
        }
        r.opt(if (engram) 7 else 0, 0, 0, 0);
        r.check(@intCast(a), @intCast(b), 0, 1);
    }

    /// Everything both leave on the card, by name; prints the first difference.
    fn same(r: *Reference, counts: [2]usize) !bool {
        const c = r.h.c;
        try c.ctx.makeCurrent();
        const buf = try r.h.a.alloc(u8, 2 * most * slab.logits_row);
        defer r.h.a.free(buf);
        var good = true;
        for (0..2) |k| {
            const n = counts[k];
            if (n == 0) continue;
            const g = &c.s.grp[k];
            const list = [_]struct { [:0]const u8, u64, usize, usize }{
                .{ "h", c.s.last[k], 8 * D, 8 * D }, .{ "pre", g.pre[0], 16, 16 },            .{ "post", g.post, 16, 16 },
                .{ "comb", g.comb, 64, 64 },         .{ "G", g.G, 8 * D, 8 * D },             .{ "at", g.at, 4 * D, 4 * D },
                .{ "xF", g.xF, 2 * D, 2 * D },       .{ "top", g.top, 4096, 4096 },           .{ "cblk", g.cblk, 8192, 8192 },
                .{ "xN", g.xN, 2 * D, 2 * D },       .{ "logits", g.logits, 517120, 517120 }, .{ "tok", g.tok, 4, 4 },
                .{ "pick", g.pick, 24, 28 },         .{ "wts", g.wts, 24, 28 },
            };
            for (list) |x| for (0..n) |i| {
                const mine = buf[0..x[2]];
                const theirs = buf[most * slab.logits_row ..][0..x[2]];
                try c.d.check(c.d.api.cuMemcpyDtoH_v2(mine.ptr, x[1] + i * x[2], x[2]), "cuMemcpyDtoH");
                try c.d.check(c.d.api.cuMemcpyDtoH_v2(theirs.ptr, r.ptr(@intCast(k), x[0].ptr) + i * x[3], x[2]), "cuMemcpyDtoH");
                if (!std.mem.eql(u8, mine, theirs)) {
                    std.debug.print("  group {d} row {d}: {s} differs\n", .{ k, i, x[0] });
                    good = false;
                }
            };
        }
        // the whole rings and raw stores, and the pool rows around the round
        const at = c.s.st;
        for (0..slab.layers) |l| good = try r.equal("ring", l, at.ring[l], r.ring.ptr + l * slab.ring_bytes, slab.ring_bytes, buf) and good;
        for (0..6) |k| good = try r.equal("raw store", k, at.raws[k], r.raws.ptr + k * slab.raw_bytes, slab.raw_bytes, buf) and good;
        const pos = r.h.case.pos0;
        for (0..4) |p| for (0..4) |j| {
            const row: usize = slab.plane_row[j];
            const first = (pos - 64) / slab.pool_ratio[p];
            // (the last row, the scratch of a pair still open, is not compared)
            const n = (pos + most) / slab.pool_ratio[p] - first;
            good = try r.equal("pool", p * 4 + j, at.planes[p][j] + first * row, r.planes[p][j].ptr + first * row, n * row, buf) and good;
        };
        return good;
    }

    fn equal(r: *Reference, what: []const u8, i: usize, a: u64, b: u64, n: usize, buf: []u8) !bool {
        const d = &r.h.c.d;
        try d.check(d.api.cuMemcpyDtoH_v2(buf.ptr, a, n), "cuMemcpyDtoH");
        try d.check(d.api.cuMemcpyDtoH_v2(buf[n..].ptr, b, n), "cuMemcpyDtoH");
        if (std.mem.eql(u8, buf[0..n], buf[n..][0..n])) return true;
        std.debug.print("  {s} {d} differs\n", .{ what, i });
        return false;
    }
};

// ---- the modes ----

/// The kernels' own answer to the head against the logits: the first largest; the 24 best, ties to the lower id.
fn headRight(r: *const Result, head: slab.HeadOut, i: usize) bool {
    const row = r.logitRow(i);
    var best: usize = 0;
    for (row, 0..) |v, j| if (v > row[best]) {
        best = j;
    };
    if (head == .argmax) return r.tok[i] == best;
    const c = r.cand[i * slab.cand_stride ..][0..slab.cand_stride];
    if (std.mem.readInt(u64, c[0..8], .little) != 0) return false;
    var low: f32 = std.math.inf(f32);
    var low_id: u32 = 0;
    var seen: [24]u32 = undefined;
    for (0..24) |j| {
        const v: f32 = @bitCast(std.mem.readInt(u32, c[8 + 8 * j ..][0..4], .little));
        const id = std.mem.readInt(u32, c[12 + 8 * j ..][0..4], .little);
        if (id >= row.len or row[id] != v or std.mem.indexOfScalar(u32, seen[0..j], id) != null) return false;
        seen[j] = id;
        if (v < low or (v == low and id > low_id)) {
            low = v;
            low_id = id;
        }
    }
    // nothing outside the list is before its last
    for (row, 0..) |v, j| if ((v > low or (v == low and j < low_id)) and std.mem.indexOfScalar(u32, &seen, @intCast(j)) == null) return false;
    return true;
}

fn check(h: *Host, o: *const Opts) !bool {
    const say = std.debug.print;
    var bad: usize = 0;
    // a clear is over when it returns: nothing is left on the stream the rounds' streams do not wait for
    for (0..5) |_| {
        try h.c.ctx.makeCurrent();
        try h.c.clear();
        if (h.c.d.api.cuStreamQuery(null) != 0) bad += 1;
        try h.c.zeroStore();
        if (h.c.d.api.cuStreamQuery(null) != 0) bad += 1;
    }
    // no position in its extent's last pair, the open pairs' scratch row
    {
        var d = try h.desc(&.{ .parts = &.{.{ .n = 5 }} });
        d.end[4] = d.base[4] + d.pos[4] + 3;
        if (!h.c.s.accepts(&d, h.c.context, h.c.pool, h.c.streams)) bad += 1;
        d.end[4] -= 1;
        if (h.c.s.accepts(&d, h.c.context, h.c.pool, h.c.streams)) bad += 1;
    }
    say("clears waited for, an extent's last pair refused: {d} failures\n", .{bad});
    var ref: ?Reference = if (o.rounds.len > 0) try .init(h, o) else null;
    var one = try Result.init(h.a);
    var two = try Result.init(h.a);
    for ([_]bool{ false, true }) |engram| {
        var rounds: usize = 0;
        for (1..most + 1) |n| {
            var first = true;
            var last: usize = 0;
            // every split with at most 8 rows a group for a few sizes, else unsplit, the split of a round and 1 + rest
            for (1..n + 1) |a| {
                if (a > 8 or n - a > 8) continue;
                const usual = a == n or a == (n + 1) / 2 or a == 1 or a + 1 == n;
                if (!usual and n != 7) continue;
                const jitter: u32 = if (a % 2 == 1) 60 else 0;
                try h.run(&.{ .parts = &.{.{ .n = n }}, .a = a, .engram = engram, .jitter = jitter }, &two);
                if (ref) |*x| try x.run(a, n - a, engram);
                rounds += 1;
                last = a;
                if (ref) |*x| if (!try x.same(.{ a, n - a })) {
                    bad += 1;
                    say("{d} rows as {d}+{d}, engram {}: DIFFERS from rounds.cpp\n", .{ n, a, n - a, engram });
                };
                if (first) std.mem.swap(Result, &one, &two) else for (0..n) |i| if (two.differs(i, &one, i)) |what| {
                    bad += 1;
                    say("{d} rows as {d}+{d}: row {d}: {s} not the first split's\n", .{ n, a, n - a, i, what });
                };
                first = false;
            }
            try h.marks.result("{d} rows, engram {}", .{ n, engram }, &one, n);
        }
        say("{s}, {s} Engram, 1 to 16 rows: {d} rounds, {d} failures so far\n", .{ if (ref != null) "rounds.cpp" else "the splits", if (engram) "with" else "without", rounds, bad });
    }
    // the heads
    var heads: usize = 0;
    for ([_]usize{ 1, 2, 5, 8, 11, 16 }) |n| for ([_]slab.HeadOut{ .full, .argmax, .candidates }) |head| {
        try h.run(&.{ .parts = &.{.{ .n = n }}, .head = head, .jitter = 30 }, &two);
        if (head == .full) std.mem.swap(Result, &one, &two) else for (0..n) |i| {
            if (two.differs(i, &one, i)) |what| {
                bad += 1;
                say("head {t}, {d} rows, row {d}: {s} not the full round's\n", .{ head, n, i, what });
            }
            if (!headRight(&two, head, i)) {
                bad += 1;
                say("head {t}, {d} rows, row {d}: not the logits' best\n", .{ head, n, i });
            }
        }
        heads += 1;
    };
    say("heads: {d} rounds, {d} failures so far\n", .{ heads, bad });
    // streams at their own slots and extents, deep and shallow, each against itself alone at slot 0, base 0
    const shift = [_]usize{ 0, 5001, 230000, 261445 };
    const slot = [_]usize{ 2, 0, 3, 1 };
    const base = [_]usize{ 524288, 0, 786432, 262144 };
    var alone: [4]Result = undefined;
    for (&alone, shift) |*r, s| {
        r.* = try Result.init(h.a);
        try h.run(&.{ .parts = &.{.{ .shift = s, .n = 8 }} }, r);
        try h.marks.result("8 rows from {d} positions back", .{s}, r, 8);
    }
    const sets = [_][4]usize{ .{ 4, 4, 4, 4 }, .{ 8, 0, 8, 0 }, .{ 1, 7, 3, 2 }, .{ 0, 5, 0, 6 }, .{ 0, 0, 1, 1 }, .{ 0, 0, 0, 8 }, .{ 3, 0, 0, 0 }, .{ 2, 2, 2, 1 }, .{ 0, 3, 5, 8 }, .{ 0, 0, 3, 0 } };
    var streams: usize = 0;
    for (0..2) |turn| for (sets) |set| {
        var parts: [4]Part = undefined;
        var n: usize = 0;
        for (0..4) |k| {
            const s = if (turn == 0) k else 3 - k; // the streams' order in the round
            if (set[s] == 0) continue;
            parts[n] = .{ .shift = shift[s], .n = set[s], .slot = slot[s], .base = base[s] };
            n += 1;
        }
        try h.run(&.{ .parts = parts[0..n], .head = if (turn == 0) .argmax else .candidates, .jitter = 60 }, &two);
        var i: usize = 0;
        for (parts[0..n]) |p| {
            const s = std.mem.indexOfScalar(usize, &shift, p.shift).?;
            for (0..p.n) |j| {
                if (two.differs(i, &alone[s], j)) |what| {
                    bad += 1;
                    say("streams {any}, turn {d}: stream {d} row {d}: {s} not the stream's alone\n", .{ set, turn, s, j, what });
                }
                i += 1;
            }
        }
        streams += 1;
    };
    say("1 to 4 streams at slots {any}, bases {any}, positions down to 300: {d} rounds, {d} failures so far\n", .{ slot, base, streams, bad });
    // the deepest bucket for shallower rows, their extent's end or the pool's far inside it: only visible keys are read
    if (h.c.context > 262144) {
        for (shift, slot, base, 0..) |x, y, z, s| {
            try h.run(&.{ .parts = &.{.{ .shift = x, .n = 7, .slot = y, .base = z }}, .bucket = h.c.context }, &two);
            for (0..7) |i| if (two.differs(i, &alone[s], i)) |what| {
                bad += 1;
                say("bucket {d}, stream {d} row {d}: {s} not its own bucket's\n", .{ h.c.context, s, i, what });
            };
        }
        say("4 streams in a bucket of {d}: {d} failures so far\n", .{ h.c.context, bad });
    }
    // the same rows in two rounds, one after the other: the second reads what the first stored
    {
        try h.run(&.{ .parts = &.{.{ .n = 5, .slot = 1, .base = 262144 }} }, null);
        try h.runOnly(&.{ .parts = &.{.{ .first = 5, .n = 3, .slot = 1, .base = 262144 }} }, &two);
        for (0..3) |i| if (two.differs(i, &alone[0], 5 + i)) |what| {
            bad += 1;
            say("rows 5 to 7 in a round of their own: row {d}: {s}\n", .{ i, what });
        };
        say("a round after a round: {d} failures so far\n", .{bad});
    }
    bad += try pairs(h, &one, &two);
    // the copies: what went to the card comes back
    {
        const back = h.mem.span(.{ .off = slab.state_off, .len = slab.image_bytes });
        const want = try h.a.dupe(u8, h.case.image);
        Host.spoilImage(want, h.case.pos0);
        try h.place(.{ .n = 1, .slot = 3, .base = 786432 });
        @memset(back, 0);
        try h.card.image(.from_card, 3, 0);
        if (!std.mem.eql(u8, back, want)) {
            bad += 1;
            say("a slot's image does not come back\n", .{});
        }
        var pieces: usize = 0;
        for (0..h.case.state / piece - 1) |k| {
            const at = h.case.pieceAt(k);
            const to = h.mem.span(.{ .off = slab.state_off + slab.state_step, .len = at.len });
            @memset(to, 0);
            try h.card.pool(.from_card, 786432, at.from, at.to, 1);
            if (!std.mem.eql(u8, to, h.case.pool[at.off..][0..at.len])) {
                bad += 1;
                say("pool piece {d} does not come back\n", .{k});
            }
            pieces += 1;
        }
        say("copies: an image and {d} pieces there and back, {d} failures so far\n", .{ pieces, bad });
    }
    say("RESULT: {s}\n", .{if (bad == 0) "PASS" else "FAIL"});
    return bad == 0;
}

/// The state's bytes a round at `pos` leaves, of slot 0 and base 0: the image, then the pool rows of the piece it is in.
fn stateOf(h: *Host, pos: usize, out: []u8) ![]u8 {
    const img = h.mem.span(.{ .off = slab.state_off, .len = slab.image_bytes });
    try h.card.image(.from_card, 0, 0);
    @memcpy(out[0..img.len], img);
    var list: [slab.pool_spans]slab.PoolSpan = undefined;
    const from = (pos - 4096) / 2 * 2;
    const to = pos + most; // (not the extent's last row: open pairs of both groups write it and nothing reads it)
    const n = try slab.poolSpans(0, from, to, &list);
    try h.card.pool(.from_card, 0, from, to, 1);
    @memcpy(out[img.len..][0..n], h.mem.span(.{ .off = slab.state_off + slab.state_step, .len = n }));
    return out[0 .. img.len + n];
}

/// A pair of positions with its even row in group A and its odd row in B: B compresses it from A's raw rows (layers 2, 8, 14).
/// Every split of 2 to 9 rows from an odd and an even position, A's answers held back so that B is always the first to be
/// ready, against the same rows in one group (or the first split where they are more than 8); then the two broken orders.
fn pairs(h: *Host, one: *Result, two: *Result) !usize {
    const say = std.debug.print;
    var bad: usize = 0;
    var cut: usize = 0;
    var rounds: usize = 0;
    const len = slab.image_bytes + slab.state_step;
    const want = try h.a.alloc(u8, len);
    const got = try h.a.alloc(u8, len);
    for ([_]usize{ 0, 1 }) |shift| for (2..10) |n| {
        const pos = h.case.pos0 - shift;
        var state: []u8 = undefined;
        var first = true;
        var a = @min(n, 8) + 1;
        while (a > 1) {
            a -= 1;
            if (n - a > 8) continue;
            try h.run(&.{ .parts = &.{.{ .shift = shift, .n = n }}, .a = a, .hold_a = 200 }, if (first) one else two);
            rounds += 1;
            cut += @intFromBool(a < n and (pos + a) % 2 == 1);
            if (first) {
                state = try stateOf(h, pos, want);
                try h.marks.result("pairs, {d} rows from {d}", .{ n, pos }, one, n);
                try h.marks.put("pairs, {d} rows from {d}: the state left", .{ n, pos }, &.{state});
                first = false;
                continue;
            }
            for (0..n) |i| if (two.differs(i, one, i)) |what| {
                bad += 1;
                say("  {d}+{d} rows from {d}, row {d}: {s} not the unsplit round's\n", .{ a, n - a, pos, i, what });
            };
            if (!std.mem.eql(u8, state, try stateOf(h, pos, got))) {
                bad += 1;
                say("  {d}+{d} rows from {d}: the rings, raw or pool rows are not the unsplit round's\n", .{ a, n - a, pos });
            }
        }
    };
    say("pairs: {d} rounds of 2 to 9 rows from an odd and an even position, {d} with a pair cut, B always ready first: {d} failures\n", .{ rounds, cut, bad });
    // broken on purpose; the pair's compressed rows, in B, must come out wrong in every ratio-2 layer
    for ([_]@TypeOf(h.c.s.broken){ .no_wait, .early }) |v| {
        const shift = 1; // an even first position: A = 1 row, the pair's first half
        const pos = h.case.pos0 - shift;
        var hits: usize = 0;
        var layers_hit: [3]usize = @splat(0);
        const tries = 20;
        for (0..tries) |_| {
            try h.run(&.{ .parts = &.{.{ .shift = shift, .n = 2 }}, .a = 2 }, one);
            var good: [3][256]u8 = undefined;
            for (&good, 0..) |*g, p| try pairRow(h, p, pos, g);
            h.c.s.broken = v;
            defer h.c.s.broken = .no;
            try h.run(&.{ .parts = &.{.{ .shift = shift, .n = 2 }}, .a = 1, .hold_a = 200 }, two);
            hits += @intFromBool(two.differs(1, one, 1) != null);
            for (good, 0..) |g, p| {
                var row: [256]u8 = undefined;
                try pairRow(h, p, pos, &row);
                layers_hit[p] += @intFromBool(!std.mem.eql(u8, &g, &row));
            }
        }
        // without the wait B may still come late by chance, so not in every round
        const least: usize = if (v == .early) tries else 1;
        const caught = hits >= least and std.mem.min(usize, &layers_hit) >= least;
        if (!caught) bad += 1;
        say("pairs, broken on purpose ({t}): {d} of {d} rounds differ; the cut pair's compressed row wrong in {d}, {d}, {d} of them at layers 2, 8, 14{s}\n", .{ v, hits, tries, layers_hit[0], layers_hit[1], layers_hit[2], if (caught) "" else "  NOT CAUGHT" });
    }
    return bad;
}

/// The codes of the compressed row that closes at pos + 1, of ratio-2 pool p, at base 0.
fn pairRow(h: *Host, p: usize, pos: usize, out: *[256]u8) !void {
    try h.c.ctx.makeCurrent();
    try h.c.d.check(h.c.d.api.cuMemcpyDtoH_v2(out, h.c.s.st.planes[p][0] + pos / 2 * 256, 256), "cuMemcpyDtoH");
}

/// What lies on the card for good, read back: the weights and the RoPE tables against their files.
fn readBack(h: *Host, o: *const Opts) !bool {
    var why: cache.Why = .{};
    var f = try cache.File.open(h.a, h.io, o.weights, .{}, &why);
    defer f.close(h.io);
    try h.c.ctx.makeCurrent();
    const buf = try h.a.alloc(u8, 64 << 20);
    defer h.a.free(buf);
    var bad: usize = 0;
    for (f.tensors) |*t| {
        const want = f.bytesOf(t);
        var at: usize = 0;
        while (at < want.len) {
            const n = @min(buf.len, want.len - at);
            try h.c.weights.download(@as(usize, @intCast(t.offset)) + at, buf[0..n]);
            if (!cardz.same(buf[0..n], want[at..][0..n])) {
                bad += 1;
                const k = std.mem.indexOfDiff(u8, buf[0..n], want[at..][0..n]).?;
                var many: usize = 0;
                for (buf[0..n], want[at..][0..n]) |x, y| many += @intFromBool(x != y);
                const first = buf[k];
                try h.c.weights.download(@as(usize, @intCast(t.offset)) + at, buf[0..n]);
                std.debug.print("on the card {s} is not the file's: {d} bytes, the first at {d}: 0x{x:0>2}, the file has 0x{x:0>2}; read again 0x{x:0>2}, {s}\n", .{ t.name, many, at + k, first, want[at + k], buf[k], if (std.mem.eql(u8, buf[0..n], want[at..][0..n])) "all right: the first read was wrong, not the card" else "still wrong: on the card" });
            }
            at += n;
        }
    }
    const step = h.c.rope.len / 4;
    const rows = (h.c.context + most + 1) * 128;
    for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, i| {
        const all = try file(h.a, h.io, o.tables, name);
        defer h.a.free(all);
        var at: usize = 0;
        while (at < rows) {
            const n = @min(buf.len, rows - at);
            try h.c.rope.download(i * step + at, buf[0..n]);
            if (!cardz.same(buf[0..n], all[at..][0..n])) {
                bad += 1;
                std.debug.print("on the card {s} is not the file's, bytes {d} to {d}\n", .{ name, at, at + n });
            }
            at += n;
        }
    }
    return bad == 0;
}

fn write(h: *Host, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const f = try Io.Dir.cwd().createFile(h.io, try std.fs.path.join(h.a, &.{ dir, name }), .{});
    defer f.close(h.io);
    try f.writePositionalAll(h.io, bytes, 0);
}

fn replay(h: *Host, o: *const Opts) !bool {
    var first = try Result.init(h.a);
    var r = try Result.init(h.a);
    const n = h.case.rows;
    var good = true;
    for ([_]struct { a: usize, head: slab.HeadOut, slot: usize, base: usize }{
        .{ .a = n, .head = .full, .slot = 0, .base = 0 },
        .{ .a = (n + 1) / 2, .head = .argmax, .slot = 0, .base = 0 },
        .{ .a = 1, .head = .candidates, .slot = 3, .base = 524288 },
        .{ .a = (n + 1) / 2, .head = .full, .slot = 1, .base = 262144 },
    }, 0..) |v, k| {
        try h.run(&.{ .parts = &.{.{ .n = n, .slot = v.slot, .base = v.base }}, .a = v.a, .head = v.head, .jitter = 60 }, &r);
        if (k == 0) std.mem.swap(Result, &first, &r) else for (0..n) |i| {
            if (r.differs(i, &first, i)) |what| {
                good = false;
                std.debug.print("form {d}, row {d}: {s} not the first form's\n", .{ k, i, what });
            }
            if (v.head != .full and !headRight(&r, v.head, i)) {
                good = false;
                std.debug.print("form {d}, row {d}: not the logits' best\n", .{ k, i });
            }
            if (v.head == .argmax) first.tok[i] = r.tok[i];
        }
    }
    const kept = try readBack(h, o);
    try h.marks.result("captured, {d} rows at {d}", .{ n, h.case.pos0 }, &first, n);
    if (std.mem.eql(u8, o.mode, "replay")) {
        try write(h, o.case, "logits.out", std.mem.sliceAsBytes(first.logits[0 .. n * slab.vocab]));
        try write(h, o.case, "taps.out", first.taps[0 .. n * slab.taps_row]);
        try write(h, o.case, "tok.out", std.mem.sliceAsBytes(first.tok[0..n]));
    }
    std.debug.print("{d} rows at {d}: unsplit, split, 1 + rest and another slot and extent: {s}; weights and tables on the card: {s}\n", .{ n, h.case.pos0, if (good) "equal" else "DIFFER", if (kept) "the files'" else "DIFFER from the files" });
    return good and kept;
}

fn kit(h: *Host, o: *const Opts) !bool {
    const say = std.debug.print;
    if (o.expect.len > 0) try h.marks.read(try file(h.a, h.io, "", o.expect));
    const t0 = h.now();
    var good = try check(h, o);
    const synth = h.case;
    var dirs = std.mem.tokenizeScalar(u8, o.replays, ',');
    while (dirs.next()) |dir| {
        const case = try h.a.create(Case);
        case.* = try .load(h.a, h.io, dir);
        h.case = case;
        h.dirty = @splat(null);
        good = try replay(h, o) and good;
    }
    h.case = synth;
    h.dirty = @splat(null);
    const m = &h.marks;
    if (o.record.len > 0) try write(h, "", o.record, m.out.items);
    if (o.expect.len > 0) {
        const all = m.seen == m.want.count();
        say("HASHES: {d} results, {d} recorded, {d} differ\n", .{ m.seen, m.want.count(), m.bad });
        good = good and all and m.bad == 0;
    }
    try h.c.ctx.makeCurrent();
    const mem = try h.c.ctx.memInfo();
    say("MEMORY: {d} MiB of buffers; {d} MiB of the card's {d} still free\n", .{ cuda.usage(false).device >> 20, mem.free >> 20, mem.total >> 20 });
    say("checked in {d:.1} s\n", .{h.since(t0) / 1e6});
    try kitTime(h, try std.fmt.parseInt(usize, o.cpu, 10));
    return good;
}

const CpuSet = [16]u64;
extern "c" fn pthread_setaffinity_np(t: std.c.pthread_t, n: usize, set: *const CpuSet) c_int;

fn putOn(t: std.c.pthread_t, set: *const CpuSet) !void {
    if (pthread_setaffinity_np(t, @sizeOf(CpuSet), set) != 0) return error.CannotPin;
}

/// A round's time by rows, the iGPU's side beginning `igpu_queue` us after queueRound's return and taking 150 us an answer, against
/// the same round with everything queued before; the card's thread on any core, then on `cpu` alone, where this program's other
/// threads never are.
fn kitTime(h: *Host, cpu: usize) !void {
    const say = std.debug.print;
    var all: CpuSet = undefined;
    if (std.os.linux.errno(std.os.linux.syscall3(.sched_getaffinity, 0, @sizeOf(CpuSet), @intFromPtr(&all))) != .SUCCESS) return error.NoAffinity;
    var one: CpuSet = @splat(0);
    one[cpu / 64] = @as(u64, 1) << @intCast(cpu % 64);
    var rest = all;
    rest[cpu / 64] &= ~one[cpu / 64];
    h.watch = true;
    defer h.watch = false;
    try putOn(std.c.pthread_self(), &rest); // (the iGPU's threads are made by this one)
    for ([_]*const CpuSet{ &all, &one }, 0..) |set, turn| {
        try putOn(h.c.thread.?.getHandle(), set);
        if (turn == 0) say("TIME, the launch thread free; medians of 25, us\n", .{}) else say("TIME, the launch thread on core {d}; medians of 25, us\n", .{cpu});
        for ([_]usize{ 1, 2, 4, 8, 16 }) |n| {
            var launch: [25]f64 = undefined;
            var round: [25]f64 = undefined;
            var held: [25]f64 = undefined;
            for (0..27) |i| for ([_]bool{ true, false }) |before| {
                try h.run(&.{ .parts = &.{.{ .n = n }}, .work = 150, .held = before, .begin = if (before) .at_once else .after }, null);
                if (i < 2) continue;
                if (before) held[i - 2] = h.round_us else {
                    round[i - 2] = h.round_us;
                    launch[i - 2] = h.launch_us;
                }
            };
            const longest = std.mem.max(f64, &round);
            const slowest = std.mem.max(f64, &launch);
            const x = median(&round);
            const y = median(&held);
            say("  {d:>2} rows: round {d:.0} (longest {d:.0}), all queued before {d:.0}, lost {d:.0}; {d} launches queued in {d:.0} (longest {d:.0})\n", .{ n, x, longest, y, x - y, h.c.s.launches, median(&launch), slowest });
        }
    }
}

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

/// The host's time to queue a round and what the round loses to it. Every way of a row count in turn, 40 times.
fn time(h: *Host) !void {
    const Way = struct { name: []const u8, held: bool = false, begin: @FieldType(Round, "begin") = .at_once };
    const ways = [_]Way{ .{ .name = "all queued before", .held = true }, .{ .name = "at once" }, .{ .name = "beside", .begin = .beside }, .{ .name = "after queueRound", .begin = .after } };
    for ([_]u32{ 0, 150 }) |work| {
        std.debug.print("the iGPU's side begins ..; {d} us an answer; medians of 40, us\n", .{work});
        for ([_]usize{ 1, 4, 5, 8, 11, 16 }) |n| {
            var q: [40]f64 = undefined;
            var r: [ways.len][40]f64 = undefined;
            for (0..43) |i| for (ways, 0..) |w, j| {
                try h.run(&.{ .parts = &.{.{ .n = n }}, .work = work, .held = w.held, .begin = w.begin }, null);
                if (i < 3) continue;
                if (j == 1) q[i - 3] = h.queue_us;
                r[j][i - 3] = h.round_us;
            };
            const longest = std.mem.max(f64, &q);
            std.debug.print("  {d:>2} rows, {d} launches, queueRound {d:.0} (longest {d:.0}); round:", .{ n, h.c.s.launches, median(&q), longest });
            for (ways, &r) |w, *x| std.debug.print(" {s} {d:.0}", .{ w.name, median(x) });
            std.debug.print("\n", .{});
        }
    }
}

fn fault(h: *Host, kind: []const u8) !bool {
    const parts: []const Part = &.{.{ .n = 5 }};
    try h.run(&.{ .parts = parts }, null);
    const eql = std.mem.eql;
    const t = h.now();
    const want_ms: f64 = @floatFromInt(h.c.s.wait_ns / 1_000_000);
    if (eql(u8, kind, "timeout") or eql(u8, kind, "peer")) h.answer = false;
    const rows: ?usize = if (eql(u8, kind, "engram0")) 0 else if (eql(u8, kind, "engram1")) 1 else null;
    h.withheld = rows;
    var other: ?std.Thread = null;
    if (eql(u8, kind, "peer")) other = try std.Thread.spawn(.{}, struct {
        fn f(x: *Host) void {
            x.pause(50_000);
            x.mem.fail(.link, .{ .why = .peer, .at = .r1, .group = 0, .layer = 0 });
        }
    }.f, .{h});
    if (eql(u8, kind, "gpu")) h.c.s.w.layers[7].wqb.T = 0x1000; // an address nothing is mapped at
    if (eql(u8, kind, "refused")) h.c.s.w.layers[7].wqb.svh += 1;
    var other_case = h.case.*;
    if (eql(u8, kind, "round")) {
        other_case.pos0 += h.c.context;
        h.case = &other_case;
    }
    // the index kernel's err word of group B, set by hand: that the kernel sets it is its own test's business
    if (eql(u8, kind, "index")) {
        try h.c.ctx.makeCurrent();
        try h.c.status.upload(@offsetOf(sched.Status, "own") + @sizeOf(sched.Own), std.mem.asBytes(&@as(u32, 1)));
    }
    if (eql(u8, kind, "nan") or eql(u8, kind, "inf")) { // the embedding of the last row alone
        const emb = try h.a.dupe(u8, other_case.emb);
        for (std.mem.bytesAsSlice(u16, emb[4 * slab.x_row ..][0..slab.x_row])) |*x| x.* = if (kind[0] == 'n') 0x7fc0 else 0x7f80;
        other_case.emb = emb;
        h.case = &other_case;
    }
    const got = h.runOnly(&.{ .parts = parts }, null);
    if (other) |x| x.join();
    const ms = h.since(t) / 1e3;
    if (got) |_| {
        std.debug.print("fault {s}: the round ended WITHOUT an error\n", .{kind});
        return false;
    } else |err| std.debug.print("fault {s}: {t} after {d:.0} ms (wait limit {d:.0} ms)\n", .{ kind, err, ms, want_ms });
    // what the host saw is on the host's line, what a kernel saw on the card's
    const by_host = rows == null and !eql(u8, kind, "timeout") and !eql(u8, kind, "peer");
    if (by_host != (h.mem.fault(.host) != null) or (by_host and !eql(u8, kind, "gpu") and if (h.mem.fault(.card)) |f| f.why != .stopped else false)) {
        std.debug.print("fault {s}: on the wrong line\n", .{kind});
        return false;
    }
    if (rows) |j| {
        const f = h.mem.fault(.card) orelse return false;
        if (f.at != .engram or f.layer != sched.engram_at[j]) {
            std.debug.print("fault {s}: the card's line names {t}, layer {d}\n", .{ kind, f.at, f.layer });
            return false;
        }
    }
    const again = h.card.check();
    const next = h.runOnly(&.{ .parts = parts }, null);
    if (again) |_| return false else |err| std.debug.print("check again: {t}\n", .{err});
    if (next) |_| return false else |err| std.debug.print("a round after it: {t}\n", .{err});
    return true;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var o: Opts = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (!std.mem.startsWith(u8, args[i], "--")) {
            if (o.mode.len == 0) o.mode = args[i] else o.kind = args[i];
            continue;
        }
        const known = inline for (@typeInfo(Opts).@"struct".field_names) |f| {
            if (std.mem.eql(u8, args[i][2..], f) and i + 1 < args.len) {
                i += 1;
                @field(o, f) = args[i];
                break true;
            }
        } else false;
        if (!known) {
            std.debug.print("unknown option {s}\n", .{args[i]});
            return 2;
        }
    }
    const eql = std.mem.eql;
    const with_case = !eql(u8, o.mode, "memory") and !eql(u8, o.mode, "weights");
    if (o.mode.len == 0 or o.weights.len == 0 or (with_case and o.case.len == 0)) {
        std.debug.print("usage: tf-dsv41-card-round check|replay|time|memory|weights N|kit|fault KIND --weights FILE --tables DIR [--cubins DIR] --case DIR [--rounds SO --chain DIR] ..\n", .{});
        return 2;
    }
    const case: Case = if (with_case) try .load(a, io, o.case) else undefined;
    var h = Host.open(a, init.gpa, io, &o, &case, eql(u8, o.mode, "memory")) catch |err| {
        std.debug.print("open: {t}\n", .{err});
        return 1;
    };
    var good = true;
    if (eql(u8, o.mode, "check")) good = try check(&h, &o);
    if (eql(u8, o.mode, "replay")) good = try replay(&h, &o);
    if (eql(u8, o.mode, "weights")) for (0..try std.fmt.parseInt(usize, o.kind, 10)) |_| {
        good = try readBack(&h, &o) and good;
    };
    if (eql(u8, o.mode, "time")) try time(&h);
    if (eql(u8, o.mode, "kit")) good = kit(&h, &o) catch |err| failed: {
        std.debug.print("kit: {t}\n", .{err});
        break :failed false;
    };
    if (eql(u8, o.mode, "fault")) good = try fault(&h, o.kind);
    if (eql(u8, o.mode, "memory")) {
        try h.c.ctx.makeCurrent();
        const m = try h.c.ctx.memInfo();
        std.debug.print("open; {d} MiB of buffers; the card has {d} MiB free of {d}; pid {d}: press return\n", .{ cuda.usage(false).device >> 20, m.free >> 20, m.total >> 20, std.os.linux.getpid() });
        var b: [1]u8 = undefined;
        _ = std.posix.read(0, &b) catch 0;
    }
    const t = h.now();
    h.close();
    std.debug.print("closed in {d:.0} ms\n", .{@as(f64, @floatFromInt(t.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6});
    return if (good) 0 else 1;
}
