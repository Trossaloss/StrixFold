//! TF_DS_FORCE=FILE (rank 0), a test: a request whose prompt is one of the file's texts continues with that text's own
//! tokens. The round loop takes them as forced drafts, all of them kept, in windows of the rows the text asks for (more
//! than a drafter's six at one time too), through the normal decode rounds; every row's full logits come to the host and
//! what they say of the next word goes to TF_DS_FORCE_OUT. Two servers over the same file are compared position by
//! position (tools/dsv41-cuda/kl/kl.py), so a difference in one does not send it down another text.
//!
//! The file: {"k": 1024, "full_every": 61, "texts": [{"name", "prompt": [ids], "tokens": [ids], "rows": [16, 8, ..]}]}.
//! A text's first token follows the prompt pass; tokens[j] (j from 0) is a round's row and the record of the chances of
//! tokens[j + 1], so a text of n tokens has n - 1 records.
//!
//! With TF_DS_PREFILL_KL (prefill_kl.zig: how prompts are read) the file has "window": 128, and a text's first 128 records are
//! its prompt's last rows, the replay window, from the prompt pass itself (streams = 0); the last of them is the chance of
//! tokens[0]. Each text also says in "from" how many tokens of its prompt a kept state must bring (0: it is read whole).
//! OUT is then a comma list, a file for each pass of the check: the texts are asked for once for every pass, all of them
//! before any is asked again, and when a pass ends its kept states go stale, so that the next one reads for itself.
//! Without REF the first file has the tokens and the others the chances of those. With "state": true each file has another
//! beside it, OUT.state: what every chunk of the texts left in the encoder's state (prefill_kl.Kept and its bytes, one after
//! the other).
//!
//! OUT: a JSON line padded to `head_bytes`, then a record a position in the texts' order: Meta, then the k likeliest
//! tokens (u32) and their log chances (f32), the likeliest first. With TF_DS_FORCE_REF=REF (an OUT of the same file
//! without a REF of its own) the k log chances of REF's tokens only, in REF's order. OUT.full: the whole logits (f32) of
//! records 0, full_every, 2 full_every ..., to measure what keeping k of them loses.
const std = @import("std");
const lanes = @import("lanes");
const prefill_kl = @import("prefill_kl.zig");

pub const head_bytes = 4096;
/// A stream's widest forced window: its rings hold the window before it and this many rows (prompt.ring_extra).
pub const most_rows = 16;

pub const Text = struct {
    name: []const u8,
    prompt: []const u32,
    tokens: []const u32,
    rows: []const u8,
    from: u32 = 0, // the rows a kept state brings
    // made by open
    at: u32 = 0, // its first record
    asked: u8 = 0,
    ended: u8 = 0,

    pub fn records(t: *const Text) usize {
        return t.tokens.len - 1;
    }
};

const File = struct { k: u32, full_every: u32, window: u32 = 0, state: bool = false, texts: []Text };

/// A request of a text: which one, and in which pass over the file.
pub const At = struct { text: u32, pass: u8 };

const Out = struct { file: std.Io.File, full: std.Io.File, ref: bool, state: ?std.Io.File = null, state_at: u64 = 0 };

pub const Meta = extern struct {
    done: u32 = 1, // 0: never written; 1: right; 2: a logit that is not finite, the chances are NaN
    text: u32,
    j: u32, // the row's token in the text
    round: u32, // the server's forced rounds, from 0
    rows: u8, // of the round
    row: u8, // in the round
    width: u8, // of the stream's window
    at: u8, // in the window
    streams: u8, // 0: a prompt's row (rows, row: of its chunk's part of the window; at: in the window)
    pad: [3]u8 = @splat(0),
    ms: f32, // the round's, without the logits' way to the host
    target: u32, // tokens[j + 1]
    target_lp: f32 = std.math.nan(f32),
    top: [2]u32 = @splat(0), // this run's two likeliest
    top_lp: [2]f32 = @splat(std.math.nan(f32)),
    rest: f32 = std.math.nan(f32), // the chance of all tokens without a value below
    resumed: u32 = 0, // the rows a kept state brought to the prompt
};

/// The round a row belongs to.
pub const Round = struct { round: u32, rows: usize, streams: usize, ms: f64 };

pub const Forced = struct {
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    texts: []Text,
    k: usize,
    vocab: usize,
    full_every: usize,
    window: usize,
    outs: []Out,
    ref: []const u8, // REF's records (empty: none)
    now: At = undefined, // the prompt pass in hand (sink)
    listed: []bool, // [vocab], false between two rows
    ids: []u32, // [k]
    record: []align(4) u8,
    rounds: u32 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8, out: []const u8, ref: ?[]const u8, vocab: usize, round_rows: usize) !*Forced {
        const x = try gpa.create(Forced);
        errdefer gpa.destroy(x);
        x.arena = .init(gpa);
        errdefer x.arena.deinit();
        const a = x.arena.allocator();
        const cwd = std.Io.Dir.cwd();
        const bytes = try cwd.readFileAlloc(io, path, a, .limited(1 << 28));
        const file = try std.json.parseFromSliceLeaky(File, a, bytes, .{ .ignore_unknown_fields = true });
        if (file.k < 2 or file.k > vocab or file.full_every == 0 or file.texts.len == 0) return error.BadForcedFile;
        var n: usize = 0;
        for (file.texts, 0..) |*t, i| {
            if (t.prompt.len == 0 or t.tokens.len < 2 or t.rows.len == 0) return error.BadForcedFile;
            for (t.rows) |r| if (r == 0 or r > @min(round_rows, most_rows)) return error.BadForcedFile;
            for ([_][]const u32{ t.prompt, t.tokens }) |ids| for (ids) |id| if (id >= vocab) return error.BadForcedFile;
            for (file.texts[0..i]) |o| if (std.mem.eql(u32, o.prompt, t.prompt)) return error.ForcedPromptTwice;
            t.at = @intCast(n);
            if (file.window > 0 and (t.prompt.len < file.window or t.from > t.prompt.len - file.window)) return error.BadForcedFile;
            n += file.window + t.records();
        }
        var sha: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &sha, .{});
        x.* = .{ .arena = x.arena, .io = io, .texts = file.texts, .k = file.k, .vocab = vocab, .full_every = file.full_every, .window = file.window, .outs = &.{}, .ref = &.{}, .listed = try a.alloc(bool, vocab), .ids = try a.alloc(u32, file.k), .record = undefined };
        @memset(x.listed, false);
        const head = try a.alloc(u8, head_bytes);
        @memset(head, ' ');
        head[head_bytes - 1] = '\n';
        // (REF's is this line with "ref": false)
        const line = "{{\"forced\": 1, \"texts_sha256\": \"{s}\", \"records\": {d}, \"k\": {d}, \"vocab\": {d}, \"full_every\": {d}, \"window\": {d}, \"ref\": {}}}";
        if (ref) |p| {
            _ = try std.fmt.bufPrint(head, line, .{ &std.fmt.bytesToHex(sha, .lower), n, x.k, vocab, x.full_every, x.window, false });
            const all = try cwd.readFileAlloc(io, p, a, .limited(1 << 32));
            if (all.len != head_bytes + n * recordBytes(x.k, false) or !std.mem.eql(u8, all[0..head_bytes], head)) return error.ForcedRefIsOfAnotherFile;
            x.ref = all[head_bytes..];
            for (0..n) |i| if (std.mem.readInt(u32, x.ref[i * recordBytes(x.k, false) ..][0..4], .little) != 1) return error.ForcedRefNotWhole;
        }
        x.record = try a.alignedAlloc(u8, .@"4", recordBytes(x.k, false));
        const outs = try a.alloc(Out, std.mem.countScalar(u8, out, ',') + 1);
        errdefer x.closeOuts();
        var it = std.mem.splitScalar(u8, out, ',');
        for (outs, 0..) |*o, i| {
            const name = it.next().?;
            if (name.len == 0) return error.BadForcedOut;
            o.ref = ref != null or i > 0;
            o.file = try cwd.createFile(io, name, .{ .read = true });
            o.full = cwd.createFile(io, try std.mem.concat(a, u8, &.{ name, ".full" }), .{}) catch |err| {
                o.file.close(io);
                return err;
            };
            o.state = null;
            o.state_at = 0;
            x.outs = outs[0 .. i + 1];
            if (file.state) o.state = try cwd.createFile(io, try std.mem.concat(a, u8, &.{ name, ".state" }), .{});
            @memset(head[0 .. head_bytes - 1], ' ');
            _ = try std.fmt.bufPrint(head, line, .{ &std.fmt.bytesToHex(sha, .lower), n, x.k, vocab, x.full_every, x.window, o.ref });
            try o.file.setLength(io, head_bytes + n * recordBytes(x.k, o.ref)); // (a record nobody wrote reads as done = 0)
            try o.file.writePositionalAll(io, head, 0);
        }
        std.log.warn("dsv41: TF_DS_FORCE={s}: a test: requests with one of its {d} prompts are answered with its text, {d} positions to {s}", .{ path, x.texts.len, n, out });
        return x;
    }

    fn closeOuts(x: *Forced) void {
        for (x.outs) |o| {
            if (o.state) |f| f.close(x.io);
            o.full.close(x.io);
            o.file.close(x.io);
        }
        x.outs = &.{};
    }

    pub fn close(x: *Forced) void {
        x.closeOuts();
        const gpa = x.arena.child_allocator;
        x.arena.deinit();
        gpa.destroy(x);
    }

    pub fn recordBytes(k: usize, with_ref: bool) usize {
        return @sizeOf(Meta) + k * @as(usize, if (with_ref) 4 else 8);
    }

    /// The request's text, its tokens forced on the stream; null: a request like any other.
    pub fn begin(x: *Forced, gpa: std.mem.Allocator, s: *lanes.Stream) !?At {
        const i = for (x.texts, 0..) |*t, i| {
            if (std.mem.eql(u32, t.prompt, s.prompt())) break i;
        } else return null;
        const t = &x.texts[i];
        if (s.max_new != t.tokens.len or s.eos.len > 0 or s.structure != null) {
            std.log.err("dsv41: TF_DS_FORCE: {s} needs max_tokens {d} (not {d}) and ignore_eos", .{ t.name, t.tokens.len, s.max_new });
            return error.BadForcedRequest;
        }
        const pass = if (x.window > 0) t.asked else 0;
        if (pass > 0) for (x.texts) |*o| if (pass >= x.outs.len or o.ended < pass) {
            std.log.warn("dsv41: TF_DS_FORCE: {s} is asked for time {d} before every text of the pass before had its reply, or there is no such pass", .{ t.name, pass + 1 });
            return error.BadForcedRequest;
        };
        s.think_open = false; // (neither its budget nor the loop guard may cut the text)
        s.think_budget = 0;
        s.loop_guard = false;
        s.force_rows = t.rows;
        s.force.clearRetainingCapacity();
        try s.force.appendSlice(gpa, t.tokens);
        t.asked += @intFromBool(x.window > 0);
        return .{ .text = @intCast(i), .pass = pass };
    }

    /// The text's stream is gone. True when that ends a pass over the file which another follows.
    pub fn ended(x: *Forced, at: At) bool {
        if (x.window == 0) return false;
        x.texts[at.text].ended = at.pass + 1;
        for (x.texts) |*t| if (t.ended != at.pass + 1) return false;
        return at.pass + 1 < x.outs.len;
    }

    /// The prompt pass of a text begins at row `start`: as the file says, or its passes would not compare.
    pub fn resumed(x: *Forced, at: At, start: usize) !void {
        const t = &x.texts[at.text];
        if (t.from == start) return;
        std.log.warn("dsv41: TF_DS_FORCE: {s} is read from row {d}, not from {d} as its file says: a kept state is missing, or one too many is there", .{ t.name, start, t.from });
        return error.ForcedTextReadElsewhere;
    }

    /// What takes the prompt's last rows of `at` (prefill_kl.Run.sink); null when the file does not ask for them.
    pub fn sink(x: *Forced, at: At) ?prefill_kl.Sink {
        if (x.window == 0) return null;
        x.now = at;
        return .{ .ctx = x, .take = takeRows, .state = if (x.outs[at.pass].state != null) takeState else null };
    }

    fn takeState(ctx: *anyopaque, kept: prefill_kl.Kept, bytes: []const u8) anyerror!void {
        const x: *Forced = @ptrCast(@alignCast(ctx));
        const o = &x.outs[x.now.pass];
        var k = kept;
        k.text = x.now.text;
        try o.state.?.writePositionalAll(x.io, std.mem.asBytes(&k), o.state_at);
        try o.state.?.writePositionalAll(x.io, bytes, o.state_at + @sizeOf(prefill_kl.Kept));
        o.state_at += @sizeOf(prefill_kl.Kept) + bytes.len;
    }

    fn takeRows(ctx: *anyopaque, start: usize, n: usize, logits: []const f32) anyerror!void {
        const x: *Forced = @ptrCast(@alignCast(ctx));
        const t = &x.texts[x.now.text];
        const first = t.prompt.len - x.window;
        if (start < first or start + n > t.prompt.len or logits.len != n * x.vocab) return error.ForcedRowIsNotTheText;
        for (0..n) |r| {
            const p = start + r;
            const i = p - first;
            _ = try x.put(x.now, t.at + i, .{ .text = x.now.text, .j = @intCast(i), .round = std.math.maxInt(u32), .rows = @intCast(n), .row = @intCast(r), .width = @intCast(x.window), .at = @intCast(i), .streams = 0, .ms = 0, .target = if (p + 1 < t.prompt.len) t.prompt[p + 1] else t.tokens[0], .resumed = t.from }, logits[r * x.vocab ..][0..x.vocab]);
        }
    }

    /// One row's record: row `at` of a window whose first row is token `first` of the text. The model's own next token.
    pub fn row(x: *Forced, which: At, first: usize, at: usize, width: usize, id: i32, in_round: usize, r: Round, logits: []const f32) !u32 {
        const t = &x.texts[which.text];
        const j = first + at;
        if (j >= t.tokens.len or id != @as(i64, t.tokens[j])) return error.ForcedRowIsNotTheText;
        if (j + 1 == t.tokens.len) return 0; // (the text's last token: nothing follows)
        const i = x.window + j;
        return x.put(which, t.at + i, .{ .text = which.text, .j = @intCast(i), .round = r.round, .rows = @intCast(r.rows), .row = @intCast(in_round), .width = @intCast(width), .at = @intCast(at), .streams = @intCast(r.streams), .ms = @floatCast(r.ms), .target = t.tokens[j + 1], .resumed = t.from }, logits);
    }

    /// Record n of the pass's file. The likeliest token.
    fn put(x: *Forced, which: At, n: usize, meta: Meta, logits: []const f32) !u32 {
        const o = x.outs[which.pass];
        const whole = recordBytes(x.k, false);
        const record = x.record[0..recordBytes(x.k, o.ref)];
        const m: *Meta = @ptrCast(record.ptr);
        const values = record[@sizeOf(Meta)..];
        const lps: []f32 = @alignCast(std.mem.bytesAsSlice(f32, values[values.len - 4 * x.k ..]));
        if (!o.ref) {
            likeliest(logits, x.ids);
            @memcpy(values[0 .. 4 * x.k], std.mem.sliceAsBytes(x.ids));
        } else if (x.ref.len > 0) {
            @memcpy(std.mem.sliceAsBytes(x.ids), x.ref[n * whole + @sizeOf(Meta) ..][0 .. 4 * x.k]);
        } else {
            // the file of this server's own first pass
            const have = record[0 .. @sizeOf(Meta) + 4 * x.k];
            if (try x.outs[0].file.readPositionalAll(x.io, have, head_bytes + n * whole) != have.len or std.mem.readInt(u32, have[0..4], .little) != 1) return error.ForcedRefNotWhole;
            @memcpy(std.mem.sliceAsBytes(x.ids), have[@sizeOf(Meta)..]);
        }
        m.* = meta;
        measure(logits, x.ids, x.listed, m, lps);
        try o.file.writePositionalAll(x.io, record, head_bytes + n * record.len);
        if (n % x.full_every == 0) try o.full.writePositionalAll(x.io, std.mem.sliceAsBytes(logits), n / x.full_every * logits.len * 4);
        return m.top[0];
    }
};

/// Whether a comes behind b: the smaller logit, of two equal ones the later token.
fn behind(logits: []const f32, a: u32, b: u32) bool {
    return logits[a] < logits[b] or (logits[a] == logits[b] and a > b);
}

/// The ids.len largest logits' tokens, the largest first.
fn likeliest(logits: []const f32, ids: []u32) void {
    // a heap with the last of them at its top; then taken apart from its end
    for (ids, 0..) |*v, i| v.* = @intCast(i);
    var i = ids.len / 2;
    while (i > 0) {
        i -= 1;
        sink(logits, ids, i);
    }
    for (ids.len..logits.len) |t| if (behind(logits, ids[0], @intCast(t))) {
        ids[0] = @intCast(t);
        sink(logits, ids, 0);
    };
    var n = ids.len;
    while (n > 1) {
        n -= 1;
        std.mem.swap(u32, &ids[0], &ids[n]);
        sink(logits, ids[0..n], 0);
    }
}

fn sink(logits: []const f32, heap: []u32, from: usize) void {
    var i = from;
    while (true) {
        var c = 2 * i + 1;
        if (c >= heap.len) return;
        if (c + 1 < heap.len and behind(logits, heap[c + 1], heap[c])) c += 1;
        if (!behind(logits, heap[c], heap[i])) return;
        std.mem.swap(u32, &heap[c], &heap[i]);
        i = c;
    }
}

/// The log chances of `ids`, of m.target and of the two likeliest, and the chance of every token not in `ids`.
fn measure(logits: []const f32, ids: []const u32, listed: []bool, m: *Meta, lps: []f32) void {
    @memset(lps, std.math.nan(f32));
    for (logits) |v| if (!std.math.isFinite(v)) {
        m.done = 2;
        return;
    };
    var top: [2]u32 = if (behind(logits, 0, 1)) .{ 1, 0 } else .{ 0, 1 };
    for (2..logits.len) |i| {
        if (logits[i] > logits[top[0]]) {
            top[1] = top[0]; // (not in one literal: it would be written over first)
            top[0] = @intCast(i);
        } else if (logits[i] > logits[top[1]]) top[1] = @intCast(i);
    }
    for (ids) |id| listed[id] = true;
    defer for (ids) |id| {
        listed[id] = false;
    };
    const max = logits[top[0]];
    var in: f64 = 0; // both without the likeliest's 1, so that a sure word's log chance keeps its digits
    var out: f64 = 0;
    for (logits, listed, 0..) |v, l, i| {
        if (i == top[0]) continue;
        const e: f64 = @exp(v - max);
        if (l) in += e else out += e;
    }
    const z = std.math.log1p(in + out);
    if (!listed[top[0]]) out += 1;
    const lp = struct {
        fn of(v: f32, most: f32, log_z: f64) f32 {
            return @floatCast(@as(f64, v) - most - log_z);
        }
    }.of;
    for (ids, lps) |id, *p| p.* = lp(logits[id], max, z);
    m.target_lp = lp(logits[m.target], max, z);
    m.top = top;
    m.top_lp = .{ lp(max, max, z), lp(logits[top[1]], max, z) };
    m.rest = @floatCast(out / @exp(z));
}

// ---- tests ----

const t_ = std.testing;

test "the likeliest tokens and their chances are a full sort's, ties by token; what is not listed adds up to the rest" {
    const n = 5000;
    var logits: [n]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(3);
    for (&logits) |*v| v.* = @round(prng.random().floatNorm(f32) * 40) / 8; // (many equal ones)
    var order: [n]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, &order, @as([]const f32, &logits), struct {
        fn less(l: []const f32, a: u32, b: u32) bool {
            return behind(l, b, a);
        }
    }.less);
    var listed: [n]bool = @splat(false);
    for ([_]usize{ 2, 3, 64, 1000, n }) |k| {
        var ids: [n]u32 = undefined;
        likeliest(&logits, ids[0..k]);
        try t_.expectEqualSlices(u32, order[0..k], ids[0..k]);
        var lps: [n]f32 = undefined;
        var m: Meta = .{ .text = 0, .j = 0, .round = 0, .rows = 1, .row = 0, .width = 1, .at = 0, .streams = 1, .ms = 0, .target = 77 };
        measure(&logits, ids[0..k], &listed, &m, lps[0..k]);
        var z: f64 = 0;
        for (logits) |v| z += @exp(@as(f64, v));
        var sum: f64 = m.rest;
        for (ids[0..k], lps[0..k]) |id, p| {
            try t_.expectApproxEqAbs(@as(f64, logits[id]) - @log(z), p, 1e-5);
            sum += @exp(@as(f64, p));
        }
        try t_.expectApproxEqAbs(@as(f64, 1), sum, 1e-6);
        try t_.expect(m.top[0] == order[0] and m.top[1] == order[1] and m.top_lp[0] == lps[0] and m.done == 1);
        try t_.expectApproxEqAbs(@as(f64, logits[77]) - @log(z), m.target_lp, 1e-5);
        // the same from a list that lacks the likeliest: another run's
        if (k == 64) {
            measure(&logits, order[1..65], &listed, &m, lps[0..64]);
            sum = m.rest;
            for (lps[0..64]) |p| sum += @exp(@as(f64, p));
            try t_.expectApproxEqAbs(@as(f64, 1), sum, 1e-6);
        }
        for (listed) |l| try t_.expect(!l);
    }
    logits[9] = std.math.nan(f32);
    var m: Meta = .{ .text = 0, .j = 0, .round = 0, .rows = 1, .row = 0, .width = 1, .at = 0, .streams = 1, .ms = 0, .target = 77 };
    var lps: [2]f32 = undefined;
    measure(&logits, order[0..2], &listed, &m, &lps);
    try t_.expect(m.done == 2 and std.math.isNan(lps[0]) and std.math.isNan(m.target_lp));
}

test "a sure word's log chance keeps its digits" {
    var logits: [100]f32 = @splat(-30);
    logits[4] = 0;
    var listed: [100]bool = @splat(false);
    var m: Meta = .{ .text = 0, .j = 0, .round = 0, .rows = 1, .row = 0, .width = 1, .at = 0, .streams = 1, .ms = 0, .target = 4 };
    var lps: [2]f32 = undefined;
    measure(&logits, &.{ 4, 0 }, &listed, &m, &lps);
    const want = 99 * @exp(@as(f64, -30));
    try t_.expectApproxEqRel(-want, @as(f64, m.target_lp), 1e-6);
    try t_.expectApproxEqRel(want * 98 / 99, @as(f64, m.rest), 1e-6);
}

/// The round loop's fake target behind a verify that hands each window's rows to a Forced, as Lanes.verify does.
const Loop = struct {
    x: *Forced,
    fake: lanes.fake.Fake,
    vtable: lanes.backend.Backend.VTable = undefined,
    inner: *const lanes.backend.Backend.VTable = undefined,
    texts: [4]*lanes.Stream = undefined,
    widths: std.ArrayList([2]u8) = .empty, // each round's rows by stream (0: not in it)

    fn backend(l: *Loop) lanes.backend.Backend {
        const b = l.fake.backend();
        l.inner = b.vtable;
        l.vtable = b.vtable.*;
        l.vtable.verify = verify;
        return .{ .ptr = b.ptr, .vtable = &l.vtable };
    }

    fn verify(ptr: *anyopaque, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        const l: *Loop = @alignCast(@fieldParentPtr("fake", f));
        try l.inner.verify(ptr, windows, out);
        var rows: usize = 0;
        for (windows) |w| rows += w.rows();
        var both: [2]u8 = .{ 0, 0 };
        var row0: usize = 0;
        for (windows) |w| {
            const text: u32 = for (l.texts, 0..) |s, i| {
                if (s == w.stream) break @intCast(i);
            } else unreachable;
            both[text] = @intCast(w.rows());
            const first: usize = @intCast(w.stream.cache_len - w.stream.prompt_len);
            for (0..w.rows()) |r| {
                const id = if (r == 0) w.pending else w.tokens[r - 1];
                var logits: [100]f32 = @splat(0);
                logits[id] = 1; // (each record tells its row's token)
                _ = try l.x.row(.{ .text = text, .pass = 0 }, first, r, w.rows(), @intCast(id), row0 + r, .{ .round = l.x.rounds, .rows = rows, .streams = windows.len, .ms = 1 }, &logits);
            }
            row0 += w.rows();
        }
        l.x.rounds += 1;
        try l.widths.append(t_.allocator, both);
    }
};

/// The texts through the round loop with the served geometry; each round's rows by stream. OUT stays in `dir`.
fn through(dir: *std.testing.TmpDir, json: []const u8, ref: bool, widths: *std.ArrayList([2]u8)) !void {
    const gpa = t_.allocator;
    const io = t_.io;
    try dir.dir.writeFile(io, .{ .sub_path = "texts.json", .data = json });
    var pb: [3][128]u8 = undefined;
    var path: [3][]const u8 = undefined;
    for (&path, &pb, [_][]const u8{ "texts.json", if (ref) "b" else "a", "a" }) |*p, *b, name| p.* = try std.fmt.bufPrint(b, ".zig-cache/tmp/{s}/{s}", .{ &dir.sub_path, name });
    const x = try Forced.open(gpa, io, path[0], path[1], if (ref) path[2] else null, 100, 16);
    defer x.close();
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 30 + 5 * @as(f64, @floatFromInt(w)) };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 6, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 5, .window_costs = costs[0..6], .shared_costs = &costs, .hidden_rows = true, .batch_rows = 16, .max_streams = 4, .draft_probabilities = true, .draft_streams = true }, 16, 15);
    defer cfg.deinit(gpa);
    var l: Loop = .{ .x = x, .fake = .{ .gpa = gpa } };
    defer l.fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, l.backend(), clock.clock());
    defer engine.deinit();
    var ss: [2]lanes.Stream = undefined;
    for (x.texts, ss[0..x.texts.len], 0..) |t, *s, i| {
        s.* = try .init(gpa, .{ .id = t.name, .prompt = t.prompt, .max_new = @intCast(t.tokens.len), .eos = &.{}, .think_close = &.{ 90, 91 }, .think_end = 91, .think_budget = 5, .loop_guard = true });
        l.texts[i] = s;
        try t_.expectEqual(At{ .text = @intCast(i), .pass = 0 }, (try x.begin(gpa, s)).?);
    }
    defer for (ss[0..x.texts.len]) |*s| s.deinit(gpa);
    for (ss[0..x.texts.len]) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    for (x.texts, ss[0..x.texts.len]) |t, *s| {
        try t_.expectEqualSlices(u32, t.tokens, s.emitted()); // every row kept, whatever the target would have said
        try t_.expect(s.reason == .length);
    }
    widths.* = l.widths;
}

fn readOut(dir: *std.testing.TmpDir, name: []const u8) ![]align(4) u8 {
    return dir.dir.readFileAllocOptions(t_.io, name, t_.allocator, .limited(1 << 20), .@"4", null);
}

test "a forced text: every row kept, windows of the rows asked for, the last one cut by the text's end; a record a position" {
    var dir = t_.tmpDir(.{});
    defer dir.cleanup();
    // 1 + (16 + 3 + 1) + 5 of the next 16: the last window ends with the text; its last row has no record
    var json: std.Io.Writer.Allocating = .init(t_.allocator);
    defer json.deinit();
    try json.writer.writeAll("{\"k\": 4, \"full_every\": 7, \"texts\": [{\"name\": \"one\", \"prompt\": [1, 2, 3], \"rows\": [16, 3, 1], \"tokens\": [5");
    for (1..26) |i| try json.writer.print(", {d}", .{5 + i * 3 % 80});
    try json.writer.writeAll("]}]}");
    var widths: std.ArrayList([2]u8) = .empty;
    try through(&dir, json.written(), false, &widths);
    defer widths.deinit(t_.allocator);
    try t_.expectEqualSlices([2]u8, &.{ .{ 16, 0 }, .{ 3, 0 }, .{ 1, 0 }, .{ 6, 0 } }, widths.items);
    const a = try readOut(&dir, "a");
    defer t_.allocator.free(a);
    const size = Forced.recordBytes(4, false);
    try t_.expectEqual(head_bytes + 25 * size, a.len);
    for (0..25) |j| {
        const m: *const Meta = @ptrCast(@alignCast(a[head_bytes + j * size ..].ptr));
        const token: u32 = @intCast(5 + j * 3 % 80);
        try t_.expect(m.done == 1 and m.j == j and m.top[0] == token and m.target == 5 + (j + 1) * 3 % 80);
        const place: [3]usize = if (j < 16) .{ 0, j, 16 } else if (j < 19) .{ 1, j - 16, 3 } else if (j < 20) .{ 2, 0, 1 } else .{ 3, j - 20, 6 };
        try t_.expect(m.round == place[0] and m.row == place[1] and m.at == place[1] and m.rows == place[2] and m.width == place[2]);
        try t_.expectEqual(token, std.mem.bytesToValue(u32, a[head_bytes + j * size + @sizeOf(Meta) ..][0..4]));
    }
    const full = try readOut(&dir, "a.full");
    defer t_.allocator.free(full);
    try t_.expectEqual(4 * 100 * 4, full.len); // records 0, 7, 14 and 21
    try t_.expectEqual(@as(f32, 1), std.mem.bytesToValue(f32, full[(2 * 100 + 5 + 14 * 3 % 80) * 4 ..][0..4]));
    // the run compared with it: the first one's tokens, so the same values here
    var again: std.ArrayList([2]u8) = .empty;
    try through(&dir, json.written(), true, &again);
    defer again.deinit(t_.allocator);
    const b = try readOut(&dir, "b");
    defer t_.allocator.free(b);
    const short = Forced.recordBytes(4, true);
    try t_.expectEqual(head_bytes + 25 * short, b.len);
    for (0..25) |j| try t_.expectEqualSlices(u8, a[head_bytes + j * size + @sizeOf(Meta) + 16 ..][0..16], b[head_bytes + j * short + @sizeOf(Meta) ..][0..16]);
    // another file's REF is refused
    try dir.dir.writeFile(t_.io, .{ .sub_path = "texts.json", .data = "{\"k\": 4, \"full_every\": 7, \"texts\": [{\"name\": \"x\", \"prompt\": [1], \"rows\": [1], \"tokens\": [5, 6]}]}" });
    var pb: [2][128]u8 = undefined;
    try t_.expectError(error.ForcedRefIsOfAnotherFile, Forced.open(t_.allocator, t_.io, try std.fmt.bufPrint(&pb[0], ".zig-cache/tmp/{s}/texts.json", .{&dir.sub_path}), "/dev/null", try std.fmt.bufPrint(&pb[1], ".zig-cache/tmp/{s}/a", .{&dir.sub_path}), 100, 16));
}

test "two forced texts at once share rounds of both their rows; one that ends leaves the other its windows" {
    var dir = t_.tmpDir(.{});
    defer dir.cleanup();
    var json: std.Io.Writer.Allocating = .init(t_.allocator);
    defer json.deinit();
    try json.writer.writeAll("{\"k\": 2, \"full_every\": 100, \"texts\": [{\"name\": \"one\", \"prompt\": [1, 2, 3], \"rows\": [8], \"tokens\": [5");
    for (1..40) |i| try json.writer.print(", {d}", .{5 + i * 3 % 80});
    try json.writer.writeAll("]}, {\"name\": \"two\", \"prompt\": [1, 2], \"rows\": [8, 4], \"tokens\": [6");
    for (1..19) |i| try json.writer.print(", {d}", .{6 + i * 7 % 80});
    try json.writer.writeAll("]}]}");
    var widths: std.ArrayList([2]u8) = .empty;
    try through(&dir, json.written(), false, &widths);
    defer widths.deinit(t_.allocator);
    // (39 and 18 records; "two" ends inside its third window of 8, seven rows)
    try t_.expectEqualSlices([2]u8, &.{ .{ 8, 8 }, .{ 8, 4 }, .{ 8, 7 }, .{ 8, 0 }, .{ 8, 0 } }, widths.items);
    const a = try readOut(&dir, "a");
    defer t_.allocator.free(a);
    const size = Forced.recordBytes(2, false);
    for (0..39 + 18) |n| {
        const m: *const Meta = @ptrCast(@alignCast(a[head_bytes + n * size ..].ptr));
        try t_.expect(m.done == 1 and m.text == @intFromBool(n >= 39) and m.j == n - 39 * @as(usize, m.text));
        if (m.text == 1) try t_.expect(m.row == 8 + m.at and m.streams == 2);
    }
}

test "TF_DS_PREFILL_KL's texts: a pass for each file, the prompt's last rows first, each pass once and in its turn" {
    const gpa = t_.allocator;
    const io = t_.io;
    var dir = t_.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(io, .{ .sub_path = "texts.json", .data = "{\"k\": 3, \"full_every\": 4, \"window\": 4, \"state\": true, \"texts\": [" ++
        "{\"name\": \"one\", \"prompt\": [1, 2, 3, 4, 5, 6], \"rows\": [2], \"tokens\": [7, 8, 9]}," ++
        "{\"name\": \"two\", \"prompt\": [1, 2, 3, 4, 5, 6, 7, 8], \"rows\": [2], \"tokens\": [9, 10], \"from\": 2}]}" });
    var pb: [2][256]u8 = undefined;
    const texts = try std.fmt.bufPrint(&pb[0], ".zig-cache/tmp/{s}/texts.json", .{&dir.sub_path});
    const outs = try std.fmt.bufPrint(&pb[1], ".zig-cache/tmp/{s}/a,.zig-cache/tmp/{s}/c1", .{ &dir.sub_path, &dir.sub_path });
    const x = try Forced.open(gpa, io, texts, outs, null, 20, 16);
    defer x.close();
    // a row's logits: its likeliest is its own token, a little less so in the second pass
    const say = struct {
        fn row(out: []f32, id: u32, pass: usize) void {
            for (out, 0..) |*v, i| v.* = -@as(f32, @floatFromInt(i)) / 8;
            out[id] = 3 - @as(f32, @floatFromInt(pass)) / 4;
        }
    }.row;
    for (0..2) |pass| for (x.texts, 0..) |t, i| {
        var s: lanes.Stream = try .init(gpa, .{ .id = t.name, .prompt = t.prompt, .max_new = @intCast(t.tokens.len), .eos = &.{} });
        defer s.deinit(gpa);
        const at = (try x.begin(gpa, &s)).?;
        try t_.expectEqual(At{ .text = @intCast(i), .pass = @intCast(pass) }, at);
        // too early for another pass: this one has not ended
        if (i == 0) {
            var again: lanes.Stream = try .init(gpa, .{ .id = t.name, .prompt = t.prompt, .max_new = @intCast(t.tokens.len), .eos = &.{} });
            defer again.deinit(gpa);
            try t_.expectError(error.BadForcedRequest, x.begin(gpa, &again));
        }
        try x.resumed(at, t.from);
        try t_.expectError(error.ForcedTextReadElsewhere, x.resumed(at, t.from + 1));
        // the window's rows come from two chunks
        const first = t.prompt.len - 4;
        const k = x.sink(at).?;
        for ([_][2]usize{ .{ first, 1 }, .{ first + 1, 3 } }) |c| {
            var logits: [3 * 20]f32 = undefined;
            for (0..c[1]) |r| say(logits[r * 20 ..][0..20], t.prompt[c[0] + r], pass);
            try k.take(k.ctx, c[0], c[1], logits[0 .. c[1] * 20]);
        }
        try k.state.?(k.ctx, .{ .start = first, .n = 4, .pool_from = 0, .len = 5, .hash = pass }, "state");
        try t_.expectError(error.ForcedRowIsNotTheText, k.take(k.ctx, first - 1, 1, &@as([20]f32, @splat(0))));
        for (t.tokens, 0..) |id, j| {
            var logits: [20]f32 = undefined;
            say(&logits, id, pass);
            _ = try x.row(at, j, 0, 1, @intCast(id), 0, .{ .round = 5, .rows = 1, .streams = 1, .ms = 1 }, &logits);
        }
        try t_.expectEqual(pass == 0 and i == 1, x.ended(at)); // (nothing follows the last pass)
    };
    for ([_][]const u8{ "a", "c1" }, 0..) |name, pass| {
        const b = try readOut(&dir, name);
        defer gpa.free(b);
        const size = Forced.recordBytes(3, pass > 0);
        try t_.expectEqual(head_bytes + (4 + 2 + 4 + 1) * size, b.len);
        const ids = [_]u32{ 3, 4, 5, 6, 7, 8, 5, 6, 7, 8, 9 }; // each record's row
        const next = [_]u32{ 4, 5, 6, 7, 8, 9, 6, 7, 8, 9, 10 };
        for (ids, next, 0..) |id, target, n| {
            const m: *const Meta = @ptrCast(@alignCast(b[head_bytes + n * size ..].ptr));
            const j = if (n < 6) n else n - 6;
            try t_.expect(m.done == 1 and m.text == @intFromBool(n >= 6) and m.j == j and m.top[0] == id and m.target == target);
            try t_.expect((m.streams == 0) == (j < 4) and m.resumed == 2 * m.text);
            // the first value kept is the row's own token's in both files: the second file goes by the first one's tokens
            const lp = std.mem.bytesToValue(f32, b[head_bytes + n * size + @sizeOf(Meta) + @as(usize, if (pass > 0) 0 else 12) ..][0..4]);
            try t_.expectEqual(m.top_lp[0], lp);
        }
        const state = try readOut(&dir, if (pass > 0) "c1.state" else "a.state");
        defer gpa.free(state);
        try t_.expectEqual(2 * (48 + 5), state.len);
        try t_.expect(std.mem.readInt(u32, state[4..8], .little) == 0 and std.mem.readInt(u32, state[57..61], .little) == 1 and std.mem.eql(u8, state[101..], "state"));
        const full = try readOut(&dir, if (pass > 0) "c1.full" else "a.full");
        defer gpa.free(full);
        try t_.expectEqual(3 * 20 * 4, full.len);
    }
    var s: lanes.Stream = try .init(gpa, .{ .id = "one", .prompt = x.texts[0].prompt, .max_new = 3, .eos = &.{} });
    defer s.deinit(gpa);
    try t_.expectError(error.BadForcedRequest, x.begin(gpa, &s)); // a third pass has no file
}
