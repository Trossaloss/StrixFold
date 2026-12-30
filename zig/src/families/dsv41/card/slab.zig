//! The host memory the iGPU, the card and the link's threads share (the slab), for decode rounds on the card. Pure
//! layout and rules: std only, no GPU module. zig/kernels/dsv41_card_slab.h has the same values for the kernels.
//!
//! Each rank has ONE slab of this layout. On rank 1 the link's receiver stands in for the card, so the iGPU's `take`
//! is the same kernel on both ranks.
//!
//!   region            rank 0: writer -> readers                       rank 1: writer -> readers
//!   head              host at open -> all                             the same
//!   fault             each writer its own line -> all                 the same (no card)
//!   desc              host -> iGPU, link                              the same, from rank 0's verify frame
//!   PUB, x pick wts   card -> iGPU take, link sender                  link receiver -> iGPU take
//!   R1, part 1        link receiver -> iGPU give                      iGPU give1 -> link sender
//!   RET, sum          iGPU give -> card                               unused
//!   part 0            nobody (a check may keep rank 0's partial)      unused
//!   emb               host before the card's first launch -> card     unused
//!   ENGRAM, engram    host, any time in the round -> card             unused
//!   TAPS, taps        card -> iGPU tail, link sender                  link receiver -> iGPU tail
//!   HEAD, tok cand logits   card -> iGPU tail, host                   unused
//!   state             toCard: iGPU -> card; toHip: card -> iGPU, link   link (Link.pull) -> iGPU
//!
//! EPOCH. A flag is a u32 and holds the epoch of the last round that raised it. Rounds count 1, 2, 3 and so on over
//! u32's wrap; a waiter goes on when reached(flag, epoch): the signed difference is not negative. Zeroed memory is
//! "before round 1". The rule needs every flag within 2^31 rounds of the present: publish() rewrites all flags every
//! 2^30 rounds, since a round of one group raises none of group 1's.
//!
//! ORDER. A writer: the data, a fence that makes it visible to the system, then the flag. A reader: the flag, a
//! fence, then the data.
//!   CUDA writer   every thread stores, __threadfence_system(), __syncthreads(); thread 0 stores the flag (volatile),
//!                 __threadfence_system(). More than one block: the last block done raises it (a device counter).
//!   CUDA reader   thread 0 loops on a volatile load, __threadfence_system(), __syncthreads(), then all threads load.
//!   HIP writer    the same shape with __threadfence_system() and __hip_atomic_store(RELEASE, SYSTEM scope).
//!   HIP reader    __hip_atomic_load(ACQUIRE, SYSTEM scope) in the loop, then __syncthreads().
//!   host          raise(): a release store. isUp(): an acquire load.
//! Only plain loads and stores cross PCIe: no atomic read-modify-write on this memory from the card (a dock's link
//! may not carry PCIe atomics). So every word has ONE writer, and there is a fault line for each kind of writer.
//!
//! REUSE. x, pick, wts, part 1 and sum have one buffer a group for all layers. That is safe without more flags: the
//! card publishes layer l + 1 only after it read l's sum; the iGPU raised that after it copied l's x and read l's
//! part 1; part 1 exists only after rank 1 had all of l's x. The same chain orders rank 1's buffers. A kernel that
//! raises a flag must therefore be done READING the buffers of its layer too (take copies x, pick and wts out).
//!
//! FAULTS. Every wait ends after head.wait_ns: the waiter then calls fail() on its own line and returns without
//! touching data. Every wait also looks at all four lines (the card, across PCIe, every 64th turn or so); when one is
//! set it puts `stopped` and the flag it had not got on its own line, if that is free, and returns. So the lines say
//! where each writer stood, and the cause is a line that is not `stopped`. A fault is final: the pair ends. Nothing
//! clears it but init().
const std = @import("std");

pub const magic: u32 = 0x42534344;
pub const version: u32 = 1;
pub const page = 4096;

/// A round's rows at most. ROUND_ROWS is 16 in production and the scheduler may fill it (the plan's 14 is what was seen).
pub const max_rows = 16;
pub const max_groups = 2;
pub const max_group_rows = 8;
pub const layers = 40;
pub const hidden = 5120;
/// Routed experts a row. The shared expert runs on the card, so its slot is not here: the layout exl3_experts.decode
/// takes with DecodeScratch.slots = 6. The card's router gives it directly with topk = slots = 6.
pub const slots = 6;
pub const taps = 3;
pub const engram_layers = 2;
pub const engram_k = 6144;
pub const vocab = 129280;
pub const cand_stride = 528;
pub const head_dim = 512;

pub const x_row = hidden * 2;
pub const pick_row = slots * 4;
pub const part_row = hidden * 4;
pub const taps_row = taps * hidden * 2;
pub const engram_row = engram_k * 2;
pub const logits_row = vocab * 4;

fn up(n: usize, to: usize) usize {
    return std.mem.alignForward(usize, n, to);
}

pub const head_off = 0;
pub const fault_off = head_off + page;
pub const desc_off = fault_off + page;
pub const flags_off = desc_off + page;
pub const flag_group = page;
pub const flag_step = 64;

pub const x_off = 0x10000;
pub const pick_off = x_off + max_group_rows * x_row;
pub const wts_off = pick_off + 256;
pub const x_step = up(wts_off - x_off + max_group_rows * pick_row, page);
pub const part_step = up(max_group_rows * part_row, page);
pub const part0_off = up(x_off + max_groups * x_step, 0x10000);
pub const part1_off = part0_off + max_groups * part_step;
pub const sum_off = part1_off + max_groups * part_step;
pub const emb_off = sum_off + max_groups * part_step;
pub const engram_off = emb_off + up(max_rows * x_row, page);
pub const engram_step = up(max_rows * engram_row, page);
pub const taps_off = engram_off + engram_layers * engram_step;
pub const tok_off = taps_off + up(max_rows * taps_row, page);
pub const cand_off = tok_off + page;
pub const logits_off = up(cand_off + max_rows * cand_stride, 0x10000);
pub const state_off = up(logits_off + max_rows * logits_row, 0x10000);
pub const state_step = 8 << 20;
pub const state_bufs = 2;
pub const bytes = state_off + state_bufs * state_step;

/// The flag words' kinds, in the slab's order (two pages each, a page a group); the value + 1 is a fault's `at`.
pub const Flag = enum(u8) {
    pub_x,
    ret,
    r1,
    taps,
    head,
    engram,

    pub fn off(f: Flag) usize {
        return flags_off + @as(usize, @backingInt(f)) * max_groups * flag_group;
    }

    /// Words a group of this kind: the layers, the Engram layers (all in group 0's page), or one.
    pub fn count(f: Flag) usize {
        return switch (f) {
            .pub_x, .ret, .r1 => layers,
            .taps, .head => 1,
            .engram => engram_layers,
        };
    }
};

pub fn flagAt(f: Flag, group: usize, index: usize) usize {
    std.debug.assert(group < max_groups and index < f.count());
    return f.off() + group * flag_group + index * flag_step;
}

pub fn reached(flag: u32, want: u32) bool {
    return @as(i32, @bitCast(flag -% want)) >= 0;
}

pub const By = enum(u32) { host = 1, igpu = 2, card = 3, link = 4 };
pub const Why = enum(u8) {
    timeout = 1,
    /// a driver call or a launch failed
    driver = 2,
    /// the peer closed the link
    peer = 3,
    /// a message's header is not the one this rank expects
    mismatch = 4,
    /// a kernel refused its data (the index's err word)
    data = 5,
    /// this side is closing
    closed = 6,
    /// another writer's fault ended this wait; `at` is the flag it had not got. Never the first fault of a pair
    stopped = 7,
    _,
};
pub const At = enum(u8) { none = 0, pub_x = 1, ret = 2, r1 = 3, taps = 4, head = 5, engram = 6, state = 7, _ };

/// A fault word's fields: which wait or call gave up. Never 0 as a word, since `why` is not.
pub const Fault = packed struct(u32) {
    why: Why,
    at: At = .none,
    group: u8 = 0,
    layer: u8 = 0,
};

pub const Head = extern struct { magic: u32, version: u32, bytes: u64, wait_ns: u64, rank: u32, pad0: u32 = 0 };
pub const FaultLine = extern struct { why: u32, epoch: u32, pad: [14]u32 };

/// The two row groups of a round: A = the first ceil(R / 2) rows in the round's order, B = the rest; R = 1: A alone.
/// A window cut by the boundary keeps its earlier positions in A and its later ones in B.
pub const Split = struct { groups: u32, start: [max_groups]u32, count: [max_groups]u32 };

pub fn split(rows: usize) Split {
    std.debug.assert(rows >= 1 and rows <= max_rows);
    const r: u32 = @intCast(rows);
    const a = (r + 1) / 2;
    return .{ .groups = if (r == 1) 1 else 2, .start = .{ 0, a }, .count = .{ a, r - a } };
}

/// round.HeadMode's values the card runs (its check modes are refused at start).
pub const HeadOut = enum(u32) { full = 0, argmax = 1, candidates = 3 };

/// A round for all who run it. Both ranks fill it from the same rows, so the two descriptors are equal byte for byte.
/// The fields are what round.zig's setGlue, bucketFor and head read (the glue itself, positions modulo the rings and
/// so on, is made from pos, slot, base and end where it is needed, by setGlue's formulas).
/// rounds.cpp has one stream at slot 0, base 0: its rbase, cbase and index base must come from slot and base here.
pub const Desc = extern struct {
    epoch: u32 = 0,
    rows: u32,
    groups: u32,
    start: [max_groups]u32,
    count: [max_groups]u32,
    head: u32,
    want: u32 = 0,
    taps: u32 = 1,
    engram: u32 = engram_layers,
    streams: u32,
    bucket: u32,
    pad0: [3]u32 = @splat(0),
    id: [max_rows]i64 = @splat(0),
    pos: [max_rows]i64 = @splat(0),
    slot: [max_rows]i64 = @splat(0),
    base: [max_rows]i64 = @splat(0),
    end: [max_rows]i64 = @splat(0),

    pub fn group(d: *const Desc, g: usize) Range {
        return .{ .start = d.start[g], .n = d.count[g] };
    }
};
pub const Range = struct { start: usize, n: usize };

/// Bytes of the slab: a message's part or a region.
pub const Span = struct { off: usize, len: usize };

pub const Kind = enum(u8) { x = 1, part1 = 2, taps = 3, state = 4, engram = 5, _ };
/// What a link message carries, in its header as a u32.
pub const Site = packed struct(u32) { kind: Kind, group: u8 = 0, layer: u8 = 0, pad: u8 = 0 };
/// Before every message on the wire, little-endian. epoch: the round's; for state, the last round's.
pub const Wire = extern struct { magic: u32 = magic, site: u32, epoch: u32, len: u32 };

/// One message of a round: the sender waits for `flag`, sends the parts in order after one Wire; the receiver puts them at
/// the same offsets of its own slab, then raises the same flag.
pub const Message = struct {
    site: Site,
    flag: usize,
    parts: [3]Span,
    n: usize,

    pub fn len(m: *const Message) usize {
        var t: usize = 0;
        for (m.parts[0..m.n]) |p| t += p.len;
        return t;
    }
};

/// Rank 0's i-th message of a round: x of A0, B0, A1, .. B39, then the taps of A and of B; null: no more.
pub fn toRank1(d: *const Desc, i: usize) ?Message {
    const n = layers * d.groups;
    if (i >= n) {
        const g = i - n;
        if (d.taps == 0 or g >= d.groups) return null;
        const part: Span = .{ .off = taps_off + d.start[g] * taps_row, .len = d.count[g] * taps_row };
        return .{ .site = .{ .kind = .taps, .group = @intCast(g) }, .flag = flagAt(.taps, g, 0), .parts = .{ part, undefined, undefined }, .n = 1 };
    }
    const g = i % d.groups;
    const l = i / d.groups;
    const r: usize = d.count[g];
    const o = g * x_step;
    return .{
        .site = .{ .kind = .x, .group = @intCast(g), .layer = @intCast(l) },
        .flag = flagAt(.pub_x, g, l),
        .parts = .{ .{ .off = x_off + o, .len = r * x_row }, .{ .off = pick_off + o, .len = r * pick_row }, .{ .off = wts_off + o, .len = r * pick_row } },
        .n = 3,
    };
}

/// The Engram layers of the model, in the slab's order.
pub const engram_at = [engram_layers]usize{ 1, 14 };

/// Rank 1's i-th message of a round: its partials of A0, B0, A1, .. B39, and all rows of an Engram layer (rank 1 reads
/// them: forward.zig), each before the first partial that is made while they may still be on their way: the first layer's
/// before all, the second's before the partials of the layer ahead of it. null: no more.
pub fn toRank0(d: *const Desc, i: usize) ?Message {
    var k = i;
    if (d.engram != 0) for (engram_at, 0..) |l, j| {
        const at = if (j == 0) 0 else j + (l - 1) * d.groups;
        if (i == at) return engramRows(d, j);
        if (i > at) k -= 1;
    };
    if (k >= layers * d.groups) return null;
    return part1(d, k % d.groups, k / d.groups);
}

fn engramRows(d: *const Desc, j: usize) Message {
    const part: Span = .{ .off = engram_off + j * engram_step, .len = d.rows * engram_row };
    return .{ .site = .{ .kind = .engram, .layer = @intCast(engram_at[j]) }, .flag = flagAt(.engram, 0, j), .parts = .{ part, undefined, undefined }, .n = 1 };
}

/// Rank 1's partials of a group at a layer.
pub fn part1(d: *const Desc, g: usize, l: usize) Message {
    const part: Span = .{ .off = part1_off + g * part_step, .len = d.count[g] * part_row };
    return .{ .site = .{ .kind = .part1, .group = @intCast(g), .layer = @intCast(l) }, .flag = flagAt(.r1, g, l), .parts = .{ part, undefined, undefined }, .n = 1 };
}

// ---- the state's bytes in a staging buffer ----

pub const ring_rows = 144;
pub const raw_rows = 64;
/// A slot image in Model.snapCopy's order: 40 rings, then raw kv and raw score of layers 2, 8 and 14.
pub const ring_bytes = ring_rows * head_dim * 2;
pub const raw_bytes = raw_rows * head_dim * 4;
pub const image_bytes = layers * ring_bytes + 3 * 2 * raw_bytes;
/// The layers with a compressed pool (config kv_source_layer_ids) and their ratios.
pub const pool_layers = [_]u8{ 2, 8, 14, 20 };
pub const pool_ratio = [_]u8{ 2, 2, 2, 1 };
/// A pool row: codes, scales, index keys, index scales (Model.copyExtent's order).
pub const plane_row = [_]u16{ head_dim / 2, head_dim / 16, 64, 4 };
/// Positions a staging buffer of pool rows holds at most (890 B a position).
pub const piece_positions = 8192;

/// A plane's rows in a staging buffer: plane `plane` of pool layer `pool` (indexes above), rows first .. first + n - 1.
pub const PoolSpan = struct { pool: u8, plane: u8, first: usize, n: usize, off: usize, len: usize };
pub const pool_spans = pool_layers.len * plane_row.len;

/// The pool rows of positions [from, to) of the extent at `base`, one after the other: both drivers and both ranks
/// copy by this list. A pair still open at `to` is not in it (its first half is in the image's raw stores; the extent's
/// last row, where rounds put such a pair, is scratch that nothing reads). base and from: even.
pub fn poolSpans(base: usize, from: usize, to: usize, out: *[pool_spans]PoolSpan) error{BadPiece}!usize {
    if (base % 2 != 0 or from % 2 != 0 or to < from or to - from > piece_positions) return error.BadPiece;
    var at: usize = 0;
    var k: usize = 0;
    for (pool_ratio, 0..) |ratio, i| for (plane_row, 0..) |row, j| {
        const n = to / ratio - from / ratio;
        out[k] = .{ .pool = @intCast(i), .plane = @intCast(j), .first = (base + from) / ratio, .n = n, .off = at, .len = n * row };
        at += n * row;
        k += 1;
    };
    return at;
}

// ---- the host's side ----

pub const Slab = struct {
    mem: []align(page) u8,

    /// Zeroed anonymous pages, populated. Registering them (HIP, then CUDA) is their owner's work, before any kernel.
    pub fn map() !Slab {
        return .{ .mem = try std.posix.mmap(null, bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .POPULATE = true }, -1, 0) };
    }

    /// After both drivers unregistered it.
    pub fn unmap(s: *Slab) void {
        std.posix.munmap(s.mem);
        s.* = undefined;
    }

    /// Flags, faults and descriptor back to "before round 1". Nothing may be running.
    pub fn init(s: Slab, rank: u32, wait_ns: u64) void {
        @memset(s.mem[0..x_off], 0);
        s.at(Head, head_off).* = .{ .magic = magic, .version = version, .bytes = bytes, .wait_ns = wait_ns, .rank = rank };
    }

    pub fn at(s: Slab, comptime T: type, off: usize) *T {
        return @ptrCast(@alignCast(s.mem.ptr + off));
    }

    pub fn span(s: Slab, p: Span) []u8 {
        return s.mem[p.off..][0..p.len];
    }

    pub fn desc(s: Slab) *const Desc {
        return s.at(Desc, desc_off);
    }

    /// The host's flag store: everything written before it is seen by who sees the flag.
    pub fn raise(s: Slab, flag: usize, epoch: u32) void {
        @atomicStore(u32, s.at(u32, flag), epoch, .release);
    }

    pub fn isUp(s: Slab, flag: usize, epoch: u32) bool {
        return reached(@atomicLoad(u32, s.at(u32, flag), .acquire), epoch);
    }

    /// Host thread, on each rank: the round's descriptor. Only when nothing of the round before runs any more: both
    /// GPUs' streams synchronized, Link.finish returned. The link's threads wait for desc.epoch as a flag; GPU work
    /// launched after this call sees all of it. d.epoch: the last round's + 1.
    pub fn publish(s: Slab, d: Desc) void {
        if (d.epoch % (1 << 30) == 0) s.setFlags(d.epoch -% 1);
        const to = s.at(Desc, desc_off);
        var x = d;
        x.epoch = to.epoch; // (the new epoch only with the release store)
        to.* = x;
        s.raise(desc_off, d.epoch);
    }

    /// Every flag at `epoch`, by the host, while nothing runs (publish; a test that starts near the wrap).
    pub fn setFlags(s: Slab, epoch: u32) void {
        for (std.enums.values(Flag)) |f| for (0..max_groups) |g| for (0..f.count()) |i| s.raise(flagAt(f, g, i), epoch);
    }

    /// The host's or a link thread's fault, in that writer's own line. The first one of a writer stays.
    /// `by` .link: from the sender and the receiver both; whichever is second loses (a host compare-and-swap).
    pub fn fail(s: Slab, by: By, f: Fault) void {
        const line = s.at(FaultLine, fault_off + (@as(usize, @backingInt(by)) - 1) * @sizeOf(FaultLine));
        if (@atomicLoad(u32, &line.why, .acquire) != 0) return;
        @atomicStore(u32, &line.epoch, s.desc().epoch, .monotonic);
        _ = @cmpxchgStrong(u32, &line.why, 0, @bitCast(f), .release, .monotonic);
    }

    /// Whether any writer gave up: the poll of every host wait.
    pub fn failed(s: Slab) bool {
        for (std.enums.values(By)) |b| if (s.fault(b) != null) return true;
        return false;
    }

    /// Writer `by`'s fault. Several can be set: a waiter that times out because another failed sets its own too.
    pub fn fault(s: Slab, by: By) ?Fault {
        const line = s.at(FaultLine, fault_off + (@as(usize, @backingInt(by)) - 1) * @sizeOf(FaultLine));
        const w = @atomicLoad(u32, &line.why, .acquire);
        return if (w == 0) null else @bitCast(w);
    }
};
