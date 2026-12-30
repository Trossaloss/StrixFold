//! Prompt chunks with the card in the engine: what Model holds (Model.card_fill; null with TF_DS_CARD_PREFILL off, and then
//! nothing of this runs) and what model.zig and lanes.zig call. A stub: W6 fills it in and sets fill_api.built.
const std = @import("std");
const api = @import("fill_api.zig");
const model = @import("../model.zig");
const Model = model.Model;

pub const Join = struct {
    side: api.Side,

    /// In Model.open after card_rounds.Join.open (m.card is there), on both ranks at once.
    pub fn open(m: *Model, o: *const model.Options) !*Join {
        _ = .{ m, o };
        return error.NotBuilt;
    }

    /// In Model.close before m.card's, the stream idle.
    pub fn close(j: *Join) void {
        _ = j;
    }

    /// Rank 0, for each chunk (Lanes.chunkBegin): whether it goes to the card; the frame's kind tells rank 1, which refuses a
    /// chunk that does not fit. plain: the prompt has no image rows and the pass is no cut-in.
    pub fn eligible(j: *const Join, start: usize, n: usize, replay: usize, plain: bool) bool {
        _ = j;
        return api.slab.fits(start, n, replay, plain);
    }

    /// In Model.fillChunk's place, with its arguments and its result: the whole chunk, layers 20 to 39 on HIP included.
    pub fn run(j: *Join, m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, pre_read: bool) !bool {
        _ = .{ j, m, seq, start, n, replay, pre_read };
        return error.NotBuilt;
    }

    /// Both ranks, before a pause's rounds (fill_pause): nothing of a chunk runs any more on the card, the link or this rank's
    /// stream. (run settles its own card and link at its end; this is for what a later version leaves running.)
    pub fn settle(j: *Join, m: *Model) !void {
        _ = .{ j, m };
    }

    /// Model.fillBegin (a new prompt, a resumed pass) and whatever else writes a slot's encoder rows on HIP.
    pub fn forget(j: *Join, slot: usize) void {
        api.state.forget(&j.side, slot);
    }
};
