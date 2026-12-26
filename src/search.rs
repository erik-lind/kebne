//! Search: iterative deepening, PVS alpha-beta, transposition table, quiescence.

use crate::board::*;
use crate::eval::{evaluate, insufficient_material};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const INF: i32 = 32_000;
pub const MATE: i32 = 31_000;
const MATE_BOUND: i32 = MATE - 1000;
pub const MAX_PLY: usize = 128;

// ---------- transposition table ----------

const EXACT: u8 = 1;
const LOWER: u8 = 2;
const UPPER: u8 = 3;

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    mv: Move,
    score: i16,
    depth: i8,
    flag: u8,
    eval: i16,
}

/// `eval` of an entry stored in check, where there is no static eval.
const NO_EVAL: i32 = i16::MIN as i32;

pub struct Tt {
    entries: Vec<Entry>,
}

impl Tt {
    pub fn new(mb: usize) -> Tt {
        let n = (mb.max(1) * 1024 * 1024) / std::mem::size_of::<Entry>();
        Tt { entries: vec![Entry::default(); n] }
    }
    pub fn clear(&mut self) {
        self.entries.iter_mut().for_each(|e| *e = Entry::default());
    }
    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        ((key as u128 * self.entries.len() as u128) >> 64) as usize
    }
    fn probe(&self, key: u64) -> Option<Entry> {
        let e = self.entries[self.index(key)];
        if e.key == key && e.flag != 0 { Some(e) } else { None }
    }
    fn store(&mut self, key: u64, mv: Move, score: i32, depth: i32, flag: u8, eval: i32) {
        let i = self.index(key);
        let e = &mut self.entries[i];
        // a quiescence result (depth 0) never replaces a real search of the same position
        if depth == 0 && e.key == key && e.depth > 0 {
            return;
        }
        // keep the old move if we have none for the same position
        let mv = if mv == Move::NONE && e.key == key { e.mv } else { mv };
        *e = Entry { key, mv, score: score as i16, depth: depth.clamp(-1, 127) as i8, flag, eval: eval as i16 };
    }
    pub fn hashfull(&self) -> usize {
        self.entries.iter().take(1000).filter(|e| e.flag != 0).count()
    }
}

fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND { s + ply as i32 } else if s < -MATE_BOUND { s - ply as i32 } else { s }
}
/// A stored search result says more than the static eval, where its bound allows: then use the result.
#[inline(always)]
fn sharpen(eval: i32, s: i32, flag: u8) -> i32 {
    if s.abs() < MATE_BOUND && (flag == EXACT || (flag == LOWER && s > eval) || (flag == UPPER && s < eval)) { s } else { eval }
}
fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND { s - ply as i32 } else if s < -MATE_BOUND { s + ply as i32 } else { s }
}

// ---------- limits ----------

#[derive(Default, Clone)]
pub struct Limits {
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: Option<u64>,
    pub movetime: Option<u64>,
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

// ---------- search ----------

const PIECE_VALUE: [i32; 6] = [100, 320, 330, 500, 950, 0];

// Correction history: per side to move and pawn structure (and each side's pieces), a running average of how far the
// search result was from the static eval; added to the static eval before pruning decisions.
const CORR_SIZE: usize = 16384;
const CORR_GRAIN: i32 = 256; // entries are in 1/256 centipawn
const CORR_MAX: i32 = 64 * CORR_GRAIN;
const PIECES_DIV: i32 = 2;

// Two history tables, and a quiet move's history is the mean of both. Table 1: piece x to, four times over: is the
// square it leaves, or goes to, attacked by an enemy pawn? Table 2: piece x to for each pawn structure (512 keys).
const HIST_PAWN: usize = 4 * 768; // where table 2 begins
const HIST_SIZE: usize = HIST_PAWN + 512 * 768;

/// What a node's history looks at besides the move: the squares enemy pawns attack, and the key of the pawns.
#[derive(Clone, Copy)]
struct HistCx {
    attacked: u64,
    pawns: usize,
}

impl HistCx {
    fn new(b: &Board) -> HistCx {
        let (them, pawns) = (b.side ^ 1, b.pieces[PAWN]);
        let (w, k) = ((pawns & b.colors[0]).wrapping_mul(0x9E37_79B9_7F4A_7C15), (pawns & b.colors[1]).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        HistCx {
            attacked: crate::eval::pawn_attacks(them, pawns & b.colors[them]),
            pawns: ((w ^ k).wrapping_mul(0x94D0_49BB_1331_11EB) >> 55) as usize, // top 9 bits: 0..512
        }
    }

    /// The move's place in each table.
    #[inline]
    fn slots(self, b: &Board, m: Move) -> [usize; 2] {
        let piece_to = b.mailbox[m.from()] as usize * 64 + m.to();
        let near = (self.attacked >> m.from() & 1) as usize + 2 * (self.attacked >> m.to() & 1) as usize;
        [near * 768 + piece_to, HIST_PAWN + self.pawns * 768 + piece_to]
    }
}

/// Three indexes into the correction history: both colours' pawns, White's pieces, Black's pieces.
fn corr_index(b: &Board) -> [usize; 3] {
    let mix = |types: std::ops::Range<usize>, colors: std::ops::Range<usize>| {
        let mut h = 0u64;
        for c in colors {
            for t in types.clone() {
                h = (h ^ (b.pieces[t] & b.colors[c])).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                h ^= h >> 29;
            }
        }
        (h.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 50) as usize // top 14 bits: 0..CORR_SIZE
    };
    [mix(PAWN..PAWN + 1, 0..2), mix(PAWN + 1..6, 0..1), mix(PAWN + 1..6, 1..2)]
}

pub struct Searcher {
    pub tt: Tt,
    pub stop: Arc<AtomicBool>,
    pub silent: bool,
    nodes: u64,
    stopped: bool,
    start: Instant,
    soft: Duration,
    hard: Duration,
    node_limit: u64,
    killers: [[Move; 2]; MAX_PLY],
    history: Vec<i16>,
    corr: Box<[[[i32; CORR_SIZE]; 3]; 2]>,
    /// Static eval at each ply of the current line (-INF when in check).
    evals: [i32; MAX_PLY],
    pv: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    lmr: Box<[[i32; 64]; 64]>,
    sel_depth: usize,
    completed_depth: i32,
}

impl Searcher {
    pub fn new(hash_mb: usize, stop: Arc<AtomicBool>) -> Searcher {
        let mut lmr = Box::new([[0i32; 64]; 64]);
        for d in 1..64 {
            for m in 1..64 {
                lmr[d][m] = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.25) as i32;
            }
        }
        Searcher {
            tt: Tt::new(hash_mb),
            stop,
            silent: false,
            nodes: 0,
            stopped: false,
            start: Instant::now(),
            soft: Duration::MAX,
            hard: Duration::MAX,
            node_limit: u64::MAX,
            killers: [[Move::NONE; 2]; MAX_PLY],
            history: vec![0; HIST_SIZE],
            corr: Box::new([[[0; CORR_SIZE]; 3]; 2]),
            evals: [-INF; MAX_PLY],
            pv: Box::new([[Move::NONE; MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY],
            lmr,
            sel_depth: 0,
            completed_depth: 0,
        }
    }

    pub fn new_game(&mut self) {
        self.tt.clear();
        self.history.fill(0);
        *self.corr = [[[0; CORR_SIZE]; 3]; 2];
        self.killers = [[Move::NONE; 2]; MAX_PLY];
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    fn set_time(&mut self, b: &Board, l: &Limits) {
        self.soft = Duration::MAX;
        self.hard = Duration::MAX;
        self.node_limit = l.nodes.unwrap_or(u64::MAX);
        if l.infinite {
            return;
        }
        if let Some(mt) = l.movetime {
            let t = Duration::from_millis(mt.saturating_sub(15).max(1));
            self.soft = t;
            self.hard = t;
            return;
        }
        let (time, inc) = if b.side == WHITE { (l.wtime, l.winc) } else { (l.btime, l.binc) };
        if let Some(time) = time {
            let overhead = 30u64;
            let left = time.saturating_sub(overhead).max(1);
            let soft = match l.movestogo {
                Some(mtg) => left / (mtg + 1).max(1) + inc * 3 / 4,
                None => left / 25 + inc * 3 / 4,
            };
            let soft = soft.min(left / 2).max(1);
            let hard = (soft * 4).min(left * 2 / 5).max(soft);
            self.soft = Duration::from_millis(soft);
            self.hard = Duration::from_millis(hard);
        }
    }

    #[inline]
    fn check_stop(&mut self) {
        if self.stop.load(Ordering::Relaxed) {
            self.stopped = true;
        }
        // limits apply only once depth 1 is done, so we always have a searched move
        if self.completed_depth >= 1 && (self.nodes >= self.node_limit || self.start.elapsed() >= self.hard) {
            self.stopped = true;
        }
    }

    /// Iterative deepening. Returns (best move, score).
    pub fn go(&mut self, b: &mut Board, l: &Limits) -> (Move, i32) {
        self.start = Instant::now();
        self.nodes = 0;
        self.stopped = false;
        self.completed_depth = 0;
        self.set_time(b, l);
        b.clear_history();
        for k in self.killers.iter_mut() {
            *k = [Move::NONE; 2];
        }
        for h in self.history.iter_mut() {
            *h /= 2;
        }
        let legal = b.legal_moves();
        let mut best = legal.first().copied().unwrap_or(Move::NONE);
        let mut best_score = 0;
        if legal.len() <= 1 && l.depth.is_none() && !l.infinite {
            // one reply: still search briefly for a score, but do not spend time
            self.soft = self.soft.min(Duration::from_millis(10));
        }
        let max_depth = l.depth.unwrap_or(MAX_PLY as i32 - 1).min(MAX_PLY as i32 - 1);
        let mut score = 0;
        // soft-time scaling: spend less when the best move is stable, more when it
        // keeps changing or the score falls
        let mut stability = 0usize;
        let mut prev_best = Move::NONE;
        let mut prev_score = 0;
        for depth in 1..=max_depth {
            self.sel_depth = 0;
            let mut delta = 25;
            let (mut alpha, mut beta) = if depth >= 5 { (score - delta, score + delta) } else { (-INF, INF) };
            loop {
                score = self.negamax(b, depth, alpha, beta, 0, true);
                if self.stopped {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (score - delta).max(-INF);
                } else if score >= beta {
                    beta = (score + delta).min(INF);
                } else {
                    break;
                }
                delta += delta / 2;
            }
            if self.stopped && depth > 1 {
                break;
            }
            if self.pv_len[0] > 0 {
                best = self.pv[0][0];
                best_score = score;
            }
            self.completed_depth = depth;
            if !self.silent {
                self.report(depth, score);
            }
            if best == prev_best {
                stability = (stability + 1).min(6);
            } else {
                stability = 0;
            }
            let stab_factor = [1.6, 1.3, 1.1, 1.0, 0.9, 0.8, 0.75][stability];
            let drop = if depth > 1 { (prev_score - best_score).clamp(0, 100) } else { 0 };
            let score_factor = 1.0 + drop as f32 / 200.0; // up to 1.5x after a 100 cp drop
            prev_best = best;
            prev_score = best_score;
            // compare in f64: soft is Duration::MAX without a time limit, and scaling that
            // Duration by more than 1 panics
            let limit = self.soft.as_secs_f64() * 0.6 * stab_factor as f64 * score_factor as f64;
            if self.stopped || self.start.elapsed().as_secs_f64() >= limit {
                break;
            }
            if score.abs() > MATE_BOUND && l.depth.is_none() && !l.infinite {
                // iterative deepening finds the shortest mate first; a few plies past
                // its length there is nothing more to learn
                let mate_plies = MATE - score.abs();
                if depth > mate_plies + 4 {
                    break;
                }
            }
        }
        (best, best_score)
    }

    fn report(&self, depth: i32, score: i32) {
        let ms = self.start.elapsed().as_millis().max(1);
        let sc = if score > MATE_BOUND {
            format!("mate {}", (MATE - score + 1) / 2)
        } else if score < -MATE_BOUND {
            format!("mate -{}", (MATE + score) / 2)
        } else {
            format!("cp {score}")
        };
        let pv: Vec<String> = self.pv[0][..self.pv_len[0]].iter().map(|m| m.uci()).collect();
        println!(
            "info depth {depth} seldepth {} score {sc} nodes {} nps {} hashfull {} time {ms} pv {}",
            self.sel_depth,
            self.nodes,
            self.nodes as u128 * 1000 / ms,
            self.tt.hashfull(),
            pv.join(" ")
        );
    }

    fn score_moves(&self, b: &Board, list: &MoveList, scores: &mut [i32; 256], tt_move: Move, ply: usize) {
        let cx = HistCx::new(b);
        for i in 0..list.len {
            let m = list.moves[i];
            scores[i] = if m == tt_move {
                1_000_000
            } else if m.is_capture() {
                let victim = if m.flags() == EP { PAWN } else { b.mailbox[m.to()] as usize % 6 };
                let attacker = b.mailbox[m.from()] as usize % 6;
                let promo = if m.is_promo() { PIECE_VALUE[m.promo_piece()] } else { 0 };
                let mvv_lva = 10 * PIECE_VALUE[victim] - attacker as i32 + promo;
                // losing captures go after the quiet moves
                if b.see_ge(m, 0) { 100_000 + mvv_lva } else { -60_000 + mvv_lva }
            } else if m.is_promo() {
                if m.promo_piece() == QUEEN { 95_000 } else { -100_000 }
            } else if m == self.killers[ply][0] {
                90_000
            } else if m == self.killers[ply][1] {
                89_000
            } else {
                self.hist(cx.slots(b, m))
            };
        }
    }

    #[inline]
    fn pick(list: &mut MoveList, scores: &mut [i32; 256], i: usize) -> Move {
        let mut best = i;
        for j in i + 1..list.len {
            if scores[j] > scores[best] {
                best = j;
            }
        }
        list.moves.swap(i, best);
        scores.swap(i, best);
        list.moves[i]
    }

    #[inline]
    fn hist(&self, [a, b]: [usize; 2]) -> i32 {
        (self.history[a] as i32 + self.history[b] as i32) / 2
    }

    fn update_history(&mut self, slots: [usize; 2], bonus: i32) {
        for i in slots {
            let h = &mut self.history[i];
            *h += (bonus - *h as i32 * bonus.abs() / 16_384) as i16; // stays within +-16384
        }
    }

    /// A raw static eval with the correction history applied (kept out of the mate range).
    fn corrected(&self, b: &Board, raw: i32) -> i32 {
        let (t, i) = (&self.corr[b.side], corr_index(b));
        let c = t[0][i[0]] + (t[1][i[1]] + t[2][i[2]]) / PIECES_DIV;
        (raw + c / CORR_GRAIN).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Move the corrections for these pawns and pieces towards `diff` (search result minus the
    /// corrected static eval), with more weight for deeper searches.
    fn update_corr(&mut self, b: &Board, depth: i32, diff: i32) {
        let w = (depth + 1).min(16);
        for (table, i) in self.corr[b.side].iter_mut().zip(corr_index(b)) {
            table[i] = ((table[i] * (256 - w) + diff * CORR_GRAIN * w) / 256).clamp(-CORR_MAX, CORR_MAX);
        }
    }

    fn negamax(&mut self, b: &mut Board, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, do_null: bool) -> i32 {
        self.pv_len[ply] = 0;
        if self.nodes & 2047 == 0 {
            self.check_stop();
        }
        if self.stopped {
            return 0;
        }
        self.nodes += 1;
        self.sel_depth = self.sel_depth.max(ply);
        let pv_node = beta - alpha > 1;
        if ply > 0 {
            if b.halfmove >= 100 || b.is_repetition() || insufficient_material(b) {
                return 0;
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(b);
        }
        let in_check = b.in_check();
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(b, alpha, beta, ply);
        }

        let (mut tt_move, mut raw) = (Move::NONE, NO_EVAL);
        if let Some(e) = self.tt.probe(b.hash) {
            tt_move = e.mv;
            raw = e.eval as i32;
            if !pv_node && e.depth as i32 >= depth {
                let s = score_from_tt(e.score as i32, ply);
                if e.flag == EXACT || (e.flag == LOWER && s >= beta) || (e.flag == UPPER && s <= alpha) {
                    return s;
                }
            }
        }

        if raw == NO_EVAL && !in_check {
            raw = evaluate(b);
        }
        let static_eval = if in_check { -INF } else { self.corrected(b, raw) };
        self.evals[ply] = static_eval;
        // improving: our position got better since our last move (2 plies ago)
        let improving = !in_check && ply >= 2 && (self.evals[ply - 2] == -INF || static_eval > self.evals[ply - 2]);
        if !pv_node && !in_check && beta.abs() < MATE_BOUND {
            // reverse futility pruning
            if depth <= 6 && static_eval - 80 * (depth - improving as i32) >= beta {
                return static_eval;
            }
            // null move pruning
            if do_null && depth >= 3 && static_eval >= beta && b.has_non_pawn_material() {
                let r = 3 + depth / 4 + ((static_eval - beta) / 200).min(3);
                b.make_null();
                let s = -self.negamax(b, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                b.unmake_null();
                if self.stopped {
                    return 0;
                }
                if s >= beta {
                    return if s > MATE_BOUND { beta } else { s };
                }
            }
        }
        // internal iterative reduction: no hash move, likely a new area of the tree
        if tt_move == Move::NONE && depth >= 4 {
            depth -= 1;
        }

        let mut list = MoveList::new();
        b.generate(&mut list, false);
        let mut scores = [0i32; 256];
        self.score_moves(b, &list, &mut scores, tt_move, ply);
        let cx = HistCx::new(b);

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move::NONE;
        let mut legal = 0;
        let mut quiets = [Move::NONE; 64];
        let mut n_quiets = 0;
        for i in 0..list.len {
            let m = Self::pick(&mut list, &mut scores, i);
            let quiet = !m.is_capture() && !m.is_promo();
            if !pv_node && !in_check && quiet && best > -MATE_BOUND {
                // late move pruning: at low depth, skip late quiet moves
                if depth <= 3 && legal as i32 >= (4 + 3 * depth * depth) / (2 - improving as i32) {
                    continue;
                }
                // futility pruning: a quiet move can't lift a hopeless static eval above alpha
                if depth <= 6 && legal >= 1 && static_eval + 100 + 90 * depth <= alpha {
                    continue;
                }
            }
            // SEE pruning: at low depth, skip moves that lose too much material on their square
            // (winning captures and killers, scored 89_000 and up, need no look)
            if !pv_node && !in_check && legal >= 1 && depth <= 8 && best > -MATE_BOUND && scores[i] < 89_000 {
                let limit = if quiet { -60 * depth } else { -20 * depth * depth };
                if !b.see_ge(m, limit) {
                    continue;
                }
            }
            let slots = cx.slots(b, m);
            if !b.make(m) {
                continue;
            }
            legal += 1;
            let gives_check = b.in_check();
            let new_depth = depth - 1;
            let mut score;
            if legal == 1 {
                score = -self.negamax(b, new_depth, -beta, -alpha, ply + 1, true);
            } else {
                let mut r = 0;
                if depth >= 3 && quiet && !in_check && !gives_check && legal > 2 {
                    r = self.lmr[(depth as usize).min(63)][legal.min(63)];
                    if pv_node {
                        r -= 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    if m == self.killers[ply][0] || m == self.killers[ply][1] {
                        r -= 1;
                    }
                    r -= self.hist(slots) / 8_000;
                    r = r.clamp(0, new_depth - 1);
                }
                score = -self.negamax(b, new_depth - r, -alpha - 1, -alpha, ply + 1, true);
                if score > alpha && r > 0 {
                    score = -self.negamax(b, new_depth, -alpha - 1, -alpha, ply + 1, true);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(b, new_depth, -beta, -alpha, ply + 1, true);
                }
            }
            b.unmake();
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    self.pv[ply][0] = m;
                    let n = self.pv_len[ply + 1];
                    for k in 0..n {
                        self.pv[ply][k + 1] = self.pv[ply + 1][k];
                    }
                    self.pv_len[ply] = n + 1;
                    if score >= beta {
                        if quiet {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            let bonus = (16 * depth * depth + 128 * depth).min(2000);
                            self.update_history(slots, bonus);
                            for &q in &quiets[..n_quiets] {
                                self.update_history(cx.slots(b, q), -bonus);
                            }
                        }
                        break;
                    }
                }
            }
            if quiet && n_quiets < 64 {
                quiets[n_quiets] = m;
                n_quiets += 1;
            }
        }
        if legal == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let flag = if best >= beta { LOWER } else if best > orig_alpha { EXACT } else { UPPER };
        // learn how far off the static eval was: only from quiet (or no) best moves, outside mate
        // scores, and only when the bound says which side of the static eval the result lies on
        if !in_check
            && (best_move == Move::NONE || (!best_move.is_capture() && !best_move.is_promo()))
            && best.abs() < MATE_BOUND
            && !(flag == LOWER && best <= static_eval)
            && !(flag == UPPER && best >= static_eval)
        {
            self.update_corr(b, depth, best - static_eval);
        }
        self.tt.store(b.hash, best_move, score_to_tt(best, ply), depth, flag, raw);
        best
    }

    /// Quiescence score of a position (for the tuner's quietness filter).
    pub fn quiescence(&mut self, b: &mut Board) -> i32 {
        self.stopped = false;
        self.completed_depth = 1;
        self.node_limit = u64::MAX;
        self.hard = Duration::MAX;
        self.qsearch(b, -INF, INF, 0)
    }

    fn qsearch(&mut self, b: &mut Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.pv_len[ply] = 0;
        if self.nodes & 2047 == 0 {
            self.check_stop();
        }
        if self.stopped {
            return 0;
        }
        self.nodes += 1;
        self.sel_depth = self.sel_depth.max(ply);
        // any stored result is at least as deep as this one
        let (mut tt_move, mut raw) = (Move::NONE, NO_EVAL);
        let hit = self.tt.probe(b.hash);
        if let Some(e) = hit {
            tt_move = e.mv;
            raw = e.eval as i32;
            let s = score_from_tt(e.score as i32, ply);
            if beta - alpha == 1 && (e.flag == EXACT || (e.flag == LOWER && s >= beta) || (e.flag == UPPER && s <= alpha)) {
                return s;
            }
        }
        if raw == NO_EVAL {
            raw = evaluate(b);
        }
        let mut stand = self.corrected(b, raw);
        if let Some(e) = hit {
            stand = sharpen(stand, score_from_tt(e.score as i32, ply), e.flag);
        }
        if ply >= MAX_PLY - 1 || stand >= beta {
            return stand;
        }
        let orig_alpha = alpha;
        if stand > alpha {
            alpha = stand;
        }
        let mut list = MoveList::new();
        b.generate(&mut list, true);
        let mut scores = [0i32; 256];
        self.score_moves(b, &list, &mut scores, tt_move, ply);
        let mut best = stand;
        let mut best_move = Move::NONE;
        for i in 0..list.len {
            let m = Self::pick(&mut list, &mut scores, i);
            // delta pruning: even winning the piece cannot raise alpha
            if !m.is_promo() {
                let victim = if m.flags() == EP { PAWN } else { b.mailbox[m.to()] as usize % 6 };
                if stand + PIECE_VALUE[victim] + 200 < alpha {
                    continue;
                }
            }
            // losing captures cannot help a side that is already at or above alpha
            if scores[i] < 0 {
                continue;
            }
            if !b.make(m) {
                continue;
            }
            let score = -self.qsearch(b, -beta, -alpha, ply + 1);
            b.unmake();
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        let flag = if best >= beta { LOWER } else if best > orig_alpha { EXACT } else { UPPER };
        self.tt.store(b.hash, best_move, score_to_tt(best, ply), 0, flag, raw);
        best
    }
}
