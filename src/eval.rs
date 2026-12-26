//! Evaluation: a linear function of features, tapered between middle game and end game.
//!
//! `evaluate_with` walks the position and reports (parameter index, signed count) to an
//! accumulator. The search uses `Scorer` (adds weights directly); tuning uses a trace.
//! Weights are [mg, eg] pairs in centipawns, from White's point of view.

use crate::attacks::{self, FILE_A, FILE_H};
use crate::board::*;
use std::sync::OnceLock;

pub const MAT: usize = 0; // 6 (king unused)
pub const PST: usize = MAT + 6; // 6 * 64, white's view (black mirrored)
/// Mobility tables, indexed by the number of safe squares a piece attacks.
pub const MOB_LEN: [usize; 4] = [9, 14, 15, 28]; // knight, bishop, rook, queen
pub const MOB: [usize; 4] = [PST + 384, PST + 384 + 9, PST + 384 + 23, PST + 384 + 38];
pub const BISHOP_PAIR: usize = PST + 384 + 66;
pub const PASSED: usize = BISHOP_PAIR + 1; // 8, by relative rank
pub const DOUBLED: usize = PASSED + 8;
pub const ISOLATED: usize = DOUBLED + 1;
pub const ROOK_OPEN: usize = ISOLATED + 1;
pub const ROOK_SEMI: usize = ROOK_OPEN + 1;
pub const KING_SHIELD: usize = ROOK_SEMI + 1;
pub const KING_ATT: usize = KING_SHIELD + 1; // 4: squares of the enemy king zone attacked, per piece type
pub const TEMPO: usize = KING_ATT + 4;
pub const SUPPORTED: usize = TEMPO + 1; // pawn defended by a pawn
pub const PHALANX: usize = SUPPORTED + 1; // pawn with a pawn beside it
pub const PAWN_THREAT: usize = PHALANX + 1; // piece attacked by an enemy pawn
pub const N_PARAMS: usize = PAWN_THREAT + 1;

pub const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub const PHASE_MAX: i32 = 24;

pub trait Acc {
    fn add(&mut self, idx: usize, n: i32);
}

pub struct Scorer<'a> {
    w: &'a [[i32; 2]],
    pub mg: i32,
    pub eg: i32,
}

impl Acc for Scorer<'_> {
    #[inline(always)]
    fn add(&mut self, idx: usize, n: i32) {
        self.mg += self.w[idx][0] * n;
        self.eg += self.w[idx][1] * n;
    }
}

static WEIGHTS: OnceLock<Vec<[i32; 2]>> = OnceLock::new();

pub fn weights() -> &'static [[i32; 2]] {
    WEIGHTS.get_or_init(|| {
        if crate::tuned::TUNED.len() == N_PARAMS { crate::tuned::TUNED.to_vec() } else { default_weights() }
    })
}

/// Hand-set starting values (to be tuned).
pub fn default_weights() -> Vec<[i32; 2]> {
    let mut w = vec![[0, 0]; N_PARAMS];
    let mat = [[80, 100], [320, 300], [330, 310], [470, 520], [950, 960], [0, 0]];
    w[MAT..MAT + 6].copy_from_slice(&mat);
    for sq in 0..64 {
        let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
        // 0 in the four centre squares, 6 in the corners
        let cd = ((2 * f - 7).abs() + (2 * r - 7).abs()) / 2 - 1;
        let centre_file = if f == 3 || f == 4 { 1 } else { 0 };
        let pawn_mg = [0, 0, 2, 6, 14, 26, 45, 0][r as usize] + centre_file * if r == 3 || r == 4 { 12 } else { 0 };
        let pawn_eg = [0, 0, 4, 10, 22, 40, 70, 0][r as usize];
        w[PST + PAWN * 64 + sq] = [pawn_mg, pawn_eg];
        w[PST + KNIGHT * 64 + sq] = [20 - 8 * cd, 15 - 6 * cd];
        w[PST + BISHOP * 64 + sq] = [10 - 4 * cd, 8 - 3 * cd];
        w[PST + ROOK * 64 + sq] = [if r == 6 { 15 } else { 0 } + centre_file * 5, if r == 6 { 10 } else { 0 }];
        w[PST + QUEEN * 64 + sq] = [4 - 2 * cd, 12 - 4 * cd];
        let king_mg = match r {
            0 => [20, 30, 10, 0, 0, 10, 30, 20][f as usize],
            1 => [10, 10, -5, -10, -10, -5, 10, 10][f as usize],
            _ => -20 * r,
        };
        w[PST + KING * 64 + sq] = [king_mg, 30 - 10 * cd];
    }
    let per_sq = [[4, 4], [5, 5], [2, 4], [1, 2]];
    let typical = [4, 6, 7, 13];
    for p in 0..4 {
        for n in 0..MOB_LEN[p] {
            let d = n as i32 - typical[p];
            w[MOB[p] + n] = [per_sq[p][0] * d, per_sq[p][1] * d];
        }
    }
    w[BISHOP_PAIR] = [30, 50];
    let pmg = [0, 5, 5, 10, 20, 35, 60, 0];
    let peg = [0, 10, 15, 25, 45, 75, 120, 0];
    for i in 0..8 {
        w[PASSED + i] = [pmg[i], peg[i]];
    }
    w[DOUBLED] = [-10, -20];
    w[ISOLATED] = [-10, -15];
    w[ROOK_OPEN] = [25, 10];
    w[ROOK_SEMI] = [12, 8];
    w[KING_SHIELD] = [12, 0];
    w[KING_ATT] = [8, 1];
    w[KING_ATT + 1] = [6, 1];
    w[KING_ATT + 2] = [8, 1];
    w[KING_ATT + 3] = [10, 2];
    w[TEMPO] = [15, 5];
    w[SUPPORTED] = [8, 6];
    w[PHALANX] = [5, 4];
    w[PAWN_THREAT] = [-30, -20];
    w
}

struct Masks {
    file: [u64; 8],
    adjacent: [u64; 8],
    /// passed[color][sq]: squares in front on the same and adjacent files.
    passed: [[u64; 64]; 2],
    /// shield[color][sq]: the two ranks in front of a king on sq, three files wide.
    shield: [[u64; 64]; 2],
}

static MASKS: OnceLock<Masks> = OnceLock::new();

fn masks() -> &'static Masks {
    MASKS.get_or_init(|| {
        let mut m = Masks { file: [0; 8], adjacent: [0; 8], passed: [[0; 64]; 2], shield: [[0; 64]; 2] };
        for f in 0..8 {
            m.file[f] = FILE_A << f;
        }
        for f in 0..8 {
            if f > 0 {
                m.adjacent[f] |= m.file[f - 1];
            }
            if f < 7 {
                m.adjacent[f] |= m.file[f + 1];
            }
        }
        for sq in 0..64 {
            let (r, f) = (sq / 8, sq % 8);
            let span = m.file[f] | m.adjacent[f];
            let above: u64 = if r == 7 { 0 } else { !0u64 << ((r + 1) * 8) };
            let below: u64 = if r == 0 { 0 } else { !0u64 >> ((8 - r) * 8) };
            m.passed[WHITE][sq] = span & above;
            m.passed[BLACK][sq] = span & below;
            let rows_w: u64 = if r <= 5 { 0xffffu64 << ((r + 1) * 8) } else if r == 6 { 0xffu64 << 56 } else { 0 };
            let rows_b: u64 = if r >= 2 { 0xffffu64 << ((r - 2) * 8) } else if r == 1 { 0xff } else { 0 };
            m.shield[WHITE][sq] = span & rows_w;
            m.shield[BLACK][sq] = span & rows_b;
        }
        m
    })
}

#[inline]
pub(crate) fn pawn_attacks(color: usize, pawns: u64) -> u64 {
    if color == WHITE {
        ((pawns << 7) & !FILE_H) | ((pawns << 9) & !FILE_A)
    } else {
        ((pawns >> 9) & !FILE_H) | ((pawns >> 7) & !FILE_A)
    }
}

pub fn phase(b: &Board) -> i32 {
    let mut p = 0;
    for pt in KNIGHT..=QUEEN {
        p += PHASE_INC[pt] * b.pieces[pt].count_ones() as i32;
    }
    p.min(PHASE_MAX)
}

pub fn evaluate_with<A: Acc>(b: &Board, acc: &mut A) {
    let m = masks();
    let occ = b.occ();
    for color in [WHITE, BLACK] {
        let sign = if color == WHITE { 1 } else { -1 };
        let flip = if color == WHITE { 0 } else { 56 };
        let own = b.colors[color];
        let own_pawns = b.bb(color, PAWN);
        let enemy_pawns = b.bb(color ^ 1, PAWN);
        let enemy_pawn_att = pawn_attacks(color ^ 1, enemy_pawns);
        let unsafe_sq = enemy_pawn_att | own;
        let eksq = b.king_sq(color ^ 1);
        let king_zone = attacks::king(eksq) | (1u64 << eksq);
        for pt in PAWN..=KING {
            let mut bb = b.bb(color, pt);
            while bb != 0 {
                let sq = pop(&mut bb);
                let rel = sq ^ flip;
                if pt != KING {
                    acc.add(MAT + pt, sign);
                }
                acc.add(PST + pt * 64 + rel, sign);
                let f = sq % 8;
                match pt {
                    PAWN => {
                        if m.passed[color][sq] & enemy_pawns == 0 && m.passed[color][sq] & m.file[f] & own_pawns == 0 {
                            acc.add(PASSED + rel / 8, sign);
                        }
                        if m.adjacent[f] & own_pawns == 0 {
                            acc.add(ISOLATED, sign);
                        }
                    }
                    KNIGHT | BISHOP | ROOK | QUEEN => {
                        let att = match pt {
                            KNIGHT => attacks::knight(sq),
                            BISHOP => attacks::bishop(sq, occ),
                            ROOK => attacks::rook(sq, occ),
                            _ => attacks::queen(sq, occ),
                        };
                        acc.add(MOB[pt - 1] + (att & !unsafe_sq).count_ones() as usize, sign);
                        acc.add(KING_ATT + pt - 1, sign * (att & king_zone).count_ones() as i32);
                        if pt == ROOK && m.file[f] & own_pawns == 0 {
                            acc.add(if m.file[f] & enemy_pawns == 0 { ROOK_OPEN } else { ROOK_SEMI }, sign);
                        }
                    }
                    _ => {
                        acc.add(KING_SHIELD, sign * (m.shield[color][sq] & own_pawns).count_ones() as i32);
                    }
                }
            }
        }
        for f in 0..8 {
            let n = (own_pawns & m.file[f]).count_ones() as i32;
            if n > 1 {
                acc.add(DOUBLED, sign * (n - 1));
            }
        }
        if b.bb(color, BISHOP).count_ones() >= 2 {
            acc.add(BISHOP_PAIR, sign);
        }
        acc.add(SUPPORTED, sign * (own_pawns & pawn_attacks(color, own_pawns)).count_ones() as i32);
        let beside = ((own_pawns << 1) & !FILE_A) | ((own_pawns >> 1) & !FILE_H);
        acc.add(PHALANX, sign * (own_pawns & beside).count_ones() as i32);
        let pieces = own & !b.pieces[PAWN] & !b.pieces[KING];
        acc.add(PAWN_THREAT, sign * (pieces & enemy_pawn_att).count_ones() as i32);
    }
    acc.add(TEMPO, if b.side == WHITE { 1 } else { -1 });
}

/// Static evaluation from the side to move's point of view, in centipawns.
pub fn evaluate(b: &Board) -> i32 {
    if let Some(net) = crate::nnue::net() {
        // keep a net's output out of the mate-score range the search reserves (> 30000)
        return net.evaluate(b).clamp(-20_000, 20_000);
    }
    let mut s = Scorer { w: weights(), mg: 0, eg: 0 };
    evaluate_with(b, &mut s);
    let ph = phase(b);
    let mut score = (s.mg * ph + s.eg * (PHASE_MAX - ph)) / PHASE_MAX;
    score = score * scale(b, score) / 64;
    if b.side == WHITE { score } else { -score }
}

/// Endgame scaling (out of 64): a side without pawns and only a small material
/// edge can rarely win.
fn scale(b: &Board, score: i32) -> i32 {
    let strong = if score > 0 { WHITE } else { BLACK };
    if b.bb(strong, PAWN) != 0 {
        return 64;
    }
    let value = |c: usize| {
        b.bb(c, KNIGHT).count_ones() as i32 * 3
            + b.bb(c, BISHOP).count_ones() as i32 * 3
            + b.bb(c, ROOK).count_ones() as i32 * 5
            + b.bb(c, QUEEN).count_ones() as i32 * 9
    };
    let diff = value(strong) - value(strong ^ 1);
    if diff <= 0 {
        16
    } else if diff <= 3 {
        8 // e.g. K+N v K, K+B v K, K+R v K+B
    } else {
        64
    }
}

/// Positions where neither side can mate.
pub fn insufficient_material(b: &Board) -> bool {
    if b.pieces[PAWN] | b.pieces[ROOK] | b.pieces[QUEEN] != 0 {
        return false;
    }
    let minors = (b.pieces[KNIGHT] | b.pieces[BISHOP]).count_ones();
    minors <= 1
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn symmetric() {
        for fen in [
            STARTPOS,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let b = Board::from_fen(fen).unwrap();
            let m = Board::from_fen(&mirror(fen)).unwrap();
            assert_eq!(evaluate(&b), evaluate(&m), "{fen}");
        }
    }

    /// Colour-flipped FEN (ranks reversed, case swapped, side swapped).
    fn mirror(fen: &str) -> String {
        let p: Vec<&str> = fen.split(' ').collect();
        let board: Vec<String> = p[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
            .collect();
        let side = if p[1] == "w" { "b" } else { "w" };
        let castle: String = if p[2] == "-" {
            "-".into()
        } else {
            let mut v: Vec<char> = p[2].chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect();
            v.sort_by_key(|c| "KQkq".find(*c));
            v.into_iter().collect()
        };
        format!("{} {} {} - 0 1", board.join("/"), side, castle)
    }
}
