//! Board representation, make/unmake, FEN, move generation.

use crate::attacks::{self, FILE_A, FILE_H, RANK_1, RANK_3, RANK_6, RANK_8};
use std::sync::OnceLock;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
/// Mailbox codes: color * 6 + piece type; EMPTY otherwise.
pub const EMPTY: u8 = 12;
pub const NO_SQ: u8 = 64;

// ---------- moves ----------

/// from (6 bits) | to (6 bits) << 6 | flags (4 bits) << 12
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

pub const QUIET: u16 = 0;
pub const DOUBLE: u16 = 1;
pub const KCASTLE: u16 = 2;
pub const QCASTLE: u16 = 3;
pub const CAPTURE: u16 = 4;
pub const EP: u16 = 5;
pub const PROMO: u16 = 8; // + 0..3 for N, B, R, Q; + 4 if capture

impl Move {
    pub const NONE: Move = Move(0);
    #[inline(always)]
    pub fn new(from: usize, to: usize, flags: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flags << 12)
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        (self.0 >> 6 & 63) as usize
    }
    #[inline(always)]
    pub fn flags(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.flags() & CAPTURE != 0
    }
    #[inline(always)]
    pub fn is_promo(self) -> bool {
        self.flags() & PROMO != 0
    }
    /// Piece type promoted to (KNIGHT..QUEEN); only valid if is_promo().
    #[inline(always)]
    pub fn promo_piece(self) -> usize {
        (self.flags() & 3) as usize + 1
    }
    pub fn uci(self) -> String {
        if self == Move::NONE {
            return "0000".into();
        }
        let mut s = format!("{}{}", sq_name(self.from()), sq_name(self.to()));
        if self.is_promo() {
            s.push(b"nbrq"[self.promo_piece() - 1] as char);
        }
        s
    }
}

pub fn sq_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq % 8) as u8) as char, sq / 8 + 1)
}

pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveList {
    pub fn new() -> MoveList {
        MoveList { moves: [Move::NONE; 256], len: 0 }
    }
    #[inline(always)]
    fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
    pub fn iter(&self) -> impl Iterator<Item = &Move> {
        self.moves[..self.len].iter()
    }
}

// ---------- zobrist ----------

pub struct Zobrist {
    pub piece: [[u64; 64]; 12],
    pub side: u64,
    pub castle: [u64; 16],
    pub ep: [u64; 8],
}

static ZOBRIST: OnceLock<Zobrist> = OnceLock::new();

#[inline(always)]
pub fn zobrist() -> &'static Zobrist {
    ZOBRIST.get_or_init(|| {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut z = Zobrist { piece: [[0; 64]; 12], side: 0, castle: [0; 16], ep: [0; 8] };
        for p in 0..12 {
            for sq in 0..64 {
                z.piece[p][sq] = next();
            }
        }
        z.side = next();
        for c in 0..16 {
            z.castle[c] = next();
        }
        for f in 0..8 {
            z.ep[f] = next();
        }
        z
    })
}

// ---------- board ----------

#[derive(Clone, Copy)]
struct Undo {
    mv: Move,
    captured: u8,
    castling: u8,
    ep: u8,
    halfmove: u16,
    hash: u64,
}

/// Castling rights: 1 = white king side, 2 = white queen side, 4 = black king side, 8 = black queen side.
const fn castle_masks() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !2;
    m[4] = 15 & !3;
    m[7] = 15 & !1;
    m[56] = 15 & !8;
    m[60] = 15 & !12;
    m[63] = 15 & !4;
    m
}
const CASTLE_MASK: [u8; 64] = castle_masks();

#[derive(Clone)]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [u8; 64],
    pub side: usize,
    pub castling: u8,
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    history: Vec<Undo>,
    /// NNUE accumulator stack, one entry of 2 * nn_h values (white view, black view)
    /// per ply; nn_h == 0 when no net is in use.
    pub(crate) nn: Vec<i16>,
    pub(crate) nn_h: usize,
}

pub const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Board {
    pub fn startpos() -> Board {
        Board::from_fen(STARTPOS).unwrap()
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let mut b = Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [EMPTY; 64],
            side: WHITE,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            history: Vec::with_capacity(512),
            nn: Vec::new(),
            nn_h: 0,
        };
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("bad fen: {fen}"));
        }
        let (mut r, mut f) = (7i32, 0i32);
        for c in parts[0].chars() {
            match c {
                '/' => {
                    r -= 1;
                    f = 0;
                }
                '1'..='8' => f += c as i32 - '0' as i32,
                _ => {
                    let pt = "pnbrqk".find(c.to_ascii_lowercase()).ok_or(format!("bad piece {c}"))?;
                    let color = if c.is_ascii_uppercase() { WHITE } else { BLACK };
                    if !(0..8).contains(&r) || !(0..8).contains(&f) {
                        return Err("fen out of board".into());
                    }
                    b.put((r * 8 + f) as usize, (color * 6 + pt) as u8);
                    f += 1;
                }
            }
        }
        b.side = if parts[1] == "b" { BLACK } else { WHITE };
        for c in parts[2].chars() {
            b.castling |= match c {
                'K' => 1,
                'Q' => 2,
                'k' => 4,
                'q' => 8,
                _ => 0,
            };
        }
        if parts[3] != "-" {
            let by = parts[3].as_bytes();
            if by.len() == 2 {
                b.ep = (by[1] - b'1') * 8 + (by[0] - b'a');
            }
        }
        b.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        b.hash = b.compute_hash();
        b.nn_refresh();
        Ok(b)
    }

    pub fn fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let p = self.mailbox[r * 8 + f];
                if p == EMPTY {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let c = b"pnbrqk"[p as usize % 6] as char;
                    s.push(if (p as usize) < 6 { c.to_ascii_uppercase() } else { c });
                }
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.side == WHITE { " w " } else { " b " });
        let mut c = String::new();
        for (bit, ch) in [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] {
            if self.castling & bit != 0 {
                c.push(ch);
            }
        }
        s.push_str(if c.is_empty() { "-" } else { &c });
        s.push(' ');
        s.push_str(&if self.ep == NO_SQ { "-".to_string() } else { sq_name(self.ep as usize) });
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    fn compute_hash(&self) -> u64 {
        let z = zobrist();
        let mut h = 0;
        for sq in 0..64 {
            if self.mailbox[sq] != EMPTY {
                h ^= z.piece[self.mailbox[sq] as usize][sq];
            }
        }
        if self.side == BLACK {
            h ^= z.side;
        }
        h ^= z.castle[self.castling as usize];
        if self.ep != NO_SQ {
            h ^= z.ep[self.ep as usize % 8];
        }
        h
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }
    #[inline(always)]
    pub fn bb(&self, color: usize, pt: usize) -> u64 {
        self.pieces[pt] & self.colors[color]
    }
    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        self.bb(color, KING).trailing_zeros() as usize
    }

    #[inline(always)]
    fn put(&mut self, sq: usize, p: u8) {
        let b = 1u64 << sq;
        self.pieces[p as usize % 6] |= b;
        self.colors[p as usize / 6] |= b;
        self.mailbox[sq] = p;
        self.hash ^= zobrist().piece[p as usize][sq];
        if self.nn_h != 0 {
            self.nn_update(p as usize, sq, true);
        }
    }
    #[inline(always)]
    fn remove(&mut self, sq: usize) {
        let p = self.mailbox[sq];
        let b = 1u64 << sq;
        self.pieces[p as usize % 6] &= !b;
        self.colors[p as usize / 6] &= !b;
        self.mailbox[sq] = EMPTY;
        self.hash ^= zobrist().piece[p as usize][sq];
        if self.nn_h != 0 {
            self.nn_update(p as usize, sq, false);
        }
    }

    /// Add or remove piece `p` (colour * 6 + type) on `sq` in the top accumulator.
    #[inline(always)]
    fn nn_update(&mut self, p: usize, sq: usize, add: bool) {
        let Some(net) = crate::nnue::net() else { return };
        let h = self.nn_h;
        let top = self.nn.len() - 2 * h;
        let iw = p * 64 + sq; // white view: colour * 384 + type * 64 + square
        let ib = (if p < 6 { p + 6 } else { p - 6 }) * 64 + (sq ^ 56); // black view
        let (wv, bv) = self.nn[top..].split_at_mut(h);
        let (rw, rb) = (&net.w1[iw * h..(iw + 1) * h], &net.w1[ib * h..(ib + 1) * h]);
        if add {
            wv.iter_mut().zip(rw).for_each(|(a, w)| *a += w);
            bv.iter_mut().zip(rb).for_each(|(a, w)| *a += w);
        } else {
            wv.iter_mut().zip(rw).for_each(|(a, w)| *a -= w);
            bv.iter_mut().zip(rb).for_each(|(a, w)| *a -= w);
        }
    }

    /// Start using the loaded net (if any): one accumulator computed from scratch.
    pub fn nn_refresh(&mut self) {
        match crate::nnue::net() {
            Some(net) => {
                self.nn_h = net.h;
                self.nn = net.accumulators(self);
            }
            None => {
                self.nn_h = 0;
                self.nn.clear();
            }
        }
    }

    /// Top accumulator (white view, black view), if the incremental net is in use.
    #[inline]
    pub fn nn_top(&self) -> Option<&[i16]> {
        if self.nn_h == 0 { None } else { Some(&self.nn[self.nn.len() - 2 * self.nn_h..]) }
    }
    #[inline(always)]
    fn shift(&mut self, from: usize, to: usize) {
        let p = self.mailbox[from];
        self.remove(from);
        self.put(to, p);
    }

    /// Is `sq` attacked by any piece of color `by`?
    #[inline]
    pub fn attacked(&self, sq: usize, by: usize) -> bool {
        let occ = self.occ();
        let them = self.colors[by];
        (attacks::pawn(by ^ 1, sq) & self.pieces[PAWN] & them) != 0
            || (attacks::knight(sq) & self.pieces[KNIGHT] & them) != 0
            || (attacks::king(sq) & self.pieces[KING] & them) != 0
            || (attacks::bishop(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]) & them) != 0
            || (attacks::rook(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]) & them) != 0
    }

    /// All pieces of both colors attacking `sq`, given occupancy `occ`.
    pub fn attackers(&self, sq: usize, occ: u64) -> u64 {
        (attacks::pawn(BLACK, sq) & self.bb(WHITE, PAWN))
            | (attacks::pawn(WHITE, sq) & self.bb(BLACK, PAWN))
            | (attacks::knight(sq) & self.pieces[KNIGHT])
            | (attacks::king(sq) & self.pieces[KING])
            | (attacks::bishop(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]))
            | (attacks::rook(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.attacked(self.king_sq(self.side), self.side ^ 1)
    }

    /// Make a pseudo-legal move. Returns false (and leaves the board unchanged)
    /// if it would leave our king in check.
    pub fn make(&mut self, m: Move) -> bool {
        let z = zobrist();
        let (from, to, fl) = (m.from(), m.to(), m.flags());
        let us = self.side;
        let moving = self.mailbox[from];
        let captured = if fl == EP { (((us ^ 1) * 6) + PAWN) as u8 } else { self.mailbox[to] };
        if self.nn_h != 0 {
            let top = self.nn.len() - 2 * self.nn_h;
            self.nn.extend_from_within(top..);
        }
        self.history.push(Undo {
            mv: m,
            captured,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            hash: self.hash,
        });
        if self.ep != NO_SQ {
            self.hash ^= z.ep[self.ep as usize % 8];
            self.ep = NO_SQ;
        }
        if fl == EP {
            self.remove(if us == WHITE { to - 8 } else { to + 8 });
        } else if captured != EMPTY {
            self.remove(to);
        }
        self.shift(from, to);
        if m.is_promo() {
            self.remove(to);
            self.put(to, (us * 6 + m.promo_piece()) as u8);
        }
        match fl {
            DOUBLE => {
                self.ep = ((from + to) / 2) as u8;
                self.hash ^= z.ep[self.ep as usize % 8];
            }
            KCASTLE => {
                if us == WHITE { self.shift(7, 5) } else { self.shift(63, 61) }
            }
            QCASTLE => {
                if us == WHITE { self.shift(0, 3) } else { self.shift(56, 59) }
            }
            _ => {}
        }
        self.hash ^= z.castle[self.castling as usize];
        self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.hash ^= z.castle[self.castling as usize];
        self.halfmove = if moving as usize % 6 == PAWN || captured != EMPTY { 0 } else { self.halfmove + 1 };
        if us == BLACK {
            self.fullmove += 1;
        }
        self.side ^= 1;
        self.hash ^= z.side;
        if self.attacked(self.king_sq(us), us ^ 1) {
            self.unmake();
            return false;
        }
        true
    }

    pub fn unmake(&mut self) {
        let u = self.history.pop().expect("unmake with empty history");
        // the accumulator before the move is still on the stack: drop the top one and
        // restore the pieces without touching it
        let nn_h = self.nn_h;
        if nn_h != 0 {
            self.nn.truncate(self.nn.len() - 2 * nn_h);
            self.nn_h = 0;
        }
        let m = u.mv;
        self.side ^= 1;
        let us = self.side;
        if us == BLACK {
            self.fullmove -= 1;
        }
        let (from, to, fl) = (m.from(), m.to(), m.flags());
        if m.is_promo() {
            self.remove(to);
            self.put(to, (us * 6 + PAWN) as u8);
        }
        self.shift(to, from);
        match fl {
            KCASTLE => {
                if us == WHITE { self.shift(5, 7) } else { self.shift(61, 63) }
            }
            QCASTLE => {
                if us == WHITE { self.shift(3, 0) } else { self.shift(59, 56) }
            }
            EP => self.put(if us == WHITE { to - 8 } else { to + 8 }, u.captured),
            _ => {
                if u.captured != EMPTY {
                    self.put(to, u.captured);
                }
            }
        }
        self.castling = u.castling;
        self.ep = u.ep;
        self.halfmove = u.halfmove;
        self.hash = u.hash;
        self.nn_h = nn_h;
    }

    /// Pass the move (for null-move pruning). Must not be in check.
    pub fn make_null(&mut self) {
        let z = zobrist();
        self.history.push(Undo {
            mv: Move::NONE,
            captured: EMPTY,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            hash: self.hash,
        });
        if self.ep != NO_SQ {
            self.hash ^= z.ep[self.ep as usize % 8];
            self.ep = NO_SQ;
        }
        self.halfmove += 1;
        self.side ^= 1;
        self.hash ^= z.side;
    }

    pub fn unmake_null(&mut self) {
        let u = self.history.pop().expect("unmake_null with empty history");
        self.side ^= 1;
        self.ep = u.ep;
        self.halfmove = u.halfmove;
        self.hash = u.hash;
    }

    /// Repetition of the current position since the last irreversible move.
    pub fn is_repetition(&self) -> bool {
        let n = self.history.len();
        let limit = (self.halfmove as usize).min(n);
        let mut i = 2;
        while i <= limit {
            if self.history[n - i].hash == self.hash {
                return true;
            }
            i += 2;
        }
        false
    }

    pub fn last_move(&self) -> Move {
        self.history.last().map(|u| u.mv).unwrap_or(Move::NONE)
    }

    pub fn clear_history(&mut self) {
        // Keep only what repetition detection can still see.
        let keep = (self.halfmove as usize).min(self.history.len());
        let drop = self.history.len() - keep;
        self.history.drain(..drop);
    }

    /// Does the side to move have any piece other than pawns and king?
    pub fn has_non_pawn_material(&self) -> bool {
        self.colors[self.side] & !(self.pieces[PAWN] | self.pieces[KING]) != 0
    }

    // ---------- move generation ----------

    /// Pseudo-legal moves. With `noisy_only`: captures and queen promotions only.
    pub fn generate(&self, list: &mut MoveList, noisy_only: bool) {
        let us = self.side;
        let them = us ^ 1;
        let own = self.colors[us];
        let enemy = self.colors[them];
        let occ = own | enemy;
        let empty = !occ;

        // pawns
        let pawns = self.bb(us, PAWN);
        let promo_rank = if us == WHITE { RANK_8 } else { RANK_1 };
        let (single, double, cap_l, cap_r, up): (u64, u64, u64, u64, i32);
        if us == WHITE {
            single = (pawns << 8) & empty;
            double = ((single & RANK_3) << 8) & empty;
            cap_l = (pawns << 7) & !FILE_H & enemy;
            cap_r = (pawns << 9) & !FILE_A & enemy;
            up = 8;
        } else {
            single = (pawns >> 8) & empty;
            double = ((single & RANK_6) >> 8) & empty;
            cap_l = (pawns >> 9) & !FILE_H & enemy;
            cap_r = (pawns >> 7) & !FILE_A & enemy;
            up = -8;
        }
        let from_of = |to: usize, d: i32| (to as i32 - d) as usize;
        let push_promos = |list: &mut MoveList, from: usize, to: usize, cap: bool| {
            let base = PROMO | if cap { CAPTURE } else { 0 };
            if noisy_only && !cap {
                list.push(Move::new(from, to, base | 3));
                return;
            }
            for p in (0..4).rev() {
                list.push(Move::new(from, to, base | p));
            }
        };
        let mut b = single & promo_rank;
        while b != 0 {
            let to = pop(&mut b);
            push_promos(list, from_of(to, up), to, false);
        }
        for (mut bb, d) in [(cap_l, if us == WHITE { 7 } else { -9 }), (cap_r, if us == WHITE { 9 } else { -7 })] {
            while bb != 0 {
                let to = pop(&mut bb);
                if (1u64 << to) & promo_rank != 0 {
                    push_promos(list, from_of(to, d), to, true);
                } else {
                    list.push(Move::new(from_of(to, d), to, CAPTURE));
                }
            }
        }
        if self.ep != NO_SQ {
            let mut bb = attacks::pawn(them, self.ep as usize) & pawns;
            while bb != 0 {
                list.push(Move::new(pop(&mut bb), self.ep as usize, EP));
            }
        }
        if !noisy_only {
            let mut bb = single & !promo_rank;
            while bb != 0 {
                let to = pop(&mut bb);
                list.push(Move::new(from_of(to, up), to, QUIET));
            }
            let mut bb = double;
            while bb != 0 {
                let to = pop(&mut bb);
                list.push(Move::new(from_of(to, 2 * up), to, DOUBLE));
            }
        }

        // pieces
        let targets = if noisy_only { enemy } else { !own };
        for pt in KNIGHT..=KING {
            let mut pcs = self.bb(us, pt);
            while pcs != 0 {
                let from = pop(&mut pcs);
                let att = match pt {
                    KNIGHT => attacks::knight(from),
                    BISHOP => attacks::bishop(from, occ),
                    ROOK => attacks::rook(from, occ),
                    QUEEN => attacks::queen(from, occ),
                    _ => attacks::king(from),
                };
                let mut t = att & targets;
                while t != 0 {
                    let to = pop(&mut t);
                    let fl = if enemy & (1u64 << to) != 0 { CAPTURE } else { QUIET };
                    list.push(Move::new(from, to, fl));
                }
            }
        }

        // castling
        if !noisy_only && self.castling != 0 {
            let (k, q, base) = if us == WHITE { (1, 2, 0) } else { (4, 8, 56) };
            let ksq = base + 4;
            if self.castling & k != 0
                && occ & (0b0110_0000u64 << base) == 0
                && !self.attacked(ksq, them)
                && !self.attacked(ksq + 1, them)
                && !self.attacked(ksq + 2, them)
            {
                list.push(Move::new(ksq, ksq + 2, KCASTLE));
            }
            if self.castling & q != 0
                && occ & (0b0000_1110u64 << base) == 0
                && !self.attacked(ksq, them)
                && !self.attacked(ksq - 1, them)
                && !self.attacked(ksq - 2, them)
            {
                list.push(Move::new(ksq, ksq - 2, QCASTLE));
            }
        }
    }

    /// Legal moves (slow; for UCI parsing and root).
    pub fn legal_moves(&mut self) -> Vec<Move> {
        let mut list = MoveList::new();
        self.generate(&mut list, false);
        let mut out = Vec::new();
        for &m in list.iter() {
            if self.make(m) {
                self.unmake();
                out.push(m);
            }
        }
        out
    }

    /// Static exchange evaluation: does move `m` win at least `threshold` centipawns
    /// once all captures on its target square are played out (least valuable first)?
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        const V: [i32; 6] = [100, 320, 330, 500, 950, 20_000];
        if m.is_promo() || m.flags() == EP || m.flags() == KCASTLE || m.flags() == QCASTLE {
            return threshold <= 0;
        }
        let (from, to) = (m.from(), m.to());
        let captured = self.mailbox[to];
        let mut swap = if captured == EMPTY { 0 } else { V[captured as usize % 6] } - threshold;
        if swap < 0 {
            return false;
        }
        swap = V[self.mailbox[from] as usize % 6] - swap;
        if swap <= 0 {
            return true;
        }
        let mut occ = self.occ() ^ (1u64 << from) ^ (1u64 << to);
        let mut stm = self.side;
        let mut att = self.attackers(to, occ);
        let diag = self.pieces[BISHOP] | self.pieces[QUEEN];
        let straight = self.pieces[ROOK] | self.pieces[QUEEN];
        let mut res = 1;
        loop {
            stm ^= 1;
            att &= occ;
            let mine = att & self.colors[stm];
            if mine == 0 {
                break;
            }
            res ^= 1;
            let mut pt = PAWN;
            while pt < KING && mine & self.pieces[pt] == 0 {
                pt += 1;
            }
            if pt == KING {
                // the king may capture only if the other side has no attackers left
                return if att & self.colors[stm ^ 1] != 0 { res ^ 1 != 0 } else { res != 0 };
            }
            swap = V[pt] - swap;
            if swap < res {
                break;
            }
            let bb = mine & self.pieces[pt];
            occ ^= bb & bb.wrapping_neg();
            if pt == PAWN || pt == BISHOP || pt == QUEEN {
                att |= attacks::bishop(to, occ) & diag;
            }
            if pt == ROOK || pt == QUEEN {
                att |= attacks::rook(to, occ) & straight;
            }
        }
        res != 0
    }

    pub fn parse_uci_move(&mut self, s: &str) -> Option<Move> {
        self.legal_moves().into_iter().find(|m| m.uci() == s)
    }
}

#[inline(always)]
pub fn pop(b: &mut u64) -> usize {
    let s = b.trailing_zeros() as usize;
    *b &= *b - 1;
    s
}

pub fn perft(b: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    b.generate(&mut list, false);
    let mut n = 0;
    for &m in list.iter() {
        if b.make(m) {
            n += if depth == 1 { 1 } else { perft(b, depth - 1) };
            b.unmake();
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(fen: &str, expected: &[u64]) {
        let mut b = Board::from_fen(fen).unwrap();
        let h = b.hash;
        for (d, &n) in expected.iter().enumerate() {
            assert_eq!(perft(&mut b, d as u32 + 1), n, "{fen} depth {}", d + 1);
        }
        assert_eq!(b.hash, h);
        assert_eq!(b.hash, b.compute_hash());
        assert_eq!(b.fen().split(' ').take(4).collect::<Vec<_>>(), fen.split(' ').take(4).collect::<Vec<_>>());
    }

    #[test]
    fn perft_suite() {
        check(STARTPOS, &[20, 400, 8902, 197281, 4865609]);
        check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862, 4085603]);
        check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238, 674624]);
        check("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467, 422333]);
        check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379, 2103487]);
        check("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89890, 3894594]);
        // reference values from Stockfish 17 "go perft"
        check("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/3P1N2/PPP1NPPP/R4RK1 w - - 0 10", &[41, 1851, 71714, 3114633]);
    }

    #[test]
    fn see() {
        let cases = [
            // fen, move, threshold, expected
            ("1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1", "e1e5", 0, true), // R takes free pawn
            ("1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1", "d3e5", 0, false), // N for P, recaptured
            ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 0, true),
            ("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 0, true), // PxP, PxP: even
            ("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 1, false),
            ("4k3/3q4/8/3r4/8/8/3Q4/3RK3 w - - 0 1", "d2d5", 0, true), // QxR, QxQ, RxQ: +500
            ("4k3/3q4/8/3r4/8/8/3Q4/4K3 w - - 0 1", "d2d5", 0, false), // QxR, QxQ: -450
            ("4k3/3q4/8/3r4/8/8/3R4/3QK3 w - - 0 1", "d2d5", 0, true), // RxR first, queen behind
        ];
        for (fen, mv, thr, exp) in cases {
            let mut b = Board::from_fen(fen).unwrap();
            let m = b.parse_uci_move(mv).unwrap();
            assert_eq!(b.see_ge(m, thr), exp, "{fen} {mv} {thr}");
        }
    }

    #[test]
    fn hash_incremental() {
        let mut b = Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        fn walk(b: &mut Board, d: u32) {
            assert_eq!(b.hash, b.compute_hash(), "{}", b.fen());
            if d == 0 {
                return;
            }
            let mut l = MoveList::new();
            b.generate(&mut l, false);
            for &m in l.iter() {
                if b.make(m) {
                    walk(b, d - 1);
                    b.unmake();
                }
            }
        }
        walk(&mut b, 3);
    }
}
