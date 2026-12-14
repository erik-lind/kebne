//! Attack tables: leapers precomputed, sliders by magic bitboards found at startup.
//! Squares: a1 = 0, b1 = 1, ..., h8 = 63.

use std::sync::OnceLock;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xff;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_8: u64 = RANK_1 << 56;

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

pub struct Tables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    /// pawn[color][sq]: squares a pawn of `color` on `sq` attacks.
    pub pawn: [[u64; 64]; 2],
    rook: Vec<Magic>,
    bishop: Vec<Magic>,
    table: Vec<u64>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline(always)]
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(build)
}

#[inline(always)]
pub fn rook(sq: usize, occ: u64) -> u64 {
    let t = tables();
    let m = &t.rook[sq];
    t.table[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}

#[inline(always)]
pub fn bishop(sq: usize, occ: u64) -> u64 {
    let t = tables();
    let m = &t.bishop[sq];
    t.table[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}

#[inline(always)]
pub fn queen(sq: usize, occ: u64) -> u64 {
    rook(sq, occ) | bishop(sq, occ)
}

#[inline(always)]
pub fn knight(sq: usize) -> u64 {
    tables().knight[sq]
}

#[inline(always)]
pub fn king(sq: usize) -> u64 {
    tables().king[sq]
}

#[inline(always)]
pub fn pawn(color: usize, sq: usize) -> u64 {
    tables().pawn[color][sq]
}

fn on_board(r: i32, f: i32) -> bool {
    (0..8).contains(&r) && (0..8).contains(&f)
}

fn leaper(sq: usize, deltas: &[(i32, i32)]) -> u64 {
    let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
    deltas
        .iter()
        .filter(|(dr, df)| on_board(r + dr, f + df))
        .fold(0, |a, (dr, df)| a | 1u64 << ((r + dr) * 8 + f + df))
}

fn ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut a = 0u64;
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while on_board(r, f) {
            let b = 1u64 << (r * 8 + f);
            a |= b;
            if occ & b != 0 {
                break;
            }
            r += dr;
            f += df;
        }
    }
    a
}

/// Squares whose occupancy matters: the rays without their last square.
fn relevant_mask(sq: usize, dirs: &[(i32, i32)]) -> u64 {
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut a = 0u64;
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while on_board(r + dr, f + df) {
            a |= 1u64 << (r * 8 + f);
            r += dr;
            f += df;
        }
    }
    a
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

fn find_magic(sq: usize, dirs: &[(i32, i32)], rng: &mut Rng, table: &mut Vec<u64>) -> Magic {
    let mask = relevant_mask(sq, dirs);
    let bits = mask.count_ones();
    let n = 1usize << bits;
    let mut occs = Vec::with_capacity(n);
    let mut atts = Vec::with_capacity(n);
    let mut sub = 0u64;
    loop {
        occs.push(sub);
        atts.push(ray_attacks(sq, sub, dirs));
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    let shift = 64 - bits;
    let mut slots = vec![0u64; n];
    let mut used = vec![0u32; n];
    let mut epoch = 0u32;
    loop {
        let magic = rng.sparse();
        if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        epoch += 1;
        let mut ok = true;
        for i in 0..n {
            let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
            if used[idx] != epoch {
                used[idx] = epoch;
                slots[idx] = atts[i];
            } else if slots[idx] != atts[i] {
                ok = false;
                break;
            }
        }
        if ok {
            let offset = table.len();
            table.extend_from_slice(&slots);
            return Magic { mask, magic, shift, offset };
        }
    }
}

fn build() -> Tables {
    const KN: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
    const KG: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];
    for sq in 0..64 {
        knight[sq] = leaper(sq, &KN);
        king[sq] = leaper(sq, &KG);
        pawn[0][sq] = leaper(sq, &[(1, -1), (1, 1)]);
        pawn[1][sq] = leaper(sq, &[(-1, -1), (-1, 1)]);
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut table = Vec::with_capacity(110_000);
    let rook = (0..64).map(|sq| find_magic(sq, &ROOK_DIRS, &mut rng, &mut table)).collect();
    let bishop = (0..64).map(|sq| find_magic(sq, &BISHOP_DIRS, &mut rng, &mut table)).collect();
    Tables { knight, king, pawn, rook, bishop, table }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sliders_match_slow() {
        let mut rng = Rng(12345);
        for _ in 0..2000 {
            let occ = rng.next() & rng.next();
            for sq in 0..64 {
                assert_eq!(rook(sq, occ), ray_attacks(sq, occ, &ROOK_DIRS));
                assert_eq!(bishop(sq, occ), ray_attacks(sq, occ, &BISHOP_DIRS));
            }
        }
    }
}
