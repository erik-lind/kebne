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

// Magics found by the search below (seed 0x9E37...). Each is verified at startup;
// an empty list or a bad entry falls back to searching.
const ROOK_MAGICS: [u64; 64] = [0x1080004008801020, 0x0840092002c03000, 0x1900200010400900, 0x0880100008000480, 0x4200100420080200, 0x8100020100080400, 0x0200040110886200, 0x0200008040220411, 0x0404800084400220, 0x0000401000402000, 0x0086001081220440, 0x0408800800100280, 0x000a001201040820, 0x8848800200840080, 0x4001000100040200, 0x0442000102105084, 0x9080010020804100, 0x0040404000201009, 0x0000808010002009, 0x2200090021d00100, 0x0008008008040080, 0x0004004002010040, 0x0011040008015042, 0x00000a0001768104, 0x0000800080204009, 0x2010004140002001, 0x9800200280100080, 0x1000100080080080, 0x0442000a00049020, 0x2100040080020080, 0x0800120400900148, 0x0010040a00128541, 0x2800804000800030, 0x1010002000400041, 0x4000200011004100, 0x0610008410800800, 0x0400802402800800, 0xc100020080800400, 0x0002000802000401, 0x0182085882000401, 0x0220204000808000, 0x2860100040024022, 0x0001002004110040, 0x99101042000a0020, 0x0004080004008080, 0x0010040002008080, 0x2012004881020004, 0x8300842444820011, 0x0088403882010200, 0x0820400080210100, 0x0110910040a00300, 0x0801100280080480, 0x0242009008200600, 0x1002000489500200, 0x0040800200010080, 0x0091800041000080, 0x0000209300488001, 0x04c1002414824001, 0x020020000b001041, 0x7000100004200901, 0x8002002004100802, 0x30010002084c0007, 0x0888221800813004, 0x4000002840840112];
const BISHOP_MAGICS: [u64; 64] = [0xa010041108003100, 0x006082020a002900, 0x6810010619200000, 0x08281a0520000408, 0x0001104001000400, 0x0018901008048400, 0x00040a0210245280, 0x000200210808a402, 0x9140048410821200, 0x0800091010820041, 0x20504804832202c0, 0x0100091401081000, 0x8021011140000012, 0x0810020804450400, 0x208b0542109008a2, 0x0080084a08040204, 0x0040e2a80811244c, 0x2505022008008108, 0x0430220100420040, 0x010a040420220040, 0x1105000290400000, 0x0093001200822120, 0x4000a62048043004, 0x280120048a015004, 0x006090002a020814, 0x44042000240800d0, 0x01102800040a4400, 0x1004080080220040, 0x0001001011004024, 0x0010044000805040, 0x0914041200820100, 0x0004821012821480, 0x0024040500c05021, 0x0088611002080200, 0x0116080a00040020, 0x4000020080080080, 0x2450450140840040, 0x0000880201484100, 0x0222020404020092, 0x8081110600002e00, 0x2842101105000801, 0x1100809008001025, 0x00020202221c0400, 0x0422014022009020, 0x0210046102100c00, 0xc004008082029102, 0x00aa461801101200, 0x0404080080201108, 0x020542108c205002, 0x0410544804100100, 0x0040910841100000, 0x0400200042021100, 0x00004204850400c0, 0x0200100410a42102, 0x1040020801210102, 0x0805040410420000, 0x2884804130100200, 0x800c262201242000, 0x1058000194108800, 0x0014221054420204, 0x0104000012a02200, 0x0200881003300100, 0x0140400202840100, 0x0402020801010201];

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

fn find_magic(sq: usize, dirs: &[(i32, i32)], known: Option<u64>, rng: &mut Rng, table: &mut Vec<u64>) -> Magic {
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
    let mut first = known;
    loop {
        let magic = match first.take() {
            Some(m) => m,
            None => rng.sparse(),
        };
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
    let rook = (0..64).map(|sq| find_magic(sq, &ROOK_DIRS, ROOK_MAGICS.get(sq).copied(), &mut rng, &mut table)).collect();
    let bishop =
        (0..64).map(|sq| find_magic(sq, &BISHOP_DIRS, BISHOP_MAGICS.get(sq).copied(), &mut rng, &mut table)).collect();
    Tables { knight, king, pawn, rook, bishop, table }
}

/// Print the magics in use, for pasting into ROOK_MAGICS / BISHOP_MAGICS.
pub fn dump_magics() {
    let t = tables();
    let fmt = |v: &Vec<Magic>| v.iter().map(|m| format!("0x{:016x}", m.magic)).collect::<Vec<_>>().join(", ");
    println!("pub const ROOK_MAGICS: [u64; 64] = [{}];", fmt(&t.rook));
    println!("pub const BISHOP_MAGICS: [u64; 64] = [{}];", fmt(&t.bishop));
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
