//! Neural evaluation (NNUE-style), inference side. Trained by src/bin/train.rs.
//!
//! The float net file (u32 H + B<<16, then f32 W1[768*H], b1[H], W2[B*2H], b2[B]; B = 0 means 1)
//! holds B output layers, chosen by the number of pieces on the board. It is quantised on
//! load: hidden layer x QA (activations clipped to [0, QA]), output layer x QB.
//! The accumulators are kept incrementally in Board (see Board::nn_update).
//!
//! A net found at nets/default.bin at build time is embedded in the binary (build.rs).

use crate::board::Board;
use std::sync::atomic::{AtomicPtr, Ordering};

const QA: i32 = 255;
// QB 512 instead of 64: mean |float - quantised| 7.3 -> 2.6 cp, max 29 -> 12 cp
// (tools/nnue_qerr.py, 3000 positions, 16M-position trial net)
const QB: i32 = 512;
pub const MAX_H: usize = 1024;

pub struct Net {
    pub(crate) h: usize,
    pub(crate) w1: Vec<i16>, // 768 x h
    b1: Vec<i16>,
    w2: Vec<i16>, // per output bucket 2h: side to move, then other side
    b2: Vec<i32>, // per output bucket, scaled by QA * QB
}

/// The net in use; null = hand-written evaluation. Nets are leaked when replaced, so a
/// reference handed out by net() stays valid (switching happens a few times per run).
static NET: AtomicPtr<Net> = AtomicPtr::new(std::ptr::null_mut());

#[cfg(embedded_net)]
static EMBEDDED: &[u8] = include_bytes!("../nets/default.bin");
#[cfg(not(embedded_net))]
static EMBEDDED: &[u8] = &[];

/// The net in use, if any (the hand-written evaluation is used otherwise).
#[inline]
pub fn net() -> Option<&'static Net> {
    // SAFETY: the pointer is null or comes from Box::leak and is never freed.
    unsafe { NET.load(Ordering::Acquire).as_ref() }
}

fn set(net: Option<Net>) {
    let p = net.map_or(std::ptr::null_mut(), |n| Box::leak(Box::new(n)) as *mut Net);
    NET.store(p, Ordering::Release);
}

/// True if this binary was built with an embedded net.
pub fn has_embedded() -> bool {
    !EMBEDDED.is_empty()
}

/// Use the embedded net, if the binary has one (otherwise the hand-written evaluation).
pub fn use_embedded() {
    set(if has_embedded() { Some(Net::from_bytes(EMBEDDED).expect("embedded net")) } else { None });
}

/// Select the evaluation: "<embedded>"/"<default>", "<none>"/"hand", or a net file path.
/// Boards created earlier must be refreshed (Board::nn_refresh) before use.
pub fn select(what: &str) -> Result<String, String> {
    match what {
        "" | "<embedded>" | "<default>" => {
            use_embedded();
            Ok(if has_embedded() { "embedded net".into() } else { "hand-written eval (no embedded net)".into() })
        }
        "<none>" | "none" | "hand" => {
            set(None);
            Ok("hand-written eval".into())
        }
        path => {
            let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
            set(Some(Net::from_bytes(&bytes)?));
            Ok(format!("net {path}"))
        }
    }
}

/// Load a net file (used by the command-line tools).
pub fn load(path: &str) -> Result<(), String> {
    select(path).map(|_| ())
}

/// Output bucket for a number of pieces (2..=32): equal steps, the full board in the last.
#[inline]
pub fn bucket(pieces: usize, n: usize) -> usize {
    (pieces.clamp(1, 32) - 1) * n / 32
}

impl Net {
    pub fn from_bytes(bytes: &[u8]) -> Result<Net, String> {
        if bytes.len() < 4 {
            return Err("net file too short".into());
        }
        let head = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let (h, nb) = (head & 0xFFFF, (head >> 16).max(1));
        let n = 768 * h + h + nb * (2 * h + 1);
        if h == 0 || h > MAX_H || nb > 32 || bytes.len() != 4 + 4 * n {
            return Err(format!("bad net file: H {h}, {} bytes", bytes.len()));
        }
        let f: Vec<f32> = bytes[4..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let q = |x: f32, s: i32| -> Result<i16, String> {
            let v = (x * s as f32).round();
            if v.abs() > i16::MAX as f32 {
                return Err(format!("weight {x} does not fit i16 at scale {s}"));
            }
            Ok(v as i16)
        };
        let (w1f, rest) = f.split_at(768 * h);
        let (b1f, rest) = rest.split_at(h);
        let (w2f, b2f) = rest.split_at(nb * 2 * h);
        Ok(Net {
            h,
            w1: w1f.iter().map(|&x| q(x, QA)).collect::<Result<_, _>>()?,
            b1: b1f.iter().map(|&x| q(x, QA)).collect::<Result<_, _>>()?,
            w2: w2f.iter().map(|&x| q(x, QB)).collect::<Result<_, _>>()?,
            b2: b2f.iter().map(|&x| (x * (QA * QB) as f32).round() as i32).collect(),
        })
    }

    /// Both accumulators computed from scratch: white view then black view (2h values).
    pub fn accumulators(&self, b: &Board) -> Vec<i16> {
        let h = self.h;
        let mut acc = Vec::with_capacity(2 * h * 128);
        acc.extend_from_slice(&self.b1);
        acc.extend_from_slice(&self.b1);
        for color in 0..2 {
            for pt in 0..6 {
                let mut bb = b.bb(color, pt);
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let iw = color * 384 + pt * 64 + sq;
                    let ib = (color ^ 1) * 384 + pt * 64 + (sq ^ 56);
                    let (wv, bv) = acc.split_at_mut(h);
                    wv.iter_mut().zip(&self.w1[iw * h..(iw + 1) * h]).for_each(|(a, w)| *a += w);
                    bv.iter_mut().zip(&self.w1[ib * h..(ib + 1) * h]).for_each(|(a, w)| *a += w);
                }
            }
        }
        acc
    }

    /// Evaluation in centipawns from the side to move's view. Uses the board's
    /// incremental accumulator when it has one, otherwise computes it from scratch.
    pub fn evaluate(&self, b: &Board) -> i32 {
        let fresh;
        let acc: &[i16] = match b.nn_top() {
            Some(a) if b.nn_h == self.h => a,
            _ => {
                fresh = self.accumulators(b);
                &fresh
            }
        };
        let pieces = b.occ().count_ones() as usize;
        self.output(acc, b.side, bucket(pieces, self.b2.len()))
    }

    #[inline]
    fn output(&self, acc: &[i16], side: usize, k: usize) -> i32 {
        let h = self.h;
        let (wv, bv) = acc.split_at(h);
        let (us, them) = if side == 0 { (wv, bv) } else { (bv, wv) };
        let (w_us, w_them) = self.w2[k * 2 * h..(k + 1) * 2 * h].split_at(h);
        // clamp in i16 and multiply i16 x i16 -> i32, a shape the compiler turns into
        // packed multiply-adds (pmaddwd); clamping in i32 first was 38 % of search time
        let dot = |a: &[i16], w: &[i16]| -> i32 {
            a.iter().zip(w).map(|(&x, &w)| x.clamp(0, QA as i16) as i32 * w as i32).sum()
        };
        let out = dot(us, w_us) + dot(them, w_them);
        // i64: (out + b2) * 400 would overflow i32 beyond ~160 pawns at QB 512
        ((out + self.b2[k]) as i64 * 400 / (QA * QB) as i64) as i32
    }
}
