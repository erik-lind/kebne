//! Neural evaluation (NNUE-style), inference side. Trained by src/bin/train.rs.
//!
//! The float net file (u32 H, then f32 W1[768*H], b1[H], W2[2H], b2) is quantised on
//! load: hidden layer x QA (activations clipped to [0, QA]), output layer x QB.
//! For now the accumulators are computed from scratch at every evaluation.

use crate::board::Board;
use std::sync::OnceLock;

const QA: i32 = 255;
const QB: i32 = 64;
pub const MAX_H: usize = 1024;

pub struct Net {
    pub(crate) h: usize,
    pub(crate) w1: Vec<i16>, // 768 x h
    b1: Vec<i16>,
    w2: Vec<i16>, // 2h: side to move, then other side
    b2: i32,      // scaled by QA * QB
}

static NET: OnceLock<Net> = OnceLock::new();

/// The loaded net, if any (the hand-written evaluation is used otherwise).
#[inline]
pub fn net() -> Option<&'static Net> {
    NET.get()
}

pub fn load(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let net = Net::from_bytes(&bytes)?;
    NET.set(net).map_err(|_| "a net is already loaded".to_string())
}

impl Net {
    pub fn from_bytes(bytes: &[u8]) -> Result<Net, String> {
        if bytes.len() < 4 {
            return Err("net file too short".into());
        }
        let h = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let n = 768 * h + h + 2 * h + 1;
        if h == 0 || h > MAX_H || bytes.len() != 4 + 4 * n {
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
        let (w2f, b2f) = rest.split_at(2 * h);
        Ok(Net {
            h,
            w1: w1f.iter().map(|&x| q(x, QA)).collect::<Result<_, _>>()?,
            b1: b1f.iter().map(|&x| q(x, QA)).collect::<Result<_, _>>()?,
            w2: w2f.iter().map(|&x| q(x, QB)).collect::<Result<_, _>>()?,
            b2: (b2f[0] * (QA * QB) as f32).round() as i32,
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
        self.output(acc, b.side)
    }

    #[inline]
    fn output(&self, acc: &[i16], side: usize) -> i32 {
        let h = self.h;
        let (wv, bv) = acc.split_at(h);
        let (us, them) = if side == 0 { (wv, bv) } else { (bv, wv) };
        let (w_us, w_them) = self.w2.split_at(h);
        // clamp in i16 and multiply i16 x i16 -> i32, a shape the compiler turns into
        // packed multiply-adds (pmaddwd); clamping in i32 first was 38 % of search time
        let dot = |a: &[i16], w: &[i16]| -> i32 {
            a.iter().zip(w).map(|(&x, &w)| x.clamp(0, QA as i16) as i32 * w as i32).sum()
        };
        let out = dot(us, w_us) + dot(them, w_them);
        (out + self.b2) * 400 / (QA * QB)
    }
}
