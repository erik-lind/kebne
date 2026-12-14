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
    h: usize,
    w1: Vec<i16>, // 768 x h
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

    /// Evaluation in centipawns from the side to move's view.
    pub fn evaluate(&self, b: &Board) -> i32 {
        let h = self.h;
        let mut acc = [[0i16; MAX_H]; 2]; // [white view, black view]
        acc[0][..h].copy_from_slice(&self.b1);
        acc[1][..h].copy_from_slice(&self.b1);
        for color in 0..2 {
            for pt in 0..6 {
                let mut bb = b.bb(color, pt);
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let iw = color * 384 + pt * 64 + sq;
                    let ib = (color ^ 1) * 384 + pt * 64 + (sq ^ 56);
                    for (a, w) in acc[0][..h].iter_mut().zip(&self.w1[iw * h..(iw + 1) * h]) {
                        *a += w;
                    }
                    for (a, w) in acc[1][..h].iter_mut().zip(&self.w1[ib * h..(ib + 1) * h]) {
                        *a += w;
                    }
                }
            }
        }
        let (us, them) = if b.side == 0 { (&acc[0], &acc[1]) } else { (&acc[1], &acc[0]) };
        let mut out: i32 = 0;
        for i in 0..h {
            out += (us[i] as i32).clamp(0, QA) * self.w2[i] as i32;
            out += (them[i] as i32).clamp(0, QA) * self.w2[h + i] as i32;
        }
        (out + self.b2) * 400 / (QA * QB)
    }
}
