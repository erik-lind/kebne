//! Trainer for Kebne's neural evaluation (NNUE-style, float, CPU).
//!
//! Usage: train DATA.txt OUT.bin [HIDDEN] [EPOCHS] [THREADS] [BUCKETS]
//!        train --check            (finite-difference gradient test on a tiny net)
//!
//! DATA lines come from `datagen`: `FEN | score_white_cp | result_white`.
//! Net: for each perspective (side to move, other side) a 768 -> H layer
//! (feature = colour*384 + piece*64 + square, mirrored for Black), clipped ReLU to
//! [0, 1], both halves concatenated (side to move first) -> 1 output in units of
//! 400 cp, i.e. eval_cp = 400 * out. Loss: (sigmoid(out) - target)^2 with
//! target = LAMBDA * sigmoid(score / 400) + (1 - LAMBDA) * result, both from the side
//! to move's view. With BUCKETS > 1 there is one output layer per range of piece counts.
//! OUT.bin: see nnue.rs.

use std::fs;
use std::io::Write;
use std::time::Instant;

const INPUTS: usize = 768;
const LAMBDA: f32 = 0.7;
const BATCH: usize = 16384;
const CLIP_W1: f32 = 1.98;

#[derive(Clone)]
struct Pos {
    n: u8,
    feats: [u16; 32], // white-view indices: colour*384 + piece*64 + square
    stm: u8,          // 0 white, 1 black
    target: f32,      // from the side to move's view
}

fn piece_index(c: char) -> Option<(usize, usize)> {
    let t = match c.to_ascii_lowercase() {
        'p' => 0,
        'n' => 1,
        'b' => 2,
        'r' => 3,
        'q' => 4,
        'k' => 5,
        _ => return None,
    };
    Some((if c.is_ascii_uppercase() { 0 } else { 1 }, t))
}

fn parse_line(line: &str) -> Option<Pos> {
    let mut parts = line.split(" | ");
    let fen = parts.next()?;
    let score: f32 = parts.next()?.trim().parse().ok()?;
    let result: f32 = parts.next()?.trim().parse().ok()?;
    let mut fp = fen.split_whitespace();
    let board = fp.next()?;
    let stm = if fp.next()? == "w" { 0 } else { 1 };
    let mut p = Pos { n: 0, feats: [0; 32], stm, target: 0.0 };
    let (mut rank, mut file) = (7i32, 0i32);
    for ch in board.chars() {
        match ch {
            '/' => {
                rank -= 1;
                file = 0;
            }
            '1'..='8' => file += ch as i32 - '0' as i32,
            _ => {
                let (c, t) = piece_index(ch)?;
                if p.n as usize >= 32 {
                    return None;
                }
                let sq = (rank * 8 + file) as usize;
                p.feats[p.n as usize] = (c * 384 + t * 64 + sq) as u16;
                p.n += 1;
                file += 1;
            }
        }
    }
    let (score, result) = if stm == 0 { (score, result) } else { (-score, 1.0 - result) };
    p.target = LAMBDA * sigmoid(score / 400.0) + (1.0 - LAMBDA) * result;
    Some(p)
}

/// Feature index from Black's view: swap colours, mirror ranks.
#[inline]
fn flip(f: u16) -> usize {
    let f = f as usize;
    let (c, rest) = (f / 384, f % 384);
    let (t, sq) = (rest / 64, rest % 64);
    (c ^ 1) * 384 + t * 64 + (sq ^ 56)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone)]
struct Net {
    h: usize,
    w1: Vec<f32>, // INPUTS x h, row-major by feature
    b1: Vec<f32>,
    w2: Vec<f32>, // buckets x 2h
    b2: Vec<f32>,
}

impl Net {
    fn new(h: usize, nb: usize, seed: u64) -> Net {
        let mut s = seed | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        let w1 = (0..INPUTS * h).map(|_| rnd() * 0.1).collect();
        let one: Vec<f32> = (0..2 * h).map(|_| rnd() * (1.0 / (2.0 * h as f32).sqrt())).collect();
        let w2 = one.repeat(nb); // all buckets start alike
        Net { h, w1, b1: vec![0.0; h], w2, b2: vec![0.0; nb] }
    }

    fn zeros_like(&self) -> Net {
        Net { h: self.h, w1: vec![0.0; self.w1.len()], b1: vec![0.0; self.h], w2: vec![0.0; self.w2.len()], b2: vec![0.0; self.b2.len()] }
    }

    /// Accumulators for both perspectives (side to move first).
    fn accumulate(&self, p: &Pos, acc: &mut [Vec<f32>; 2]) {
        let h = self.h;
        for side in 0..2 {
            acc[side].copy_from_slice(&self.b1);
            let view_black = (p.stm as usize ^ side) == 1;
            for &f in &p.feats[..p.n as usize] {
                let idx = if view_black { flip(f) } else { f as usize };
                let row = &self.w1[idx * h..(idx + 1) * h];
                for (a, w) in acc[side].iter_mut().zip(row) {
                    *a += w;
                }
            }
        }
    }

    fn forward(&self, p: &Pos, acc: &mut [Vec<f32>; 2]) -> f32 {
        self.accumulate(p, acc);
        let h = self.h;
        let k = kebne::nnue::bucket(p.n as usize, self.b2.len());
        let (mut out, w2) = (self.b2[k], &self.w2[k * 2 * h..]);
        for side in 0..2 {
            for i in 0..h {
                out += w2[side * h + i] * acc[side][i].clamp(0.0, 1.0);
            }
        }
        out
    }

    /// Adds this position's loss gradient into `g`; returns the loss.
    fn backward(&self, p: &Pos, acc: &mut [Vec<f32>; 2], g: &mut Net) -> f32 {
        let out = self.forward(p, acc);
        let s = sigmoid(out);
        let d = 2.0 * (s - p.target) * s * (1.0 - s); // dLoss/dout
        let h = self.h;
        let k = kebne::nnue::bucket(p.n as usize, self.b2.len());
        g.b2[k] += d;
        for side in 0..2 {
            let view_black = (p.stm as usize ^ side) == 1;
            let mut dh = vec![0.0f32; h];
            for i in 0..h {
                let a = acc[side][i];
                g.w2[(2 * k + side) * h + i] += d * a.clamp(0.0, 1.0);
                if a > 0.0 && a < 1.0 {
                    dh[i] = d * self.w2[(2 * k + side) * h + i];
                }
            }
            for i in 0..h {
                g.b1[i] += dh[i];
            }
            for &f in &p.feats[..p.n as usize] {
                let idx = if view_black { flip(f) } else { f as usize };
                let row = &mut g.w1[idx * h..(idx + 1) * h];
                for (gw, x) in row.iter_mut().zip(&dh) {
                    *gw += x;
                }
            }
        }
        (s - p.target) * (s - p.target)
    }

    fn params_mut(&mut self) -> Vec<&mut f32> {
        let mut v: Vec<&mut f32> = self.w1.iter_mut().collect();
        v.extend(self.b1.iter_mut());
        v.extend(self.w2.iter_mut());
        v.extend(self.b2.iter_mut());
        v
    }

    fn save(&self, path: &str) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&((self.h + if self.b2.len() > 1 { self.b2.len() << 16 } else { 0 }) as u32).to_le_bytes());
        for x in self.w1.iter().chain(&self.b1).chain(&self.w2).chain(&self.b2) {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        fs::File::create(path).unwrap().write_all(&buf).unwrap();
    }
}

fn loss_of(net: &Net, data: &[Pos], threads: usize) -> f32 {
    let chunk = data.len().div_ceil(threads.max(1)).max(1);
    let sum: f64 = std::thread::scope(|sc| {
        let hs: Vec<_> = data
            .chunks(chunk)
            .map(|c| {
                sc.spawn(move || {
                    let mut acc = [vec![0.0; net.h], vec![0.0; net.h]];
                    c.iter()
                        .map(|p| {
                            let s = sigmoid(net.forward(p, &mut acc));
                            ((s - p.target) * (s - p.target)) as f64
                        })
                        .sum::<f64>()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    (sum / data.len().max(1) as f64) as f32
}

fn grad_check() {
    let lines = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 30 | 0.5",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | -15 | 1.0",
        "8/5k2/8/3K4/8/8/4P3/8 b - - 0 1 | 250 | 1.0",
    ];
    let data: Vec<Pos> = lines.iter().map(|l| parse_line(l).unwrap()).collect();
    let mut net = Net::new(4, 8, 7);
    // push accumulators into the linear part of the clipped ReLU for a fair test
    for b in net.b1.iter_mut() {
        *b = 0.5;
    }
    let mut g = net.zeros_like();
    let mut acc = [vec![0.0; 4], vec![0.0; 4]];
    for p in &data {
        net.backward(p, &mut acc, &mut g);
    }
    let total = |n: &Net| -> f64 {
        let mut acc = [vec![0.0; 4], vec![0.0; 4]];
        data.iter()
            .map(|p| {
                let s = sigmoid(n.forward(p, &mut acc)) as f64;
                (s - p.target as f64).powi(2)
            })
            .sum()
    };
    let eps = 1e-3f32;
    let n_params = net.w1.len() + net.b1.len() + net.w2.len() + net.b2.len();
    let gvec: Vec<f32> = g.w1.iter().chain(&g.b1).chain(&g.w2).chain(&g.b2).copied().collect();
    let (mut worst, mut checked) = (0.0f64, 0);
    for k in 0..n_params {
        if gvec[k] == 0.0 && k < net.w1.len() {
            continue; // feature not present in the test positions
        }
        let mut np = net.clone();
        *np.params_mut()[k] += eps;
        let up = total(&np);
        let mut nm = net.clone();
        *nm.params_mut()[k] -= eps;
        let down = total(&nm);
        let numeric = (up - down) / (2.0 * eps as f64);
        let err = (numeric - gvec[k] as f64).abs() / (numeric.abs() + gvec[k].abs() as f64 + 1e-6);
        worst = worst.max(err);
        checked += 1;
    }
    println!("gradient check: {checked} parameters, worst relative error {worst:.2e}");
    // colour-flip symmetry: the mirrored position must give the same output
    let a = parse_line("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | 0 | 0.5").unwrap();
    let b = parse_line("rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 4 4 | 0 | 0.5").unwrap();
    let (oa, ob) = (net.forward(&a, &mut acc), net.forward(&b, &mut acc));
    println!("mirror check: {oa:.6} vs {ob:.6}");
    assert!(worst < 1e-2, "gradient mismatch");
    assert!((oa - ob).abs() < 1e-5, "mirror mismatch");
    println!("ok");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(|s| s.as_str()) == Some("--check") {
        return grad_check();
    }
    if a.len() < 3 {
        eprintln!("usage: train DATA.txt OUT.bin [HIDDEN] [EPOCHS] [THREADS] | train --check");
        std::process::exit(1);
    }
    let hidden: usize = a.get(3).map_or(128, |s| s.parse().unwrap());
    let epochs: usize = a.get(4).map_or(20, |s| s.parse().unwrap());
    let threads: usize = a.get(5).map_or(7, |s| s.parse().unwrap());

    let nb: usize = a.get(6).map_or(1, |s| s.parse().unwrap());
    assert!((1..=32).contains(&nb), "BUCKETS 1..32");

    let t0 = Instant::now();
    // stream the file: holding all the text and the parsed positions at once would
    // need ~2x the memory for tens of millions of positions
    let reader = std::io::BufReader::with_capacity(1 << 20, fs::File::open(&a[1]).expect("open data"));
    let mut data: Vec<Pos> = std::io::BufRead::lines(reader).map_while(Result::ok).filter_map(|l| parse_line(&l)).collect();
    // the file is written game by game, so a contiguous tail is (nearly) a split by game
    let n_val = data.len() / 20;
    let val = data.split_off(data.len() - n_val);
    eprintln!("{} train + {} validation positions, loaded in {:.1}s", data.len(), val.len(), t0.elapsed().as_secs_f64());

    let mut net = Net::new(hidden, nb, 0x5EED);
    let mut m = net.zeros_like();
    let mut v = net.zeros_like();
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut step = 0i32;
    let mut order: Vec<usize> = (0..data.len()).collect();
    let mut rng = 0x1234_5678_9ABC_DEF1u64;
    let mut best_val = f32::MAX;
    eprintln!("start: validation loss {:.6}", loss_of(&net, &val, threads));
    for ep in 1..=epochs {
        // learning rate: 1e-3, divided by 10 for the last 30% of epochs
        let lr = if ep as f32 > 0.7 * epochs as f32 { 1e-4 } else { 1e-3 };
        for i in (1..order.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            order.swap(i, (rng % (i as u64 + 1)) as usize);
        }
        let te = Instant::now();
        let mut train_loss = 0.0f64;
        for batch in order.chunks(BATCH) {
            let chunk = batch.len().div_ceil(threads).max(1);
            let (g, l) = std::thread::scope(|sc| {
                let hs: Vec<_> = batch
                    .chunks(chunk)
                    .map(|idx| {
                        let (net, data) = (&net, &data);
                        sc.spawn(move || {
                            let mut g = net.zeros_like();
                            let mut acc = [vec![0.0; net.h], vec![0.0; net.h]];
                            let mut l = 0.0f64;
                            for &i in idx {
                                l += net.backward(&data[i], &mut acc, &mut g) as f64;
                            }
                            (g, l)
                        })
                    })
                    .collect();
                let mut total = net.zeros_like();
                let mut l = 0.0;
                for h in hs {
                    let (g, li) = h.join().unwrap();
                    for (t, x) in total.params_mut().into_iter().zip(g.w1.iter().chain(&g.b1).chain(&g.w2).chain(&g.b2)) {
                        *t += x;
                    }
                    l += li;
                }
                (total, l)
            });
            train_loss += l;
            step += 1;
            let scale = 1.0 / batch.len() as f32;
            let (bc1, bc2) = (1.0 - b1.powi(step), 1.0 - b2.powi(step));
            let gs: Vec<f32> = g.w1.iter().chain(&g.b1).chain(&g.w2).chain(&g.b2).map(|x| x * scale).collect();
            let n_w1b1 = net.w1.len() + net.b1.len();
            for (k, ((p, mk), vk)) in net.params_mut().into_iter().zip(m.params_mut()).zip(v.params_mut()).enumerate() {
                let gk = gs[k];
                *mk = b1 * *mk + (1.0 - b1) * gk;
                *vk = b2 * *vk + (1.0 - b2) * gk * gk;
                *p -= lr * (*mk / bc1) / ((*vk / bc2).sqrt() + eps);
                if k < n_w1b1 {
                    *p = p.clamp(-CLIP_W1, CLIP_W1); // keeps quantised accumulators in i16
                }
            }
        }
        let vl = loss_of(&net, &val, threads);
        eprintln!(
            "epoch {ep}: train {:.6} validation {vl:.6} lr {lr:e} ({:.0}s)",
            train_loss / data.len() as f64,
            te.elapsed().as_secs_f64()
        );
        if vl < best_val {
            best_val = vl;
            net.save(&a[2]);
        }
    }
    if best_val < f32::MAX {
        eprintln!("best validation {best_val:.6}, saved {}", a[2]);
    } else {
        eprintln!("no epochs run, nothing saved");
    }
}
