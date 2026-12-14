//! Texel tuner for Kebne's linear evaluation.
//!
//! Usage: tune OUT.rs EPOCHS GAMES.pgn [MORE.pgn ...]
//!
//! Reads games in UCI notation (fastchess -pgnout notation=uci), keeps quiet
//! positions (side to move not in check, the move played is not a capture or
//! promotion, past the opening), labels each with the game result, and fits
//! all weights to minimise mean (result - sigmoid(K * eval))^2.
//! Writes the weights as Rust source for src/tuned.rs.

use kebne::board::{Board, STARTPOS};
use kebne::eval::{self, Acc, N_PARAMS, PHASE_MAX};
use std::fs;
use std::io::Write;
use std::time::Instant;

struct Trace {
    c: Vec<i32>,
    touched: Vec<usize>,
}

impl Acc for Trace {
    fn add(&mut self, idx: usize, n: i32) {
        if n == 0 {
            return;
        }
        if self.c[idx] == 0 {
            self.touched.push(idx);
        }
        self.c[idx] += n;
    }
}

struct Pos {
    start: usize,
    len: usize,
    mg_w: f64, // phase / 24
    result: f64,
}

struct Data {
    pos: Vec<Pos>,
    feats: Vec<(u16, i16)>,
}

fn parse_games(text: &str, train: &mut Data, valid: &mut Data, skip_plies: usize) -> (usize, usize) {
    let mut trace = Trace { c: vec![0; N_PARAMS], touched: Vec::new() };
    let (mut games, mut bad) = (0, 0);
    for game in text.split("\n[Event ").filter(|g| !g.trim().is_empty()) {
        let mut result = None;
        let mut fen = STARTPOS.to_string();
        let mut moves_text = String::new();
        for line in game.lines() {
            let l = line.trim();
            if l.starts_with("[Result ") {
                result = match l {
                    _ if l.contains("\"1-0\"") => Some(1.0),
                    _ if l.contains("\"0-1\"") => Some(0.0),
                    _ if l.contains("\"1/2-1/2\"") => Some(0.5),
                    _ => None,
                };
            } else if l.starts_with("[FEN ") {
                fen = l.trim_start_matches("[FEN \"").trim_end_matches("\"]").to_string();
            } else if !l.starts_with('[') && !l.ends_with(']') {
                moves_text.push_str(l);
                moves_text.push(' ');
            }
        }
        let Some(result) = result else { continue };
        // strip {comments}
        let mut clean = String::new();
        let mut depth = 0;
        for ch in moves_text.chars() {
            match ch {
                '{' => depth += 1,
                '}' => depth -= 1,
                _ if depth == 0 => clean.push(ch),
                _ => {}
            }
        }
        let Ok(mut b) = Board::from_fen(&fen) else { bad += 1; continue };
        games += 1;
        let data: &mut Data = if games % 10 == 0 { &mut *valid } else { &mut *train };
        for (ply, tok) in clean
            .split_whitespace()
            .filter(|t| !t.ends_with('.') && !["1-0", "0-1", "1/2-1/2", "*"].contains(t))
            .enumerate()
        {
            let Some(m) = b.parse_uci_move(tok) else {
                bad += 1;
                break;
            };
            if ply >= skip_plies && !b.in_check() && !m.is_capture() && !m.is_promo() {
                for &i in &trace.touched {
                    trace.c[i] = 0;
                }
                trace.touched.clear();
                eval::evaluate_with(&b, &mut trace);
                let start = data.feats.len();
                for &i in &trace.touched {
                    if trace.c[i] != 0 {
                        data.feats.push((i as u16, trace.c[i] as i16));
                    }
                }
                data.pos.push(Pos {
                    start,
                    len: data.feats.len() - start,
                    mg_w: eval::phase(&b) as f64 / PHASE_MAX as f64,
                    result,
                });
            }
            b.make(m);
        }
    }
    (games, bad)
}

#[inline]
fn eval_pos(p: &Pos, feats: &[(u16, i16)], w: &[[f64; 2]]) -> f64 {
    let (mut mg, mut eg) = (0.0, 0.0);
    for &(i, c) in &feats[p.start..p.start + p.len] {
        mg += w[i as usize][0] * c as f64;
        eg += w[i as usize][1] * c as f64;
    }
    mg * p.mg_w + eg * (1.0 - p.mg_w)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

const THREADS: usize = 8;

fn loss(d: &Data, w: &[[f64; 2]], k: f64) -> f64 {
    let chunk = d.pos.len().div_ceil(THREADS);
    let total: f64 = std::thread::scope(|s| {
        let hs: Vec<_> = d
            .pos
            .chunks(chunk)
            .map(|ps| {
                s.spawn(move || {
                    ps.iter().map(|p| (p.result - sigmoid(k * eval_pos(p, &d.feats, w))).powi(2)).sum::<f64>()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    total / d.pos.len() as f64
}

fn gradient(d: &Data, w: &[[f64; 2]], k: f64) -> Vec<[f64; 2]> {
    let chunk = d.pos.len().div_ceil(THREADS);
    let parts: Vec<Vec<[f64; 2]>> = std::thread::scope(|s| {
        let hs: Vec<_> = d
            .pos
            .chunks(chunk)
            .map(|ps| {
                s.spawn(move || {
                    let mut g = vec![[0.0; 2]; N_PARAMS];
                    for p in ps {
                        let sg = sigmoid(k * eval_pos(p, &d.feats, w));
                        let e = 2.0 * (sg - p.result) * sg * (1.0 - sg) * k;
                        for &(i, c) in &d.feats[p.start..p.start + p.len] {
                            g[i as usize][0] += e * c as f64 * p.mg_w;
                            g[i as usize][1] += e * c as f64 * (1.0 - p.mg_w);
                        }
                    }
                    g
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let n = d.pos.len() as f64;
    let mut g = vec![[0.0; 2]; N_PARAMS];
    for part in parts {
        for i in 0..N_PARAMS {
            g[i][0] += part[i][0] / n;
            g[i][1] += part[i][1] / n;
        }
    }
    g
}

fn best_k(d: &Data, w: &[[f64; 2]]) -> f64 {
    // golden-section search on [0.0005, 0.02]
    let (mut a, mut b) = (0.0005f64, 0.02f64);
    let gr = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..40 {
        let c = b - gr * (b - a);
        let e = a + gr * (b - a);
        if loss(d, w, c) < loss(d, w, e) { b = e } else { a = c }
    }
    (a + b) / 2.0
}

fn write_weights(path: &str, w: &[[f64; 2]], note: &str) {
    let mut s = String::new();
    s.push_str("//! Tuned evaluation weights, generated by src/bin/tune.rs. Do not edit by hand.\n");
    s.push_str(&format!("//! {note}\n\n"));
    s.push_str(&format!("pub const TUNED: [[i32; 2]; {}] = [\n", w.len()));
    for (i, x) in w.iter().enumerate() {
        s.push_str(&format!("    [{}, {}],", x[0].round() as i32, x[1].round() as i32));
        s.push_str(if i % 8 == 7 { "\n" } else { "" });
    }
    s.push_str("\n];\n");
    fs::File::create(path).unwrap().write_all(s.as_bytes()).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: tune OUT.rs EPOCHS GAMES.pgn [...]");
        std::process::exit(2);
    }
    let out = &args[1];
    let epochs: usize = args[2].parse().unwrap();
    let t0 = Instant::now();
    let mut d = Data { pos: Vec::new(), feats: Vec::new() };
    let mut val = Data { pos: Vec::new(), feats: Vec::new() };
    for f in &args[3..] {
        let text = fs::read_to_string(f).expect("read pgn");
        let (g, bad) = parse_games(&text, &mut d, &mut val, 16);
        eprintln!("{f}: {g} games, {bad} problems, {} + {} positions so far", d.pos.len(), val.pos.len());
    }
    eprintln!(
        "loaded {} training + {} validation positions, {} features, in {:.1}s",
        d.pos.len(),
        val.pos.len(),
        d.feats.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut w: Vec<[f64; 2]> = eval::weights().iter().map(|x| [x[0] as f64, x[1] as f64]).collect();
    let k = best_k(&d, &w);
    let start_loss = loss(&d, &w, k);
    let start_val = loss(&val, &w, k);
    eprintln!("K = {k:.5}, start loss {start_loss:.6}, validation {start_val:.6}");
    let mut best_w = w.clone();
    let mut best_val = start_val;
    let mut best_ep = 0;

    // Adam
    let (lr, b1, b2, eps) = (1.0f64, 0.9f64, 0.999f64, 1e-8f64);
    let mut m = vec![[0.0f64; 2]; N_PARAMS];
    let mut v = vec![[0.0f64; 2]; N_PARAMS];
    for ep in 1..=epochs {
        let g = gradient(&d, &w, k);
        for i in 0..N_PARAMS {
            for j in 0..2 {
                m[i][j] = b1 * m[i][j] + (1.0 - b1) * g[i][j];
                v[i][j] = b2 * v[i][j] + (1.0 - b2) * g[i][j] * g[i][j];
                let mh = m[i][j] / (1.0 - b1.powi(ep as i32));
                let vh = v[i][j] / (1.0 - b2.powi(ep as i32));
                w[i][j] -= lr * mh / (vh.sqrt() + eps);
            }
        }
        if ep % 50 == 0 || ep == epochs {
            let vl = loss(&val, &w, k);
            if vl < best_val {
                best_val = vl;
                best_w = w.clone();
                best_ep = ep;
            }
            if ep % 100 == 0 || ep == epochs {
                eprintln!(
                    "epoch {ep}: loss {:.6} validation {vl:.6} ({:.0}s)",
                    loss(&d, &w, k),
                    t0.elapsed().as_secs_f64()
                );
            }
        }
    }
    let end_loss = loss(&d, &best_w, k);
    eprintln!("best validation {best_val:.6} at epoch {best_ep}");
    write_weights(
        out,
        &best_w,
        &format!(
            "{} positions, K {k:.5}, loss {start_loss:.6} -> {end_loss:.6}, validation {start_val:.6} -> {best_val:.6} (epoch {best_ep} of {epochs})",
            d.pos.len()
        ),
    );
    eprintln!("wrote {out}");
}
