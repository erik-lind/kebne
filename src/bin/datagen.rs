//! Self-play data for training a neural evaluation.
//!
//! Usage: datagen OUT.txt THREADS GAMES [NODES] [SEED] [EVAL]
//! EVAL: <embedded> (default, the built-in net), <none> (hand-written eval) or a net file.
//!
//! Each game starts with 8 random plies from the start position (rejected if the
//! position is already lopsided), then Kebne plays itself at a fixed node count.
//! Every quiet position (not in check, best move not a capture or promotion) is written
//! as `FEN | score | result`, score in centipawns from White's view, result 1 / 0.5 / 0
//! for White. Games are adjudicated: a win when |score| > 2000 for 4 plies in a row, a
//! draw after move 40 when |score| <= 10 for 10 plies in a row.

use kebne::board::{Board, Move};
use kebne::eval::insufficient_material;
use kebne::search::{Limits, Searcher, MATE};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const RANDOM_PLIES: usize = 8;
const MAX_OPENING_SCORE: i32 = 300;
const MATE_BOUND: i32 = MATE - 1000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn search(s: &mut Searcher, b: &mut Board, nodes: u64) -> (Move, i32) {
    let l = Limits { nodes: Some(nodes), ..Default::default() };
    s.go(b, &l)
}

/// Play one game; returns the recorded (fen, white score) pairs and the result for White.
fn play_game(s: &mut Searcher, rng: &mut Rng, nodes: u64) -> Option<(Vec<(String, i32)>, f32)> {
    let mut b = Board::startpos();
    for _ in 0..RANDOM_PLIES {
        let moves = b.legal_moves();
        if moves.is_empty() {
            return None;
        }
        b.make(moves[rng.below(moves.len())]);
    }
    s.new_game();
    let (_, sc) = search(s, &mut b, nodes);
    if b.legal_moves().is_empty() || sc.abs() > MAX_OPENING_SCORE {
        return None;
    }
    let mut out = Vec::new();
    let (mut win_run, mut draw_run) = (0, 0);
    for ply in 0.. {
        let moves = b.legal_moves();
        if moves.is_empty() {
            let white_to_move = b.side == 0;
            let result = if b.in_check() { if white_to_move { 0.0 } else { 1.0 } } else { 0.5 };
            return Some((out, result));
        }
        if b.halfmove >= 100 || b.is_repetition() || insufficient_material(&b) || ply >= 400 {
            return Some((out, 0.5));
        }
        let (mv, score) = search(s, &mut b, nodes);
        let white = if b.side == 0 { score } else { -score };
        if !b.in_check() && !mv.is_capture() && !mv.is_promo() && score.abs() < MATE_BOUND {
            out.push((b.fen(), white));
        }
        win_run = if white.abs() > 2000 { win_run + 1 } else { 0 };
        draw_run = if white.abs() <= 10 { draw_run + 1 } else { 0 };
        if win_run >= 4 {
            return Some((out, if white > 0 { 1.0 } else { 0.0 }));
        }
        if ply >= 80 && draw_run >= 10 {
            return Some((out, 0.5));
        }
        b.make(mv);
    }
    unreachable!()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: datagen OUT.txt THREADS GAMES [NODES] [SEED] [EVAL]");
        std::process::exit(1);
    }
    let out = &a[1];
    let threads: usize = a[2].parse().unwrap();
    let games: u64 = a[3].parse().unwrap();
    let nodes: u64 = a.get(4).map_or(5000, |s| s.parse().unwrap());
    let seed: u64 = a.get(5).map_or_else(
        || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64,
        |s| s.parse().unwrap(),
    );
    kebne::init();
    match kebne::nnue::select(a.get(6).map_or("<embedded>", |s| s.as_str())) {
        Ok(m) => eprintln!("datagen: evaluation = {m}"),
        Err(e) => {
            eprintln!("datagen: {e}");
            std::process::exit(1);
        }
    }
    let file = OpenOptions::new().create(true).append(true).open(out).expect("open output");
    let w = Arc::new(Mutex::new(BufWriter::new(file)));
    let done = Arc::new(AtomicU64::new(0));
    let positions = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let (w, done, positions) = (w.clone(), done.clone(), positions.clone());
            std::thread::spawn(move || {
                let mut s = Searcher::new(16, Arc::new(AtomicBool::new(false)));
                s.silent = true;
                let mut rng = Rng(seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t as u64 + 1)) | 1);
                while done.load(Ordering::Relaxed) < games {
                    let Some((pos, result)) = play_game(&mut s, &mut rng, nodes) else { continue };
                    let mut text = String::new();
                    for (fen, sc) in &pos {
                        text.push_str(&format!("{fen} | {sc} | {result:.1}\n"));
                    }
                    w.lock().unwrap().write_all(text.as_bytes()).unwrap();
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    let p = positions.fetch_add(pos.len() as u64, Ordering::Relaxed) + pos.len() as u64;
                    if n % 200 == 0 {
                        let secs = start.elapsed().as_secs_f64();
                        eprintln!("{n} games, {p} positions, {:.0} pos/s", p as f64 / secs);
                        w.lock().unwrap().flush().unwrap();
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    w.lock().unwrap().flush().unwrap();
    eprintln!(
        "done: {} games, {} positions in {:.0}s",
        done.load(Ordering::Relaxed),
        positions.load(Ordering::Relaxed),
        start.elapsed().as_secs_f64()
    );
}
