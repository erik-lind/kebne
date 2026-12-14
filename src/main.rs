mod attacks;
mod board;

use board::{perft, Board};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 && args[1] == "perft" {
        let depth: u32 = args[2].parse().unwrap();
        let fen = args.get(3).map(|s| s.as_str()).unwrap_or(board::STARTPOS);
        let mut b = Board::from_fen(fen).unwrap();
        let t = Instant::now();
        let n = perft(&mut b, depth);
        let s = t.elapsed().as_secs_f64();
        println!("perft {depth}: {n} nodes in {s:.2}s ({:.1} Mnps)", n as f64 / s / 1e6);
    }
    if args.len() >= 3 && args[1] == "divide" {
        let depth: u32 = args[2].parse().unwrap();
        let fen = args.get(3).map(|s| s.as_str()).unwrap_or(board::STARTPOS);
        let mut b = Board::from_fen(fen).unwrap();
        for m in b.legal_moves() {
            b.make(m);
            let n = if depth > 1 { perft(&mut b, depth - 1) } else { 1 };
            b.unmake();
            println!("{}: {}", m.uci(), n);
        }
    }
}
