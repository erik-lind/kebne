//! Kebne: a UCI chess engine by Erik Lind. Named after Kebnekaise.

use kebne::board::{perft, Board, STARTPOS};
use kebne::eval;
use kebne::search::{self, Limits, Searcher};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

const NAME: &str = concat!("Kebne ", env!("CARGO_PKG_VERSION"));

const BENCH: [&str; 8] = [
    STARTPOS,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "8/8/4k3/8/2p5/8/B2K4/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
];

fn main() {
    kebne::init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("perft") => {
            let depth: u32 = args[2].parse().unwrap();
            let mut b = Board::from_fen(args.get(3).map(|s| s.as_str()).unwrap_or(STARTPOS)).unwrap();
            let t = Instant::now();
            let n = perft(&mut b, depth);
            let s = t.elapsed().as_secs_f64();
            println!("perft {depth}: {n} nodes in {s:.2}s ({:.1} Mnps)", n as f64 / s / 1e6);
            return;
        }
        Some("magics") => {
            kebne::attacks::dump_magics();
            return;
        }
        Some("eval") => {
            // kebne eval NETFILE|- FEN...   static evaluation (side to move's view)
            if args[2] != "-" {
                kebne::nnue::load(&args[2]).unwrap();
            }
            let b = Board::from_fen(&args[3..].join(" ")).unwrap();
            println!("{}", kebne::eval::evaluate(&b));
            return;
        }
        Some("nncheck") => {
            // kebne nncheck NET [GAMES]: incremental accumulators == full refresh along
            // random games (with make/unmake), including castling, ep and promotions
            kebne::nnue::load(&args[2]).unwrap();
            let net = kebne::nnue::net().unwrap();
            let games: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = move |n: usize| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng % n as u64) as usize
            };
            let (mut checked, mut kinds) = (0u64, [0u64; 4]); // captures, ep, castles, promos
            for _ in 0..games {
                let mut b = Board::startpos();
                for _ply in 0..300 {
                    let moves = b.legal_moves();
                    if moves.is_empty() || b.halfmove >= 100 {
                        break;
                    }
                    // try every move once (make, check, unmake), then play a random one
                    for &m in &moves {
                        b.make(m);
                        let inc = net.evaluate(&b);
                        let full = {
                            let mut c = b.clone();
                            c.nn_refresh();
                            net.evaluate(&c)
                        };
                        assert_eq!(inc, full, "mismatch after {} in {}", m.uci(), b.fen());
                        b.unmake();
                        checked += 1;
                        if m.is_capture() { kinds[0] += 1; }
                        if m.flags() == kebne::board::EP { kinds[1] += 1; }
                        if m.flags() == kebne::board::KCASTLE || m.flags() == kebne::board::QCASTLE { kinds[2] += 1; }
                        if m.is_promo() { kinds[3] += 1; }
                    }
                    // and the accumulator after unmaking must equal the one before
                    let mut c = b.clone();
                    c.nn_refresh();
                    assert_eq!(b.nn_top(), c.nn_top(), "drift at {}", b.fen());
                    b.make(moves[next(moves.len())]);
                }
            }
            println!("nncheck ok: {checked} moves (captures {}, ep {}, castles {}, promotions {})", kinds[0], kinds[1], kinds[2], kinds[3]);
            return;
        }
        Some("bench") => {
            bench(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10));
            return;
        }
        _ => {}
    }
    uci_loop();
}

fn bench(depth: i32) {
    kebne::nnue::use_embedded();
    let stop = Arc::new(AtomicBool::new(false));
    let mut s = Searcher::new(16, stop);
    s.silent = true;
    let t = Instant::now();
    let mut nodes = 0;
    for fen in BENCH {
        let mut b = Board::from_fen(fen).unwrap();
        s.new_game();
        let (m, score) = s.go(&mut b, &Limits { depth: Some(depth), ..Default::default() });
        nodes += s.nodes();
        println!("{:>6} {:>7} {:>10}  {fen}", m.uci(), score, s.nodes());
    }
    let secs = t.elapsed().as_secs_f64();
    println!("bench depth {depth}: {nodes} nodes {:.2}s {:.0} nps", secs, nodes as f64 / secs);
}

fn uci_loop() {
    let stop = Arc::new(AtomicBool::new(false));
    let searching = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<String>();
    {
        let stop = stop.clone();
        let searching = searching.clone();
        std::thread::spawn(move || {
            for line in io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                let cmd = line.trim().to_string();
                match cmd.as_str() {
                    "stop" => stop.store(true, Ordering::Relaxed),
                    "isready" if searching.load(Ordering::Relaxed) => {
                        println!("readyok");
                        continue;
                    }
                    "quit" => stop.store(true, Ordering::Relaxed),
                    _ => {}
                }
                if tx.send(cmd.clone()).is_err() || cmd == "quit" {
                    break;
                }
            }
            let _ = tx.send("quit".into());
        });
    }

    kebne::nnue::use_embedded();
    let mut hash_mb = 64;
    let mut s = Searcher::new(hash_mb, stop.clone());
    let mut b = Board::startpos();
    for line in rx {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("uci") => {
                println!("id name {NAME}");
                println!("id author Erik Lind");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 1");
                let default = if kebne::nnue::has_embedded() { "<embedded>" } else { "<none>" };
                println!("option name EvalFile type string default {default}");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("ucinewgame") => s.new_game(),
            Some("setoption") => {
                // setoption name Hash value 128
                if let (Some(ni), Some(vi)) = (t.iter().position(|&x| x == "name"), t.iter().position(|&x| x == "value")) {
                    let name = t[ni + 1..vi].join(" ").to_lowercase();
                    if name == "evalfile" {
                        let what = t[vi + 1..].join(" ");
                        match kebne::nnue::select(&what) {
                            Ok(m) => println!("info string using {m}"),
                            Err(e) => println!("info string EvalFile error: {e}"),
                        }
                        b.nn_refresh();
                    }
                    if name == "hash" {
                        if let Ok(mb) = t[vi + 1].parse::<usize>() {
                            hash_mb = mb.clamp(1, 4096);
                            s.tt = search::Tt::new(hash_mb);
                        }
                    }
                }
            }
            Some("position") => {
                if let Some(nb) = parse_position(&t) {
                    b = nb;
                }
            }
            Some("go") => {
                let l = parse_go(&t);
                stop.store(false, Ordering::Relaxed);
                searching.store(true, Ordering::Relaxed);
                let (m, _) = s.go(&mut b, &l);
                searching.store(false, Ordering::Relaxed);
                println!("bestmove {}", m.uci());
            }
            Some("eval") => println!("eval {} cp (side to move), phase {}", eval::evaluate(&b), eval::phase(&b)),
            Some("d") => println!("{}", b.fen()),
            Some("quit") => break,
            _ => {}
        }
        io::stdout().flush().ok();
    }
}

fn parse_position(t: &[&str]) -> Option<Board> {
    let (mut b, i) = match t.get(1).copied() {
        Some("startpos") => (Board::startpos(), 2),
        Some("fen") => {
            let end = t.iter().position(|&x| x == "moves").unwrap_or(t.len());
            let fen = t[2..end].join(" ");
            (Board::from_fen(&fen).ok()?, end)
        }
        _ => return None,
    };
    if t.get(i) == Some(&"moves") {
        for mv in &t[i + 1..] {
            let m = b.parse_uci_move(mv)?;
            b.make(m);
        }
    }
    Some(b)
}

fn parse_go(t: &[&str]) -> Limits {
    let mut l = Limits::default();
    let num = |i: usize| t.get(i + 1).and_then(|s| s.parse::<i64>().ok()).unwrap_or(0).max(0) as u64;
    for (i, &w) in t.iter().enumerate() {
        match w {
            "wtime" => l.wtime = Some(num(i)),
            "btime" => l.btime = Some(num(i)),
            "winc" => l.winc = num(i),
            "binc" => l.binc = num(i),
            "movestogo" => l.movestogo = Some(num(i)),
            "movetime" => l.movetime = Some(num(i)),
            "depth" => l.depth = Some(num(i) as i32),
            "nodes" => l.nodes = Some(num(i)),
            "infinite" => l.infinite = true,
            _ => {}
        }
    }
    l
}
