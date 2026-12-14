# Kebne — a UCI chess engine by Erik Lind

Named after Kebnekaise. Rust, no dependencies. Started 2026-12-14.

- `src/attacks.rs` magic bitboards (found at startup), leaper tables
- `src/board.rs`   board, make/unmake, zobrist, FEN, pseudo-legal movegen, perft
- `src/eval.rs`    linear tapered eval (material, PST, mobility, pawns, rooks, king shield);
                   written as features x weights so it can be Texel-tuned
- `src/search.rs`  iterative deepening, aspiration, PVS, TT, qsearch, null move, RFP,
                   LMR, LMP, IIR, killers, history
- `src/main.rs`    UCI loop; `kebne perft D [FEN]`, `kebne bench [D]`

Testing: `cargo test --release` (perft suite, magic check, eval symmetry).
Matches: fastchess (~/bin, built from ~/src/fastchess), books in books/ (not in git),
`./gauntlet-sf.sh BIN ELO GAMES [TC]` plays Stockfish with UCI_Elo. Results in matches/.
Snapshot binaries as kebne-vX.Y for A/B tests.

## Results (honest scoreboard)

SPRT = fastchess, 8+0.08 s, 8moves_v3 openings, normalized bounds [0, 5].

| Version | Change | Result |
|---|---|---|
| v0.1 | first complete engine | vs Stockfish UCI_Elo 2400 at 10+0.1: 49.5/60 |
| v0.2 | SEE (capture ordering, qsearch pruning) | adopted |
| v0.3 | mobility tables, king attack, tempo, supported/phalanx pawns, pawn threats (hand-set weights) | vs v0.2: +29.3 +/- 15.6 Elo, 1080 games (stopped at LLR 1.62) |
| (rejected) | Texel weights tuned on Stockfish games from unbalanced (UHO) openings | vs v0.2: -157 +/- 36 Elo |

Lesson from the rejected tune: the training positions must look like the positions the
engine actually plays. Next: tune on Kebne self-play from balanced openings, with a
quiescence filter (`datagen-self.sh`, `src/bin/tune.rs`).
