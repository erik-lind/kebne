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
