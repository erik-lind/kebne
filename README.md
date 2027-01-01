# Kebne

A UCI chess engine written in Rust. Named after Kebnekaise, the highest
mountain in Sweden. Started 2026-12-14 by Erik Lind.

**Small by design:** about 2,900 lines of code in total, with zero
dependencies beyond Rust's standard library. That includes the engine, its
Texel tuner, and its own neural-network trainer and data generator. The move
generator, every search technique and the network maths are written out in this
repository.

**On Lichess:** the games of [KebneBot](https://lichess.org/@/KebneBot) are there to
look at. The bot is on now and then, not always. When it is online, you can
challenge it to a standard game from 30 seconds to 30 minutes, casual or rated
(a free Lichess account is needed).

How it was made, with references to the research it builds on:
[docs/how-it-was-made.md](docs/how-it-was-made.md).

## Build and run

    cargo build --release
    ./target/release/kebne            # speaks UCI on stdin/stdout

Each change is built and tested on Linux and Windows. It should build on a Mac too, but that has not been tested.

Use it from any UCI GUI (Cute Chess, Arena, En Croissant, ...) or a match
runner such as fastchess.

UCI options: `Hash` (MB, default 64); `EvalFile`: `<embedded>` (default, the
network built into the binary), `<none>` (the hand-written evaluation) or the path
of a network file. Single-threaded.

Command-line extras:

    kebne perft DEPTH [FEN]           # count leaf nodes (move generator check)
    kebne bench [DEPTH]               # fixed search on a few positions, prints nps

## How it works

- `src/attacks.rs` magic bitboards (magics embedded), leaper tables
- `src/board.rs`   board, make/unmake, Zobrist hashing, FEN, pseudo-legal movegen, perft, SEE
- `src/eval.rs`    linear tapered evaluation: material, piece-square tables, mobility,
                   pawn structure, rooks, king shield and king-zone attacks, tempo.
                   Written as features x weights so it can be Texel-tuned.
- `src/search.rs`  iterative deepening, aspiration windows, PVS, transposition table,
                   quiescence search with hash table and SEE pruning, null-move pruning, reverse futility
                   pruning, futility pruning, late-move reductions and pruning, IIR, killers, history,
                   correction history (pawn structure x side to move)
- `src/main.rs`    UCI loop
- `src/nnue.rs`    neural-network evaluation (NNUE): 768 -> 256 x 2 -> 1 of 8, by piece count, int16,
                   incrementally updated in make/unmake. The net in `nets/default.bin`
                   is embedded at build time; the hand-written evaluation remains as
                   a fallback.
- `src/bin/datagen.rs` self-play positions with search scores, for training
- `src/bin/train.rs` network trainer (Adam, multithreaded, no libraries)
- `src/bin/tune.rs` Texel tuner (logistic loss over quiet positions from PGN files)

## Testing

`cargo test --release` runs a perft suite (start position, Kiwipete and others,
checked against Stockfish), a magic-bitboard check, SEE tests and an evaluation
symmetry test.

Strength is measured with [fastchess](https://github.com/Disservin/fastchess).
The scripts expect `fastchess` and `stockfish` on PATH (or set `FASTCHESS` /
`STOCKFISH`) and opening books in `books/` (from official-stockfish/books):

- `./sprt.sh NEW OLD` A/B test of two binaries (SPRT, normalized bounds [0, 5])
- `./gauntlet-sf.sh BIN ELO GAMES [TC]` match against Stockfish with `UCI_Elo`
- `./datagen-self.sh BIN ROUNDS [NODES]` self-play games for tuning

## Results

SPRT = fastchess, 8+0.08 s, 8moves_v3 openings, normalized bounds [0, 5].

| Version | Change | Result |
|---|---|---|
| v0.1 | first complete engine | vs Stockfish UCI_Elo 2400 at 10+0.1: 49.5/60 |
| v0.2 | SEE (capture ordering, qsearch pruning) | adopted |
| v0.3 | mobility tables, king attack, tempo, supported/phalanx pawns, pawn threats (hand-set weights) | vs v0.2: +29.3 +/- 15.6 Elo, 1080 games |
| v0.4 | futility pruning of quiet moves; "improving" heuristic in RFP, LMP and LMR | vs v0.3: +26.0 +/- 10.7 Elo, 2078 games |
| v0.5 | neural-network evaluation (net kebne-1, trained on 50M positions of v0.4 self-play) | vs v0.4: +297.5 +/- 39.0 Elo, 350 games |
| v0.6 | time management: think longer when the best move keeps changing or the score drops | vs v0.5: +7.9 +/- 5.1 Elo, 6908 games |
| v0.7 | network kebne-2: same size, trained on 70M positions of v0.5 self-play | vs v0.6: +123.9 +/- 23.6 Elo, 526 games |
| v0.8 | network kebne-3: 256 hidden units (was 128), trained on 61M positions of v0.7 self-play | vs v0.7: +8.4 +/- 5.6 Elo, 7598 games |
| v0.9 | correction history: the static evaluation corrected by what search found for the same pawn structure and side to move | vs v0.8: +19.2 +/- 8.6 Elo, 2534 games |
| v0.10 | SEE pruning at low depth: quiet moves and losing captures that lose material are skipped | vs v0.9: +52.4 +/- 14.5 Elo, 936 games |
| v0.11 | hash table in the quiescence search too; static evaluations kept in it | vs v0.10: +19.6 +/- 8.5 Elo, 2364 games |
| v0.12 | quiescence search: a stored score, where its bound allows, instead of the static evaluation | vs v0.11: +9.1 +/- 5.5 Elo, 5614 games |
| v0.13 | correction history also for each side's pieces, at half weight | vs v0.12: +6.9 +/- 4.6 Elo, 7874 games |
| v0.14 | larger history bonus for the quiet move that cuts off: 16 d² + 128 d, at most 2000 (was d², at most 1200) | vs v0.13: +13.7 +/- 6.9 Elo, 3394 games |
| v0.15 | a quiet move's history also knows whether enemy pawns attack its squares, and is kept for each pawn structure too (the mean of two tables) | vs v0.14: +9.4 +/- 5.6 Elo, 5432 games |
| v0.16 | network kebne-5: eight output layers instead of one, chosen by the number of pieces on the board; the data and size of kebne-3 | vs v0.15: +14.0 +/- 7.3 Elo, 3672 games |
| (rejected) | Texel weights tuned on Stockfish games from unbalanced (UHO) openings | vs v0.2: -157 +/- 36 Elo |
| (rejected) | continuation history (1 and 2 plies back) in move ordering and LMR | vs v0.5: -2.6 +/- 7.5 Elo, 3400 games, stopped undecided (not worth the code) |
| (rejected) | singular extensions | vs v0.7: -1.5 +/- 8.3 Elo, 2600 games, stopped undecided |
| (rejected) | stored scores as in v0.12, but in the main search (for reverse futility, null move and futility pruning) | vs v0.11: -117 +/- 56 Elo, 86 games |
| (rejected) | network of the v0.8 data with 128 hidden units | vs v0.7: -1.0 +/- 5.4 Elo, 8000 games, undecided |
| (rejected) | network kebne-4: 256 hidden units, 62.7M positions of v0.8 self-play | vs v0.8: -4.1 +/- 5.9 Elo, 6468 games, H0 |
| (rejected) | capture history in the ordering of captures | vs v0.15: -12.9 +/- 8.4 Elo, 2186 games, H0 (400 faster games had said +19 +/- 21) |

Stockfish's `UCI_Elo` is calibrated at longer time controls, so the v0.1 number
is only a rough guide.

Lesson from the rejected tune: the training positions must look like the
positions the engine actually plays. The network was therefore trained on
Kebne's own self-play games from balanced openings.

## License

MIT, see `LICENSE`.
