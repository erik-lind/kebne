# How Kebne was made

Kebne is a chess engine written in Rust, about 2,900 lines of code (blank lines
and comments not counted), with no dependencies beyond Rust's standard library.
It was written by Erik Lind over two days in December 2026.

This document describes the order in which it was built, how each part was
checked, what did not work, and the prior work it rests on. Very little in
Kebne is new. The techniques come from about 70 years of computer chess
research and practice, listed under [Prior work](#prior-work). The code itself
was written for this project; no code was copied from other engines.

## Principles

- **Verify before building on it.** Move generation is checked against
  Stockfish's move counts, the evaluation by a colour-symmetry test, the static
  exchange evaluation by unit tests, and the neural network's fast integer
  inference against a slow floating-point reference.
- **Strength is measured only by games.** A change is adopted only if it wins
  a statistically decided match against the previous version. Changes that
  look sensible but lose are rejected and recorded.
- **Keep it small.** No external crates. A feature has to pay for its lines.

## Code size

| File | Lines | Contents |
|---|---|---|
| `src/board.rs` | 769 | board, make/unmake, hashing, FEN, move generation, perft, SEE, network accumulators |
| `src/search.rs` | 505 | iterative deepening, alpha-beta search, pruning, move ordering, time control |
| `src/bin/train.rs` | 337 | neural network trainer |
| `src/bin/tune.rs` | 314 | Texel tuner for the hand-written evaluation |
| `src/eval.rs` | 284 | hand-written evaluation |
| `src/main.rs` | 234 | UCI protocol, command-line tools |
| `src/attacks.rs` | 197 | magic bitboards, attack tables |
| `src/bin/datagen.rs` | 126 | self-play training data for the network |
| `src/nnue.rs` | 125 | neural network inference |

(Counts from 15 December 2026.)

## How it was built

### Day 1 (14 December 2026)

**1. Board and move generation.** The board is a set of 64-bit bitboards, one
per piece type and colour, plus a mailbox array. Sliding-piece attacks use
magic bitboards; the magic numbers are found once and embedded in the source,
so start-up takes 20 ms. Moves are generated pseudo-legally and checked for
legality after they are made. Positions are hashed with Zobrist keys.

Checked by *perft*: counting all positions reachable in N moves and comparing
with Stockfish's `go perft` (start position depth 6: 119,060,324; "Kiwipete"
depth 5: 193,690,690). Lesson: I first compared against a reference number I
remembered, and the memory was wrong. Reference numbers must come from a
trusted program.

**2. First playing version (v0.1).** Negamax alpha-beta with principal
variation search, iterative deepening, aspiration windows, a transposition
table, quiescence search, null-move pruning, late-move reductions, killer moves
and a history table. The evaluation was material and piece-square tables,
blended between middlegame and endgame (tapered evaluation). The engine talks
UCI, so any chess GUI can use it.

Against Stockfish limited by `UCI_Elo` at 10 s + 0.1 s per game: 56/60 against
`UCI_Elo 2000` and 49.5/60 against `UCI_Elo 2400`. Stockfish calibrates
`UCI_Elo` at longer time controls, so these numbers are only a rough guide.

**3. Static exchange evaluation (v0.2).** SEE estimates the material result of
a capture sequence on one square. Losing captures are now searched after quiet
moves and skipped in quiescence search. Checked with unit positions.

**4. More evaluation, and a failed tuning (v0.3).** New terms: mobility, attacks
on the zone around the king, a bonus for the side to move, supported and
side-by-side pawns, and pawn attacks on pieces. A Texel tuner (logistic
regression of game results on evaluation terms) was written to set the
weights.

The first tuning run used Stockfish games played from deliberately unbalanced
openings. The tuned engine lost **157 Elo** against the old one. The data did
not look like the positions Kebne plays: in those openings, development and
initiative are worth far more than usual. The new terms with hand-set weights
won **+29 Elo** instead and became v0.3. Lesson: training data must come from
positions like the ones the engine will actually see.

**5. Publishing.** The repository was made public under the MIT license.

**6. Pruning (v0.4).** Futility pruning (at low depth, quiet moves that cannot
bring the score up to alpha are skipped). The *improving* heuristic (prune
more when the position got worse over the last two plies) feeds into reverse
futility pruning, late-move pruning and late-move reductions. **+26 Elo** over
2,078 games.

**7. Candidates waiting for tests.** Continuation history (move ordering that
depends on the previous two moves), time management that adapts to
best-move stability and score drops, passed-pawn terms, and weights tuned on
8,000 of Kebne's own games. A quick benchmark found a crash in the
time-management change (a time limit of "infinity" multiplied by more than 1
overflowed). Since then every engine binary goes through a smoke test
(`smoke.sh`) before it may play a match.

### Day 2 (15 December 2026): a neural network evaluation

The hand-written evaluation is replaced by a small neural network of the NNUE
type ("efficiently updatable neural network"), trained from scratch on Kebne's
own games.

**Data.** `datagen` plays Kebne against itself at 5,000 nodes per move from
openings with 8 random moves. It stores quiet positions with the search score
and the final result of the game. About 50 million positions were made
overnight on 7 cores.

**Network.** 768 inputs (piece type x colour x square), a hidden layer of 128
neurons computed twice (once from White's and once from Black's point of view),
clipped ReLU, and one output. About 99,000 weights.

**Training.** `train` is written from scratch: the forward and backward pass,
the Adam optimiser, and multithreading over mini-batches. The loss is the
squared error between the network's predicted winning chance and a blend of
the search score's winning chance (70 %) and the actual game result (30 %).
Checked by numerical gradient tests and a colour-mirror test.

**Inference.** The weights are rounded to 16-bit integers. The hidden layer is
not recomputed for every position: making a move adds and subtracts the
weights of the pieces that moved, and unmaking a move restores the previous
values. Checked against full recomputation over 680,000 moves, including
castling, en passant and promotions. A Python emulator of the integer maths
matches the engine exactly. It showed that a finer scale for the output layer
cut the rounding error from 7.3 to 2.6 centipawns on average. Search speed
with the network is about 2.9 million positions per second on one core, a
little faster than with the hand-written evaluation.

**First results** (100 games each against v0.4):

| Training data | Result |
|---|---|
| 2 million positions | -96 Elo |
| 16 million positions | **+147 Elo** |
| 50 million positions | **+297 Elo** (SPRT passed: 264 wins, 21 losses, 65 draws in 350 games) |

The 50-million-position network became **v0.5**, Kebne's biggest single step:
more than all earlier improvements together. Training it took 9 minutes on 8
cores; generating its data took 11 hours.

**Time management (v0.6).** The engine used to plan a fixed share of its
remaining time per move. Now the planned time grows when the best move keeps
changing between iterations and when the score drops, and shrinks when the best
move is stable. **+7.9 Elo** over 6,908 games: a small gain, so the test needed
many games to decide.

### Lichess

Kebne plays on Lichess as [KebneBot](https://lichess.org/@/KebneBot) through
[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot). It accepts
challenges and never challenges anyone.

## How strength is tested

Matches are played with [fastchess](https://github.com/Disservin/fastchess) at
8 s + 0.08 s per game, from the `8moves_v3` opening book
([official-stockfish/books](https://github.com/official-stockfish/books)).
Each opening is played twice, with colours swapped. A match is stopped by a
sequential probability ratio test (SPRT) as soon as the result is clear enough
to accept or reject "the new version is better" (normalised Elo bounds
[0, 5], 5 % error rates). This testing method is the one Stockfish uses on its
distributed testing framework, Fishtest.

An Elo difference of +26 means the new version scores about 54 %; +100 means
about 64 %.

## Prior work

The [Chess Programming Wiki](https://www.chessprogramming.org) was the main
practical reference for everything below. Many techniques were invented
several times or grew out of practice, so for some there is no single
inventor. Where that is so, the earliest or most cited publication is given.

### Foundations

- Claude E. Shannon, "Programming a Computer for Playing Chess",
  *Philosophical Magazine*, Ser. 7, Vol. 41, No. 314, 1950. Minimax search
  with an evaluation function, and the need to evaluate only quiet positions.
- Alan M. Turing, "Digital Computers Applied to Games", in B. V. Bowden (ed.),
  *Faster Than Thought*, Pitman, 1953.
- Alpha-beta pruning: invented independently by several researchers in the
  1950s; John McCarthy proposed it after Alex Bernstein's chess program was
  shown at the 1956 Dartmouth workshop. Allen Newell, J. C. Shaw and
  Herbert A. Simon, "Chess-Playing Programs and the Problem of Complexity",
  *IBM Journal of Research and Development*, 4(2), 1958. Donald E. Knuth and
  Ronald W. Moore, "An Analysis of Alpha-Beta Pruning", *Artificial
  Intelligence*, 6(4), 1975.

### Board representation

- Zobrist hashing: Albert L. Zobrist, "A New Hashing Method with Application
  for Game Playing", Technical Report 88, University of Wisconsin, 1970.
- Magic bitboards: idea by Lasse Hansen, "Fast(er) bitboard move generator",
  Winboard Forum, 2006. Pradu Kannan, "Magic Move-Bitboard Generation in
  Computer Chess", 2007.
- Perft results for checking move generators: Chess Programming Wiki,
  "Perft Results", with reference counts from Stockfish.

### Search

- Iterative deepening: first mentioned by Adriaan de Groot, *Thought and
  Choice in Chess*, Mouton, 1965. David J. Slate and Lawrence R. Atkin,
  "CHESS 4.5 - The Northwestern University Chess Program", in P. W. Frey
  (ed.), *Chess Skill in Man and Machine*, Springer, 1977.
- Principal variation search: T. Anthony Marsland and Murray Campbell,
  "Parallel Search of Strongly Ordered Game Trees", *ACM Computing Surveys*,
  14(4), 1982, building on John P. Fishburn, "An optimization of alpha-beta
  search", *SIGART Bulletin* 72, 1980.
- Aspiration windows: analysed in Hermann Kaindl, Reza Shams and Helmut
  Horacek, "Minimax Search Algorithms with and without Aspiration Windows",
  *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 13(12),
  1991.
- Quiescence search: described by Shannon (1950); Larry Harris, "The Heuristic
  Search and the Game of Chess. A Study of Quiescence, Sacrifices, and Plan
  Oriented Play", IJCAI 1975.
- Null-move pruning: an early form in Kaissa, Georgy Adelson-Velsky, Vladimir
  Arlazarov and Mikhail Donskoy, "Some Methods of Controlling the Tree Search
  in Chess Programs", *Artificial Intelligence*, 6(4), 1975. Popularised by
  Chrilly Donninger, "Null Move and Deep Search: Selective-Search Heuristics
  for Obtuse Chess Programs", *ICCA Journal*, 16(3), 1993.
- Killer heuristic: Barbara J. Huberman, "A Program to Play Chess End Games",
  PhD thesis, Stanford, 1968. Selim G. Akl and Monroe M. Newborn, "The
  Principal Continuation and the Killer Heuristic", ACM Annual Conference,
  1977.
- History heuristic: Jonathan Schaeffer, "The History Heuristic", *ICCA
  Journal*, 6(3), 1983, and "The History Heuristic and Alpha-Beta Search
  Enhancements in Practice", *IEEE Transactions on Pattern Analysis and
  Machine Intelligence*, 11(11), 1989.
- Static exchange evaluation: Dan and Kathe Spracklen, "An Exchange Evaluator
  for Computer Chess", *BYTE*, 3(11), 1978.
- Futility pruning: Jonathan Schaeffer, *Experiments in Search and
  Knowledge*, PhD thesis, University of Waterloo, 1986. Ernst A. Heinz,
  "Extended Futility Pruning", *ICCA Journal*, 21(2), 1998.
- Late-move reductions: used in various forms for many years; made popular in
  2005 by the engines Fruit (Fabien Letouzey) and Glaurung (Tord Romstad).
  Tord Romstad, "An Introduction to Late Move Reductions".
- Internal iterative reductions: Ed Schröder, in his engine Rebel, 2020
  ("An alternative to IID", CCC forum).
- Reverse futility pruning (static null-move pruning), late-move pruning
  (move-count-based pruning), the *improving* heuristic and continuation
  history: developed in open-source engines, above all
  [Stockfish](https://github.com/official-stockfish/Stockfish), and
  discussed on the CCC forum from about 2010.

### Evaluation and tuning

- Tapered evaluation: already mentioned by Hans Berliner, "On the Construction
  of Evaluation Functions for Large Domains", IJCAI 1979.
- Texel's tuning method: Peter Österlund, "The texel evaluation function
  optimization algorithm", CCC forum, 2014 (a similar method was proposed by
  Miguel A. Ballicora for Gaviota in 2009).
- The logistic link between rating or evaluation difference and expected
  score: Arpad E. Elo, *The Rating of Chessplayers, Past and Present*, Arco,
  1978.

### Neural network evaluation

- Yu Nasu, "Efficiently Updatable Neural-Network-based Evaluation Functions
  for Computer Shogi", Ziosoft Computer Shogi Club, 2018. The NNUE idea: a
  network whose first layer is updated incrementally as pieces move, fast
  enough for alpha-beta search on a CPU.
- NNUE in chess: ported to Stockfish by Nodchip in 2020, first released in
  Stockfish 12 (2020). The 768-input network with two perspectives used here
  is the simplest common form of this design in open-source engines.
- Diederik P. Kingma and Jimmy Ba, "Adam: A Method for Stochastic
  Optimization", ICLR 2015 (arXiv:1412.6980).

### Testing

- Abraham Wald, "Sequential Tests of Statistical Hypotheses", *Annals of
  Mathematical Statistics*, 16(2), 1945.
- Stockfish's testing framework [Fishtest](https://tests.stockfishchess.org),
  which made SPRT testing of every change standard practice in engine
  development.
