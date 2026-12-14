//! Kebne chess engine library (the UCI binary is src/main.rs, the tuner src/bin/tune.rs).
pub mod attacks;
pub mod board;
pub mod eval;
pub mod nnue;
pub mod search;
pub mod tuned;

/// Build all lazily initialised tables now, so the first search is not charged for it.
pub fn init() {
    attacks::tables();
    board::zobrist();
    eval::weights();
    let b = board::Board::startpos();
    eval::evaluate(&b);
}
