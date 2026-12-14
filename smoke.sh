#!/bin/bash
# Quick crash test of an engine binary before spending hours on games.
# Usage: smoke.sh BIN   (exit 0 = ok)
BIN=$1
fail() { echo "SMOKE FAIL ($BIN): $1"; exit 1; }
"$BIN" bench 10 2>&1 | grep -q "^bench depth 10" || fail "bench"
printf 'uci\nisready\nposition startpos moves e2e4 e7e5\ngo depth 10\n' | (cat; sleep 3; echo quit) | "$BIN" 2>&1 | grep -q "^bestmove" || fail "go depth"
(printf 'position startpos\ngo infinite\n'; sleep 1; printf 'stop\n'; sleep 0.3; echo quit) | "$BIN" 2>&1 | grep -q "^bestmove" || fail "go infinite + stop"
printf 'position startpos\ngo wtime 3000 btime 3000 winc 30 binc 30\n' | (cat; sleep 1; echo quit) | "$BIN" 2>&1 | grep -q "^bestmove" || fail "timed go"
printf 'position fen 8/8/8/8/8/5k2/8/5K1q w - - 0 1\ngo movetime 200\n' | (cat; sleep 0.5; echo quit) | "$BIN" 2>&1 | grep -q "^bestmove" || fail "lost position"
echo "smoke ok: $BIN"
