#!/bin/bash
# Kebne vs Stockfish at a limited Elo. Usage: gauntlet-sf.sh ENGINE_BIN ELO GAMES [TC]
BIN=$1; ELO=$2; GAMES=${3:-40}; TC=${4:-10+0.1}
cd "$(dirname "$0")"
"${FASTCHESS:-fastchess}" -engine cmd="$BIN" name="$(basename "$BIN")" \
  -engine cmd="${STOCKFISH:-stockfish}" name=sf$ELO option.UCI_LimitStrength=true option.UCI_Elo=$ELO \
  -each tc=$TC option.Hash=32 option.Threads=1 \
  -openings file=books/8moves_v3.pgn format=pgn order=random \
  -rounds $((GAMES/2)) -games 2 -repeat -concurrency 6 -recover \
  -pgnout file=matches/$(basename "$BIN")-sf$ELO.pgn 2>&1 | grep -E 'Elo|Games|Results|Ptnml|LOS|DrawRatio' | tail -8
