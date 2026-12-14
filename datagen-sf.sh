#!/bin/bash
# Training games: Stockfish vs Stockfish with a node limit, UCI notation.
# Usage: datagen-sf.sh ROUNDS NODES BOOK(8moves|uho) [CONCURRENCY]
ROUNDS=$1; NODES=${2:-20000}; BOOK=${3:-8moves}; CONC=${4:-7}
cd "$(dirname "$0")"
if [ "$BOOK" = uho ]; then OPEN="file=books/UHO_Lichess_4852_v1.epd format=epd order=random"
else OPEN="file=books/8moves_v3.pgn format=pgn order=random"; fi
"${FASTCHESS:-fastchess}" -engine cmd="${STOCKFISH:-stockfish}" name=sfA -engine cmd="${STOCKFISH:-stockfish}" name=sfB \
  -each nodes=$NODES option.Hash=16 option.Threads=1 \
  -openings $OPEN -rounds $ROUNDS -games 2 -repeat -concurrency $CONC \
  -draw movenumber=40 movecount=8 score=8 -resign movecount=4 score=1000 \
  -pgnout file=data/sf-n$NODES-$BOOK-$(date +%s).pgn notation=uci 2>&1 | grep -E 'Games|Total Time' | tail -2
