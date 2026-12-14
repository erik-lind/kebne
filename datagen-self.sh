#!/bin/bash
# Training games: Kebne self-play with a node limit, balanced openings, UCI notation.
# Usage: datagen-self.sh ENGINE_BIN ROUNDS [NODES] [CONCURRENCY]
BIN=$1; ROUNDS=$2; NODES=${3:-20000}; CONC=${4:-7}
cd "$(dirname "$0")"
$HOME/bin/fastchess -engine cmd="$BIN" name=selfA -engine cmd="$BIN" name=selfB \
  -each nodes=$NODES option.Hash=16 \
  -openings file=books/8moves_v3.pgn format=pgn order=random -rounds $ROUNDS -games 2 -repeat \
  -concurrency $CONC -draw movenumber=40 movecount=8 score=8 -resign movecount=4 score=1000 \
  -pgnout file=data/self-$(basename "$BIN")-n$NODES-$(date +%s).pgn notation=uci \
  > data/self-$(basename "$BIN")-n$NODES.log 2>&1
grep -E 'Games|Total Time' data/self-$(basename "$BIN")-n$NODES.log | tail -2
