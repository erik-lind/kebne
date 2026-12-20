#!/bin/bash
# SPRT: is NEW better than OLD? Usage: [CONC=7] [NICE=19] sprt.sh NEW_BIN OLD_BIN [TC] [ELO1] [MAXROUNDS]
# Normalized Elo bounds [0, ELO1]; stops when H0 or H1 is accepted.
# Full log: matches/sprt-NEW-vs-OLD.log (look at the LLR lines while it runs).
NEW=$1; OLD=$2; TC=${3:-8+0.08}; ELO1=${4:-5}; MAX=${5:-4000}
cd "$(dirname "$0")"
TAG=sprt-$(basename "$NEW")-vs-$(basename "$OLD")
nice -n ${NICE:-19} "${FASTCHESS:-fastchess}" -engine cmd="$NEW" name="$(basename "$NEW")" -engine cmd="$OLD" name="$(basename "$OLD")" \
  -each tc=$TC option.Hash=16 option.Threads=1 \
  -openings file=books/8moves_v3.pgn format=pgn order=random \
  -rounds $MAX -games 2 -repeat -concurrency ${CONC:-7} -recover \
  -sprt elo0=0 elo1=$ELO1 alpha=0.05 beta=0.1 model=normalized \
  -ratinginterval 20 \
  -pgnout file=matches/$TAG.pgn notation=uci > matches/$TAG.log 2>&1
grep -E 'Elo|LLR|Games|Ptnml|SPRT|H0|H1' matches/$TAG.log | tail -7
