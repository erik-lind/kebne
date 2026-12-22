#!/bin/bash
# SPRT: hash table (results, moves, static evals) in the quiescence search (branch qstt, bench 239561) vs v0.10.0 (bench 196671).
cd /home/erik/projects/kebne
TAG=sprt-kebne-qstt-eval-vs-kebne-v0.10.0
FASTCHESS=/home/erik/.local/bin/fastchess CONC=5 NICE=19 ./sprt.sh ./kebne-qstt-eval ./kebne-v0.10.0 > matches/$TAG.out 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT qstt vs v0.10.0 ended (exit $rc): see matches/$TAG.log (last LLR/Elo lines)"
