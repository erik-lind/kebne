#!/bin/bash
# SPRT: gen-3 net with 256 hidden units (v0.9 candidate) vs v0.7 (released). Same settings as the gen-3 run.
cd /home/erik/projects/kebne
TAG=sprt-kebne-v0.9-nnue3h256-vs-kebne-v0.7-nnue2
FASTCHESS=/home/erik/.local/bin/fastchess CONC=6 NICE=19 ./sprt.sh ./kebne-v0.9-nnue3h256 ./kebne-v0.7-nnue2 > matches/$TAG.log 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT h256 vs v0.7 ended (exit $rc): see matches/$TAG.log (last LLR/Elo lines)"
