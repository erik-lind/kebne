#!/bin/bash
cd /home/erik/projects/kebne
CONC=6 NICE=19 ./sprt.sh ./kebne-v0.8-nnue3 ./kebne-v0.7-nnue2 > matches/sprt-gen3-run.out 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT nnue-gen3 vs v0.7 ended (exit $rc): see matches/sprt-kebne-v0.8-nnue3-vs-kebne-v0.7-nnue2.log (last LLR/Elo lines)"
