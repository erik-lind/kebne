#!/bin/bash
cd /home/erik/projects/kebne
./sprt.sh ./kebne-v0.7-nnue2 ./kebne-v0.6 > matches/sprt-gen2-run.out 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT nnue-gen2 vs v0.6 ended (exit $rc): see matches/sprt-kebne-v0.7-nnue2-vs-kebne-v0.6.log (last LLR/Elo lines)"
