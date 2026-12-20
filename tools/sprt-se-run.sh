#!/bin/bash
# SPRT se-v07 (singular extensions on v0.7) vs v0.7, sharing the machine with gen-3 datagen.
cd /home/erik/projects/kebne
CONC=2 NICE=19 ./sprt.sh ./kebne-v0.7-se ./kebne-v0.7-nnue2 > matches/sprt-se-run.out 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT se-v07 vs v0.7 ended (exit $rc): $(grep -E 'H0|H1|LLR' matches/sprt-kebne-v0.7-se-vs-kebne-v0.7-nnue2.log | tail -2 | tr '\n' ' ')"
