#!/bin/bash
# SPRT: SEE pruning in the main search (branch seeprune 765481e, bench 196671) vs v0.9.0 (bench 331051).
cd /home/erik/projects/kebne
TAG=sprt-kebne-seeprune-vs-kebne-v0.9.0
FASTCHESS=/home/erik/.local/bin/fastchess CONC=5 NICE=19 ./sprt.sh ./kebne-seeprune ./kebne-v0.9.0 > matches/$TAG.out 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT seeprune vs v0.9.0 ended (exit $rc): see matches/$TAG.log (last LLR/Elo lines)"
