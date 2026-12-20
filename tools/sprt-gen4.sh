#!/bin/bash
# SPRT: gen-4 net (H=256, v0.8 self-play) on v0.8.0's code vs v0.8.0 (released). One change at a time: not with corrhist.
cd /home/erik/projects/kebne
TAG=sprt-kebne-v0.8-gen4-vs-kebne-v0.8.0
FASTCHESS=/home/erik/.local/bin/fastchess CONC=6 NICE=19 ./sprt.sh ./kebne-v0.8-gen4 ./kebne-v0.8.0 > matches/$TAG.log 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT gen-4 net vs v0.8.0 ended (exit $rc): see matches/$TAG.log (last LLR/Elo lines)"
