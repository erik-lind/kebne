#!/bin/bash
# Resume the interrupted gen-3 SPRT from config.json (fastchess keeps the stats there); append to the same log.
cd /home/erik/projects/kebne
TAG=sprt-kebne-v0.8-nnue3-vs-kebne-v0.7-nnue2
echo "=== resumed $(date '+%F %T') from config.json ===" >> matches/$TAG.log
nice -n 5 /home/erik/.local/bin/fastchess -config file=config.json >> matches/$TAG.log 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT nnue-gen3 vs v0.7 (resumed) ended (exit $rc): see matches/$TAG.log (last LLR/Elo lines)"
