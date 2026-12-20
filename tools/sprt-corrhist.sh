#!/bin/bash
# SPRT: correction history (branch corrhist) vs v0.8.0 (main b13ecfd built here; bench 310732 = the release).
cd /home/erik/projects/kebne
# the gen-4 training (09:00) must be done first: both at once oversubscribe the 8 cores and the timed games
waited=0
while [[ "$(systemctl --user show -p ActiveState --value kebne-train-gen4.service)" =~ ^(active|activating)$ ]]; do sleep 60; waited=$((waited+1)); done
[ $waited -gt 0 ] && echo "waited $waited min for kebne-train-gen4 to end" >&2
TAG=sprt-kebne-corrhist-vs-kebne-v0.8
FASTCHESS=/home/erik/.local/bin/fastchess CONC=6 NICE=19 ./sprt.sh ./kebne-corrhist ./kebne-v0.8.0 > matches/$TAG.log 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne SPRT corrhist vs v0.8 ended (exit $rc): see matches/$TAG.log (last LLR/Elo lines)"
