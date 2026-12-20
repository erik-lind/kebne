#!/bin/bash
# Gen-4 net: H=256 on v0.8.0 self-play (62.66M positions, data/nnue-v08-n5000.txt), 12 epochs, 4 threads (as gen-3 h256).
cd /home/erik/projects/kebne
./data/train-gen4-bin data/nnue-v08-n5000.txt data/net-v08-gen4-h256.bin 256 12 4 > data/train-gen4-h256.log 2>&1; rc=$?
/home/erik/bin/notify-me "Kebne gen-4 training ended (exit $rc): $(tail -1 data/train-gen4-h256.log)"
