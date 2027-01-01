# Networks

`default.bin` is embedded in the engine at build time (see `build.rs`). Format: u32 hidden
size H + B * 65536, then little-endian f32 weights W1 (768 x H), b1 (H), W2 (B x 2H), b2 (B). B is the number
of output layers; the one used is (pieces - 1) * B / 32. B = 0, as in the nets before kebne-5, means one.

| Net | Data | Training | Result |
|---|---|---|---|
| kebne-1 (H 128) | 50.0M positions from Kebne v0.4 self-play, 5000 nodes per move, 8 random opening moves | 12 epochs, Adam, lambda 0.7, validation loss 0.008757 | vs v0.4: +297.5 +/- 39.0 Elo, 350 games |
| kebne-2 (H 128) | 69.8M positions from Kebne v0.5 self-play (net kebne-1), 5000 nodes per move | 12 epochs, Adam, lambda 0.7, validation loss 0.008423 | vs v0.6: +123.9 +/- 23.6 Elo, 526 games |
| kebne-3 (H 256) | 61.4M positions from Kebne v0.7 self-play (net kebne-2), 5000 nodes per move | 12 epochs, Adam, lambda 0.7, validation loss 0.009722 | vs v0.7: +8.4 +/- 5.6 Elo, 7598 games |
| kebne-5 (H 256, B 8) | the same as kebne-3 | the same, validation loss 0.009646 | vs v0.15 (kebne-3): +14.0 +/- 7.3 Elo, 3672 games |

Make one: `datagen OUT THREADS GAMES NODES`, then `train DATA OUT [HIDDEN] [EPOCHS] [THREADS] [BUCKETS]`.
