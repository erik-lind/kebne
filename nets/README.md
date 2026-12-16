# Networks

`default.bin` is embedded in the engine at build time (see `build.rs`). Format: u32 hidden
size H, then little-endian f32 weights W1 (768 x H), b1 (H), W2 (2H), b2 (1).

| Net | Data | Training | Result |
|---|---|---|---|
| kebne-1 (H 128) | 50.0M positions from Kebne v0.4 self-play, 5000 nodes per move, 8 random opening moves | 12 epochs, Adam, lambda 0.7, validation loss 0.008757 | vs v0.4: +297.5 +/- 39.0 Elo, 350 games |
| kebne-2 (H 128) | 69.8M positions from Kebne v0.5 self-play (net kebne-1), 5000 nodes per move | 12 epochs, Adam, lambda 0.7, validation loss 0.008423 | vs v0.6: +123.9 +/- 23.6 Elo, 526 games |

Make one: `datagen OUT THREADS GAMES NODES`, then `train DATA OUT [HIDDEN] [EPOCHS] [THREADS]`.
