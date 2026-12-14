#!/usr/bin/env python3
# Usage: tools/nnue_ref.py NET.bin FEN [FEN...]   (compare with: kebne eval NET.bin FEN)
# Float reference forward pass of a Kebne net file, independent of the Rust code.
import struct, sys, numpy as np
path = sys.argv[1]
raw = open(path, 'rb').read()
h = struct.unpack('<I', raw[:4])[0]
f = np.frombuffer(raw[4:], dtype='<f4')
w1 = f[:768*h].reshape(768, h); o = 768*h
b1 = f[o:o+h]; o += h
w2 = f[o:o+2*h]; o += 2*h
b2 = f[o]
def feats(fen):
    board, stm = fen.split()[0], fen.split()[1]
    white, black = [], []
    r = 7
    for row in board.split('/'):
        c = 0
        for ch in row:
            if ch.isdigit(): c += int(ch); continue
            col = 0 if ch.isupper() else 1
            t = 'pnbrqk'.index(ch.lower()); sq = r*8 + c
            white.append(col*384 + t*64 + sq); black.append((col^1)*384 + t*64 + (sq^56)); c += 1
        r -= 1
    return white, black, stm
for fen in sys.argv[2:]:
    w, b, stm = feats(fen)
    aw = b1 + w1[w].sum(0); ab = b1 + w1[b].sum(0)
    us, them = (aw, ab) if stm == 'w' else (ab, aw)
    out = b2 + (np.clip(us, 0, 1) * w2[:h]).sum() + (np.clip(them, 0, 1) * w2[h:]).sum()
    print(round(float(out) * 400, 1))
