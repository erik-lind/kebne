#!/usr/bin/env python3
# Quantisation error of a Kebne net: float forward pass vs emulated integer inference
# for several QB values. Usage: qerr.py NET.bin FENFILE [N]
import struct, sys, numpy as np
path, fenfile = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
raw = open(path, 'rb').read(); h = struct.unpack('<I', raw[:4])[0]
f = np.frombuffer(raw[4:], dtype='<f4').astype(np.float64)
w1 = f[:768*h].reshape(768, h); o = 768*h
b1 = f[o:o+h]; o += h; w2 = f[o:o+2*h]; o += 2*h; b2 = f[o]
def feats(fen):
    board, stm = fen.split()[0], fen.split()[1]; white, black = [], []; r = 7
    for row in board.split('/'):
        c = 0
        for ch in row:
            if ch.isdigit(): c += int(ch); continue
            col = 0 if ch.isupper() else 1; t = 'pnbrqk'.index(ch.lower()); sq = r*8 + c
            white.append(col*384 + t*64 + sq); black.append((col^1)*384 + t*64 + (sq^56)); c += 1
        r -= 1
    return white, black, stm
fens = [l.split('|')[0].strip() for l in open(fenfile)][:N]
QA = 255
def run(QB):
    W1 = np.round(w1*QA).astype(np.int64); B1 = np.round(b1*QA).astype(np.int64)
    W2 = np.round(w2*QB).astype(np.int64); B2 = int(round(b2*QA*QB))
    fl, qu, sat = [], [], 0
    for fen in fens:
        w, b, stm = feats(fen)
        aw = b1 + w1[w].sum(0); ab = b1 + w1[b].sum(0)
        us, them = (aw, ab) if stm == 'w' else (ab, aw)
        fl.append((b2 + (np.clip(us,0,1)*w2[:h]).sum() + (np.clip(them,0,1)*w2[h:]).sum())*400)
        Aw = B1 + W1[w].sum(0); Ab = B1 + W1[b].sum(0)
        sat += int((np.abs(Aw) > 32767).any() or (np.abs(Ab) > 32767).any())
        U, T = (Aw, Ab) if stm == 'w' else (Ab, Aw)
        out = int((np.clip(U,0,QA)*W2[:h]).sum() + (np.clip(T,0,QA)*W2[h:]).sum())
        v = (out + B2) * 400; qu.append(int(v / (QA*QB)) if v >= 0 else -int(-v / (QA*QB)))
    fl, qu = np.array(fl), np.array(qu)
    d = np.abs(fl - qu)
    print(f"QB {QB:4d}: |float-quant| mean {d.mean():5.2f} p95 {np.percentile(d,95):5.1f} max {d.max():5.1f} cp; "
          f"max |W2| {np.abs(W2).max()}, acc>i16 in {sat} positions", flush=True)
    return qu
if __name__ == '__main__':
    if len(sys.argv) > 4 and sys.argv[4] == 'emit':
        for v in run(int(sys.argv[5])): print(v)
    else:
        for QB in (64, 128, 256, 512): run(QB)
