#!/usr/bin/env python3
"""Time and nodes to a fixed depth over many positions, several engine binaries side by side.
Usage: ttd.py DEPTH NPOS BIN BIN...   (the first is the base; positions: mid-game, from the UCI games in matches/)
Prints the geometric mean of nodes and time against the base. Faster to a depth is not yet stronger: SPRT decides."""
import glob, math, os, re, subprocess, sys, threading

depth, npos, bins = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def positions():
    """The first 24 to 60 plies of every 5th game of one finished match."""
    path = os.path.join(root, "matches", "sprt-kebne-seeprune-vs-kebne-v0.9.0.pgn")
    text = open(path).read(12_000_000)
    games, out = text.split("[Event ")[1:], []
    for i in range(0, len(games), 5):
        body = re.sub(r"\{[^}]*\}", " ", games[i].split("\n\n", 1)[1])
        moves = re.findall(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b", body)
        n = 24 + (i * 7) % 37
        if len(moves) > n + 10:
            out.append(moves[:n])
    return out[:npos]

def run(path, pos, res):
    p = subprocess.Popen(["nice", "-n", "19", path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def say(s): p.stdin.write(s + "\n"); p.stdin.flush()
    for m in pos:
        say("ucinewgame"); say("position startpos moves " + " ".join(m)); say("go depth " + depth)
        info = ""
        for line in p.stdout:
            if line.startswith("info") and " nodes " in line: info = line
            if line.startswith("bestmove"): break
        res.append((int(re.search(r"nodes (\d+)", info)[1]), max(1, int(re.search(r"time (\d+)", info)[1]))))
    say("quit")

pos = positions()
results = [[] for _ in bins]
ts = [threading.Thread(target=run, args=(b, pos, r)) for b, r in zip(bins, results)]
[t.start() for t in ts]; [t.join() for t in ts]
print(f"depth {depth}, {len(pos)} positions")
for b, r in zip(bins, results):
    g = lambda k: math.exp(sum(math.log(x[k] / y[k]) for x, y in zip(r, results[0])) / len(r))
    se = lambda k: (lambda d: (sum((v - sum(d) / len(d)) ** 2 for v in d) / (len(d) - 1) / len(d)) ** .5)([math.log(x[k] / y[k]) for x, y in zip(r, results[0])])
    print(f"{os.path.basename(b):24} nodes x{g(0):.3f} (+/- {se(0):.3f})  time x{g(1):.3f} (+/- {se(1):.3f})  total {sum(x[0] for x in r)} nodes {sum(x[1] for x in r)/1000:.1f} s")
