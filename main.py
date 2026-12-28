"""Exact optimal solver for the 4x4 sliding 15-puzzle.

For each board in the input file, print the minimum number of single-tile
slides needed to reach 1 2 3 4 / 5 6 7 8 / 9 10 11 12 / 13 14 15 0.

Method: A* search (bucket queue by f = g + h, deepest node first inside a
bucket, best-g duplicate detection with reopening) guided by the maximum of
two additive (disjoint) pattern-database heuristics:

  division A: tile groups (1,2,3,4,5) (6,7,8,9,10) (11,12,13,14,15)
  division B: tile groups (1,2,5,6) (3,4,7,8) (9,10,13,14) (11,12,15)

For one group, the table in tables.txt stores, for every placement of the
group's tiles plus the blank, the excess over the group's Manhattan
distance of the fewest moves of that group's own tiles that bring them
home (moves of other tiles cost 0 in the abstract space; the excess is
capped at 6, which keeps it a lower bound).  Summing Manhattan distance
plus the group excesses over a partition of the tiles is admissible and
consistent: one slide moves one tile, so it changes the Manhattan sum by
one and can change only the excess of the group containing that tile, by
at most the amount that keeps the total from overshooting.  The maximum
of the two divisions is therefore also admissible and consistent, so the
first time the search bound reaches a found solution length, that length
is proven optimal.  A solution found while expanding is kept as an upper
bound and nodes that cannot beat it are pruned; the search stops only
when every remaining node has f >= that bound, i.e. no shorter solution
can exist.

tables.txt holds the seven group tables (delta excess / 2, two bits per
entry, blank in the low nibble of the index), lzma-compressed and
base64-encoded as text.  They are unpacked once per run.
"""

import base64
import lzma
import os
import sys

DIVS = [
    [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)],
    [(1, 2, 5, 6), (3, 4, 7, 8), (9, 10, 13, 14), (11, 12, 15)],
]
SIZES = [16 ** 6] * 3 + [16 ** 5] * 3 + [16 ** 4]
GOAL = sum((i + 1) << (4 * i) for i in range(15))
NB = [
    tuple(
        q
        for q in (p - 4, p + 4, p - 1, p + 1)
        if 0 <= q < 16 and not (q == p - 1 and p % 4 == 0)
        and not (q == p + 1 and p % 4 == 3)
    )
    for p in range(16)
]
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    for _p in range(16):
        MD[_t][_p] = abs((_t - 1) // 4 - _p // 4) + abs((_t - 1) % 4 - _p % 4)

# Per tile: (group in division A, index shift, group in division B, shift).
# A group's table index is blank + sum(position << shift) over its tiles,
# with the first tile in the highest nibble; the stored per-node value is
# the position part (index without the blank nibble).
TG = [None] * 16
for _di, _div in enumerate(DIVS):
    _base = sum(len(d) for d in DIVS[:_di])
    for _gi, _g in enumerate(_div):
        for _i, _t in enumerate(_g):
            if TG[_t] is None:
                TG[_t] = []
            TG[_t].append((_base + _gi, 4 * (len(_g) - _i)))
TG = [(0, 0, 0, 0)] + [
    (TG[t][0][0], TG[t][0][1], TG[t][1][0], TG[t][1][1]) for t in range(1, 16)
]

BUCKETS = [[[] for _ in range(96)] for _ in range(96)]
TABLES = None


def load_tables():
    global TABLES
    if TABLES is not None:
        return TABLES
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        packed = lzma.decompress(base64.b64decode(fh.read()))
    trans = [bytes(((b >> (2 * i)) & 3) * 2 for b in range(256)) for i in range(4)]
    tabs = []
    off = 0
    for size in SIZES:
        chunk = packed[off:off + size // 4]
        off += size // 4
        out = bytearray(size)
        out[0::4] = chunk.translate(trans[0])
        out[1::4] = chunk.translate(trans[1])
        out[2::4] = chunk.translate(trans[2])
        out[3::4] = chunk.translate(trans[3])
        tabs.append(bytes(out))
    TABLES = tabs
    return tabs


def solve(board):
    """Minimum number of slides to solve one board (list of 16 ints)."""
    pos = [0] * 16
    packed = 0
    manh = 0
    for i, t in enumerate(board):
        pos[t] = i
        packed |= t << (4 * i)
        if t:
            manh += MD[t][i]
    if packed == GOAL:
        return 0
    tabs = load_tables()
    blank = pos[0]
    pp = []
    dsum = [0, 0]
    gi = 0
    for di, div in enumerate(DIVS):
        for g in div:
            p = 0
            for i, t in enumerate(g):
                p |= pos[t] << (4 * (len(g) - i))
            pp.append(p)
            dsum[di] += tabs[gi][blank + p]
            gi += 1
    h0 = manh + dsum[0]
    h1 = manh + dsum[1]
    h = h0 if h0 > h1 else h1

    seen = {packed: 0}
    seen_get = seen.get
    buckets = BUCKETS
    buckets[h][0].append(
        (packed, blank, -1, pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], h0, h1)
    )
    nb = NB
    tg = TG
    mdtab = MD
    f = h
    gmax = 0
    ub = 999
    while f < ub:
        while True:
            row = buckets[f]
            while gmax >= 0 and not row[gmax]:
                gmax -= 1
            if gmax >= 0:
                break
            f += 1
            gmax = f
            if f >= ub or f >= 96:
                break
        if f >= ub or f >= 96:
            break
        g = gmax
        bd, bl, pv, p0, p1, p2, p3, p4, p5, p6, hh0, hh1 = row[g].pop()
        if seen_get(bd, 999) < g:
            continue
        pp_old = (p0, p1, p2, p3, p4, p5, p6)
        ng = g + 1
        for q in nb[bl]:
            if q == pv:
                continue
            t = (bd >> (q << 2)) & 15
            nb2 = bd ^ (t << (q << 2)) ^ (t << (bl << 2))
            if nb2 == GOAL:
                if ng < ub:
                    ub = ng
                continue
            if seen_get(nb2, 999) <= ng:
                continue
            ga, sha, gb, shb = tg[t]
            adj = bl - q
            pa = pp_old[ga] + (adj << sha)
            pb = pp_old[gb] + (adj << shb)
            md = mdtab[t][bl] - mdtab[t][q]
            nh0 = hh0 + md + tabs[ga][q + pa] - tabs[ga][bl + pp_old[ga]]
            nh1 = hh1 + md + tabs[gb][q + pb] - tabs[gb][bl + pp_old[gb]]
            nf = ng + (nh0 if nh0 > nh1 else nh1)
            if nf >= ub:
                continue
            seen[nb2] = ng
            if ga == 0:
                if gb == 3:
                    node = (nb2, q, bl, pa, p1, p2, pb, p4, p5, p6, nh0, nh1)
                elif gb == 4:
                    node = (nb2, q, bl, pa, p1, p2, p3, pb, p5, p6, nh0, nh1)
                elif gb == 5:
                    node = (nb2, q, bl, pa, p1, p2, p3, p4, pb, p6, nh0, nh1)
                else:
                    node = (nb2, q, bl, pa, p1, p2, p3, p4, p5, pb, nh0, nh1)
            elif ga == 1:
                if gb == 3:
                    node = (nb2, q, bl, p0, pa, p2, pb, p4, p5, p6, nh0, nh1)
                elif gb == 4:
                    node = (nb2, q, bl, p0, pa, p2, p3, pb, p5, p6, nh0, nh1)
                elif gb == 5:
                    node = (nb2, q, bl, p0, pa, p2, p3, p4, pb, p6, nh0, nh1)
                else:
                    node = (nb2, q, bl, p0, pa, p2, p3, p4, p5, pb, nh0, nh1)
            else:
                if gb == 3:
                    node = (nb2, q, bl, p0, p1, pa, pb, p4, p5, p6, nh0, nh1)
                elif gb == 4:
                    node = (nb2, q, bl, p0, p1, pa, p3, pb, p5, p6, nh0, nh1)
                elif gb == 5:
                    node = (nb2, q, bl, p0, p1, pa, p3, p4, pb, p6, nh0, nh1)
                else:
                    node = (nb2, q, bl, p0, p1, pa, p3, p4, p5, pb, nh0, nh1)
            buckets[nf][ng].append(node)
            if nf == f and ng > gmax:
                gmax = ng
    for ff in range(h, 96):
        for stack in buckets[ff]:
            if stack:
                stack.clear()
    return ub


def solve_text(text):
    nums = [int(x) for x in text.split()]
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(nums[i:i + 16])))
    return "\n".join(answers) + ("\n" if answers else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                result = solve_text(fh.read())
            with open(
                os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8"
            ) as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
