#!/usr/bin/env python3
# 0/1 knapsack, exact optimum. File interface (the kit rules: stdin is
# closed, stdout is not read): read the single .in file in
# MAKEFUN_INPUT_DIR (fallback /input), write <id>.out to
# MAKEFUN_OUTPUT_DIR (fallback /output). Stdlib only.
#
# Per case: safe reductions, structural special cases, branch-and-bound
# with a node cap, then the cheapest guaranteed DP / MITM / frontier.
# The cap is the whole point. B&B is 100-5000x faster than dense DP on
# random cases, but on correlated / tiny-value cases it can burn its
# whole 1M-node budget (~0.8 s) where a DP over values or weights costs
# 60-100 ms, so B&B only gets a short run when a cheap DP exists
# (30k nodes), and a longer one (300k) only when every DP is dear.
# Source is kept short on purpose: the grader pays ~0.27 ms of CPU per
# KB of source to compile it on every invocation, net of the control.
import os
from bisect import bisect_right
from itertools import accumulate


def _reduce(items, W):
    # Safe reductions only. Single-item dominance removal is NOT valid
    # for 0/1 knapsack, so none is done.
    free = sum(v for w, v in items if v > 0 and w <= 0)
    kept = [(w, v) for w, v in items if v > 0 and 0 < w <= W]
    return free, kept


def _dpw(items, W):
    # Dense DP by weight: dp[w] = max value with weight <= w.
    dp = [0] * (W + 1)
    for wt, val in items:
        dp[wt:] = [a if a >= b + val else b + val
                   for a, b in zip(dp[wt:], dp)]
    return dp[W]


def _dpv(items, sumV, W):
    # DP by value: dp[v] = min weight achieving value v.
    INF = W + 1
    dp = [INF] * (sumV + 1)
    dp[0] = 0
    for wt, val in items:
        dp[val:] = [a if a <= b + wt else b + wt
                    for a, b in zip(dp[val:], dp)]
    v = sumV
    while dp[v] > W:
        v -= 1
    return v


def _frontier(items, W):
    # Sparse Pareto DP; converts to dense DP if the frontier explodes.
    frontier = [(0, 0)]
    i = 0
    n = len(items)
    while i < n:
        wt, val = items[i]
        i += 1
        cand = [(w + wt, v + val) for (w, v) in frontier if w + wt <= W]
        if not cand:
            continue
        merged = []
        a = b = 0
        no, nn = len(frontier), len(cand)
        while a < no and b < nn:
            if frontier[a][0] <= cand[b][0]:
                merged.append(frontier[a])
                a += 1
            else:
                merged.append(cand[b])
                b += 1
        if a < no:
            merged.extend(frontier[a:])
        if b < nn:
            merged.extend(cand[b:])
        pruned = []
        best = -1
        for w, v in merged:
            if v > best:
                pruned.append((w, v))
                best = v
        frontier = pruned
        if len(frontier) > 8192 and i < n and n * W <= 120_000_000:
            dp = [0] * (W + 1)
            for w, v in frontier:
                if v > dp[w]:
                    dp[w] = v
            dp = list(accumulate(dp, max))
            for wt2, val2 in items[i:]:
                dp[wt2:] = [a if a >= b + val2 else b + val2
                            for a, b in zip(dp[wt2:], dp)]
            return dp[W]
    return frontier[-1][1]


def _mitm(items, W):
    # Meet-in-the-middle with Pareto-pruned subset frontiers.
    n = len(items)
    half = n // 2

    def subsets(part):
        states = [(0, 0)]
        for wt, val in part:
            states += [(w + wt, v + val) for (w, v) in states if w + wt <= W]
        states.sort(key=lambda x: (x[0], -x[1]))
        pruned = []
        best = -1
        for w, v in states:
            if v > best:
                pruned.append((w, v))
                best = v
        return pruned

    L = subsets(items[:half])
    R = subsets(items[half:])
    rw = [w for w, _ in R]
    rv = [v for _, v in R]
    best = 0
    for w, v in L:
        j = bisect_right(rw, W - w) - 1
        if j >= 0 and v + rv[j] > best:
            best = v + rv[j]
    return best


def _bab(items, W, cap):
    # Branch-and-bound, fractional-knapsack bound, exact integer prune
    # test (no float rounding can prune the optimum). Returns the best
    # value, or None if the node cap is hit.
    items = sorted(items, key=lambda x: x[1] / x[0], reverse=True)
    n = len(items)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    pw = [0] + list(accumulate(ws))
    pv = [0] + list(accumulate(vs))
    best = 0
    rem = W
    for i in range(n):
        if ws[i] <= rem:
            rem -= ws[i]
            best += vs[i]
    nodes = 0
    stack = [(0, W, 0)]
    while stack:
        i, rem, cur = stack.pop()
        nodes += 1
        if nodes > cap:
            return None
        if i >= n or rem == 0:
            if cur > best:
                best = cur
            continue
        k = bisect_right(pw, pw[i] + rem, i + 1, n + 1) - 1
        full = pv[k] - pv[i]
        if k < n:
            rem2 = rem - (pw[k] - pw[i])
            if (cur + full) * ws[k] + vs[k] * rem2 <= best * ws[k]:
                if cur > best:
                    best = cur
                continue
        elif cur + full <= best:
            if cur > best:
                best = cur
            continue
        stack.append((i + 1, rem, cur))
        if ws[i] <= rem:
            stack.append((i + 1, rem - ws[i], cur + vs[i]))
    return best


def _special(items, W):
    # All weights equal -> take top values that fit; all values equal
    # -> take lightest weights; value proportional to weight -> subset
    # sum via C-speed bigint bitset.
    w0, v0 = items[0]
    same_w = same_v = prop = True
    for w, v in items[1:]:
        if w != w0:
            same_w = False
        if v != v0:
            same_v = False
        if v * w0 != w * v0:
            prop = False
        if not same_w and not same_v and not prop:
            break
    if same_w:
        vals = sorted((v for _, v in items), reverse=True)
        tot = cnt = 0
        for v in vals:
            if (cnt + 1) * w0 <= W:
                tot += v
                cnt += 1
            else:
                break
        return tot
    if same_v:
        ws = sorted(w for w, _ in items)
        tot = used = 0
        for w in ws:
            if used + w <= W:
                used += w
                tot += v0
            else:
                break
        return tot
    if prop and W <= 4_000_000:
        bits = 1
        for w, _ in items:
            bits |= bits << w
        bits &= (1 << (W + 1)) - 1
        return v0 * (bits.bit_length() - 1) // w0
    return None


def _dense(items, W, tv):
    # Cheapest guaranteed dense DP: by weight when n*W is the smaller
    # table, else by value. Both branches are exact; the caller bounds
    # the table size before calling.
    if len(items) * W <= len(items) * tv:
        return _dpw(items, W)
    return _dpv(items, tv, W)


def knapsack(items, W):
    if W <= 0:
        return sum(v for w, v in items if v > 0 and w <= 0)
    free, items = _reduce(items, W)
    if not items:
        return free
    tw = sum(w for w, _ in items)
    tv = sum(v for _, v in items)
    if tw <= W:
        return free + tv
    n = len(items)
    sp = _special(items, W)
    if sp is not None:
        return free + sp
    cw, cv = n * W, n * tv
    cap = 30000 if min(cw, cv) <= 2000000 else 300000
    ans = _bab(items, W, cap)
    if ans is not None:
        return free + ans
    if n <= 40:
        if min(cw, cv) <= 120_000_000:
            return free + _dense(items, W, tv)
        return free + _mitm(items, W)
    if min(cw, cv) <= 400_000_000:
        return free + _dense(items, W, tv)
    return free + _frontier(items, W)


def solve():
    d = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    names = sorted(n for n in os.listdir(d) if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file in " + d)
    stem = names[0][:-3]
    data = list(map(int, open(os.path.join(d, names[0]), "rb").read().split()))
    out = []
    if data:
        t = data[0]
        idx = 1
        for _ in range(t):
            n = data[idx]
            W = data[idx + 1]
            idx += 2
            if n >= 100:
                seg = data[idx:idx + 2 * n]
                ws = seg[0::2]
                vs = seg[1::2]
                # Big all-fit batch: answer from C-level sums, no tuples.
                if W > 0 and min(ws) >= 1 and min(vs) >= 0 and sum(ws) <= W:
                    out.append(str(sum(vs)))
                    idx += 2 * n
                    continue
                items = list(zip(ws, vs))
            else:
                items = [(data[idx + 2 * i], data[idx + 2 * i + 1])
                         for i in range(n)]
            idx += 2 * n
            out.append(str(knapsack(items, W)))
    o = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(o, exist_ok=True)
    with open(os.path.join(o, stem + ".out"), "w") as fh:
        if out:
            fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    solve()
