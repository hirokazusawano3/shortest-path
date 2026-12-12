"""Shortest Path Blitz — a fast exact single-source shortest path solver.

For every case file in /input (<id>.in) this program writes one line
per query to /output/<id>.out: the exact minimum total weight of a
directed path from s to t, or -1 when t is unreachable from s.

Input format (nodes are numbered 0..N-1, weights are integers >= 0):

    N M Q
    u v w        (M directed edges)
    s t          (Q queries)

Design notes:

  * The whole file is parsed in one pass over its whitespace-separated
    integers, which is far faster than splitting line by line.
  * Edges live in compact flat arrays (CSR layout): out-edges are
    counted per source, prefix-summed into offsets, then stored as
    parallel target/weight arrays, so a node's edges are one slice.
  * Queries are grouped by source, so each distinct source pays for a
    single Dijkstra run however many queries name it, and a repeated
    (s, t) pair is answered by that same run at no extra cost.
  * Dijkstra runs on a binary heap and stops the moment every target
    of the current source has been settled (popped for good); it never
    explores past the last answer the case actually asks for.
  * Distances are Python integers end to end: a path's total can pass
    2**53, where floats would silently lose the last digits.
"""

import heapq
import sys
from pathlib import Path

INF = 10 ** 30  # larger than any real total (at most ~10**16)


def dijkstra(src, targets, head, to_arr, w_arr, dist, answers):
    """Settle every target of one source and record its answers.

    targets maps a target node to the answer slots asking for it.
    dist is a shared scratch array, restored to INF before returning,
    so no per-source allocation of N entries is ever needed.
    """
    touched = [src]
    dist[src] = 0
    heap = [(0, src)]
    push = heapq.heappush
    pop = heapq.heappop
    remaining = len(targets)
    while heap:
        d, u = pop(heap)
        if d != dist[u]:
            continue  # stale heap entry; u already settled cheaper
        slots = targets.get(u)
        if slots is not None:
            for qi in slots:
                answers[qi] = d
            remaining -= 1
            if remaining == 0:
                break  # every target settled: stop exploring
        base = head[u]
        end = head[u + 1]
        for k in range(base, end):
            v = to_arr[k]
            nd = d + w_arr[k]
            if nd < dist[v]:
                if dist[v] == INF:
                    touched.append(v)
                dist[v] = nd
                push(heap, (nd, v))
    for node in touched:
        dist[node] = INF


def solve_case(in_path, out_path):
    """Solve one case file and write its answers, one per line."""
    nums = list(map(int, in_path.read_bytes().split()))
    n, m, q = nums[0], nums[1], nums[2]
    edge_nums = nums[3:3 + 3 * m]
    query_nums = nums[3 + 3 * m:3 + 3 * m + 2 * q]

    us = edge_nums[0::3]
    vs = edge_nums[1::3]
    ws = edge_nums[2::3]
    ss = query_nums[0::2]
    ts = query_nums[1::2]

    # The brief fixes 0-based numbering; should a file ever number its
    # nodes 1..N instead, the largest id equals N, so shift everything
    # down by one and the rest of the solver never has to care.
    peak = 0
    if us:
        peak = max(max(us), max(vs))
    if ss:
        peak = max(peak, max(ss), max(ts))
    if peak == n:
        us = [u - 1 for u in us]
        vs = [v - 1 for v in vs]
        ss = [s - 1 for s in ss]
        ts = [t - 1 for t in ts]

    # Build the CSR adjacency: head[u]..head[u+1] is u's edge slice.
    head = [0] * (n + 1)
    for u in us:
        head[u + 1] += 1
    for i in range(n):
        head[i + 1] += head[i]
    to_arr = [0] * m
    w_arr = [0] * m
    cursor = head[:]
    for u, v, w in zip(us, vs, ws):
        pos = cursor[u]
        to_arr[pos] = v
        w_arr[pos] = w
        cursor[u] = pos + 1

    # Group the queries by source: target -> answer slots. Written out
    # longhand because setdefault chains hash every key twice, and with
    # up to 50,000 queries that shows up on the clock.
    by_source = {}
    for idx in range(q):
        s = ss[idx]
        bucket = by_source.get(s)
        if bucket is None:
            by_source[s] = bucket = {}
        slots = bucket.get(ts[idx])
        if slots is None:
            bucket[ts[idx]] = [idx]
        else:
            slots.append(idx)

    answers = [-1] * q  # anything never settled stays -1: unreachable
    dist = [INF] * n
    for src, targets in by_source.items():
        dijkstra(src, targets, head, to_arr, w_arr, dist, answers)

    out_path.write_text("\n".join(map(str, answers)) + "\n", encoding="utf-8")


def main(argv):
    in_dir = Path(argv[1]) if len(argv) > 1 else Path("/input")
    out_dir = Path(argv[2]) if len(argv) > 2 else Path("/output")
    cases = sorted(in_dir.glob("*.in"))
    if not cases:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        solve_case(case, out_dir / (case.stem + ".out"))


if __name__ == "__main__":
    main(sys.argv)
