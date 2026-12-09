"""Shortest Path Blitz: per-source Dijkstra, exact integer distances.

Reads one case from /input/<id>.in, writes one answer line per query to
/output/<id>.out. Python 3.13 stdlib only. No stdin/stdout use.
"""
import os
from heapq import heappush, heappop


def _io_dirs():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    return in_dir, out_dir


def _find_case(in_dir):
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return None
    for name in names:
        if name.endswith(".in"):
            return os.path.join(in_dir, name)
    return os.path.join(in_dir, names[0]) if names else None


def solve(data):
    """data: raw bytes of one case. Returns answer bytes (one line per query)."""
    nums = list(map(int, data.split()))
    if len(nums) < 3:
        return b""
    n, m, q = nums[0], nums[1], nums[2]
    ans = [-1] * q
    if q == 0 or n == 0:
        return b""
    q0 = 3 + 3 * m
    srcs = nums[q0::2]
    tgts = nums[q0 + 1::2]
    # Group queries by source; answer s == t at once (distance 0).
    by_src = {}
    for k, s, t in zip(range(q), srcs, tgts):
        if s == t:
            ans[k] = 0
            continue
        d = by_src.get(s)
        if d is None:
            d = by_src[s] = {}
        lst = d.get(t)
        if lst is None:
            d[t] = [k]
        else:
            lst.append(k)
    if not by_src:
        return ("\n".join(map(str, ans)) + "\n").encode()
    if m == 0:
        return ("\n".join(map(str, ans)) + "\n").encode()

    # Build CSR adjacency, dropping self-loops (w >= 0: never on a best path).
    us = nums[3:3 + 3 * m:3]
    vs = nums[4:4 + 3 * m:3]
    ws = nums[5:5 + 3 * m:3]
    deg = [0] * n
    for u in us:
        deg[u] += 1
    # self-loops were counted above; subtract them (they are dropped below)
    for u, v in zip(us, vs):
        if u == v:
            deg[u] -= 1
    off = [0] * (n + 1)
    acc = 0
    for i in range(n):
        acc += deg[i]
        off[i + 1] = acc
    total = acc
    to = [0] * total
    wt = [0] * total
    cur = off[:-1]  # fill pointers (off[:-1] already copies)
    for u, v, w in zip(us, vs, ws):
        if u != v:
            p = cur[u]
            cur[u] = p + 1
            to[p] = v
            wt[p] = w

    dist = [0] * n
    seen = [0] * n
    tgt_seen = [0] * n
    tgt_list = [None] * n
    token = 0
    push = heappush
    pop = heappop
    for src, tmap in by_src.items():
        token += 1
        need = len(tmap)
        for t, lst in tmap.items():
            tgt_seen[t] = token
            tgt_list[t] = lst
        dist[src] = 0
        seen[src] = token
        # Early exit: stop once every distinct target of this source has
        # been popped (its distance is final then). Unreached targets keep -1.
        heap = [(0, src)]
        while heap and need:
            d, u = pop(heap)
            if seen[u] != token or dist[u] != d:
                continue
            if tgt_seen[u] == token:
                for k in tgt_list[u]:
                    ans[k] = d
                need -= 1
                if need == 0:
                    break
            ou = off[u]
            lim = off[u + 1]
            while ou < lim:
                v = to[ou]
                nd = d + wt[ou]
                ou += 1
                if seen[v] != token or nd < dist[v]:
                    seen[v] = token
                    dist[v] = nd
                    push(heap, (nd, v))
    return ("\n".join(map(str, ans)) + "\n").encode()


def main():
    in_dir, out_dir = _io_dirs()
    case_path = _find_case(in_dir)
    out_text = b""
    out_name = None
    if case_path is not None:
        out_name = os.path.basename(case_path)
        if out_name.endswith(".in"):
            out_name = out_name[:-3] + ".out"
        else:
            out_name += ".out"
        try:
            with open(case_path, "rb") as f:
                data = f.read()
        except OSError:
            data = b""
        try:
            out_text = solve(data)
        except Exception:
            # Top-level guard: never exit non-zero; emit -1 per query if
            # the query count could be parsed, else empty output.
            try:
                nums = list(map(int, data.split()))
                q = nums[2] if len(nums) >= 3 else 0
                out_text = ("-1\n" * q).encode()
            except Exception:
                out_text = b""
    try:
        os.makedirs(out_dir, exist_ok=True)
        if out_name is not None:
            with open(os.path.join(out_dir, out_name), "wb") as f:
                f.write(out_text)
            try:
                os.chmod(os.path.join(out_dir, out_name), 0o644)
            except OSError:
                pass
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
