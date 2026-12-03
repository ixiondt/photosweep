"""Grouping faces by likeness, and guessing who an unnamed face is. Numpy only,
no database: faces.py feeds it unit-length embeddings, one row each.

Average link, not nearest neighbour: two groups join only when their faces are
alike on average. Chaining through one in-between face is how two look-alikes
end up under one name. The average over every pair of two groups is the
product of their sums over the product of their sizes, so no pair list is ever
held (one ran a 4 GB box out of memory in the pilot).
"""
import numpy as np

BLOCK = 512  # rows compared at once: 512 x 50,000 floats is 100 MB


def neighbours(X, cut, k=30):
    """(a, b, sim) arrays: each face's k most alike others at `cut` or above,
    each pair once (a < b), most alike first."""
    n = len(X)
    empty = np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    if n < 2:
        return empty
    k = min(k, n - 1)
    A, B, S = [], [], []
    for i in range(0, n, BLOCK):
        sims = X[i:i + BLOCK] @ X.T
        rows = np.arange(len(sims))
        sims[rows, rows + i] = -1.0
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(sims, top, 1)
        r, c = np.nonzero(val >= cut)
        A.append(r + i)
        B.append(top[r, c])
        S.append(val[r, c])
    a, b, s = np.concatenate(A), np.concatenate(B), np.concatenate(S)
    if not len(a):
        return empty
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    _, first = np.unique(lo.astype(np.int64) * n + hi, return_index=True)
    lo, hi, s = lo[first], hi[first], s[first]
    order = np.argsort(-s, kind="stable")
    return lo[order], hi[order], s[order]


def group(X, cut, smallest=1, k=30):
    """Lists of row numbers, largest group first, each at least `smallest`
    long: groups whose faces are at least `cut` alike on average."""
    n = len(X)
    if n == 0:
        return []
    X = np.asarray(X, np.float32)
    parent = list(range(n))
    total = [x.copy() for x in X]
    size = [1] * n

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        total[a] += total[b]
        size[a] += size[b]
        total[b] = None

    a, b, _ = neighbours(X, cut, k)
    edges = list(zip(a.tolist(), b.tolist()))
    while edges:  # a pair refused early can pass once its groups have grown
        merged, left, seen = False, [], set()
        for i, j in edges:
            p, q = find(i), find(j)
            if p == q:
                continue
            if float(total[p] @ total[q]) >= cut * size[p] * size[q]:
                join(p, q)
                merged = True
            elif (key := (min(p, q), max(p, q))) not in seen:
                seen.add(key)
                left.append((i, j))
        if not merged:
            break
        edges = left

    # A big group's nearest neighbours are all its own, so two halves of one
    # person can share no pair above: compare the sizeable groups directly.
    roots = [r for r in range(n) if parent[r] == r and size[r] >= max(3, smallest)]
    roots = sorted(roots, key=lambda r: -size[r])[:4000]
    while len(roots) > 1:
        M = np.stack([total[r] / size[r] for r in roots])
        S = M @ M.T
        S[np.tril_indices(len(S))] = -1.0
        taken, merged = set(), False
        I, J = np.nonzero(S >= cut)
        for t in np.argsort(-S[I, J], kind="stable"):
            i, j = int(I[t]), int(J[t])
            if i in taken or j in taken:  # its average has changed: next round
                continue
            join(roots[i], roots[j])
            taken.update((i, j))
            merged = True
        if not merged:
            break
        roots = [r for r in roots if parent[r] == r]

    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return sorted((g for g in out.values() if len(g) >= smallest), key=lambda g: (-len(g), g[0]))


def typical_first(X, members):
    """`members` ordered from the most typical of the group to the least."""
    M = X[members]
    return [members[i] for i in np.argsort(-(M @ M.mean(0)), kind="stable")]


def guess(X, known, who, closest=5):
    """(people, scores): how alike each row of X is to each named person, as
    the mean of the `closest` most alike faces that person has in `known`
    (rows; `who` gives each one's person). Someone with fewer is scored on
    those. scores is len(X) x len(people)."""
    people = np.array(sorted(set(np.asarray(who).tolist())))
    scores = np.full((len(X), len(people)), -1.0, np.float32)
    for c, p in enumerate(people):
        K = known[who == p]
        m = min(closest, len(K))
        for i in range(0, len(X), BLOCK):
            s = X[i:i + BLOCK] @ K.T
            scores[i:i + BLOCK, c] = np.partition(s, len(K) - m, axis=1)[:, len(K) - m:].mean(1)
    return people, scores
