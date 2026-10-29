"""Screening under secure aggregation: the server never holds a single upload.

E12 screening (fl.screened_aggregate) judges hospital k with the model the rest
trained, beta_-k = (A - A_k + I/C)^-1 (B - B_k), so it reads A_k, B_k directly --
and E13 shows a single upload gives the hospital's records away. Two obvious fixes
fail (decision.md, weeks 1-2):

  * leave-one-out sums under masking: the server then holds A and A - A_k, and
    subtracts. Any two revealed sets that differ by one hospital expose it.
  * each hospital computes its own LOO score from the broadcast totals: exact,
    private -- and unbinding, because the attacker just reports a positive score.
    self_scored_screen below does this, to measure exactly that failure.

cross_checked_screen makes the score LINEAR in the hospital's own upload. The
hospitals are split into two groups; each group is aggregated under pairwise
masks, so the server learns only group sums. Hospital k is scored against the
OTHER group's model:

    r_k = <beta_other, B_k>            (k reports r_k, n_k, class counts)

and because r_k is linear in B_k, the honest reports of a group must add up to
<beta_other, B_group>, which the server computes from sums it already holds. A
hospital that inflates its score breaks the sum: cheating is detected rather
than trusted, and the round is aborted (the server cannot tell who lied without
revealing smaller sets). Then the same loop as E12: drop the most negative
judgeable hospital, re-aggregate its group, repeat until nobody is negative.

What the server learns is a list of sets it holds sums over. exposed() runs a
rank test on that list: a kept hospital whose indicator vector lies in the span
of the revealed sets can be solved for by the server.
"""
import math
import random

import numpy as np

from .fl import aggregate_exact

# Masking as SecAgg does it: integers mod 2^320, not floats. Float masks
# (crypto.pairwise_masks) cancel only to round-off, ~1e-10 here, and the ridge
# solves amplify that to 3.5e-3 on beta. Scaling by 2^200 turns every float64
# these sums hold into an exact integer, the masks are uniform mod 2^320 (so a
# masked upload is uniformly random), and the sum comes back correctly rounded.
SCALE_BITS, MOD = 200, 2 ** 320


def encode(a):
    """Float array -> exact integers mod 2^320 (2^200 fixed point)."""
    return [int(v) % MOD for v in np.ldexp(np.asarray(a, float), SCALE_BITS).ravel()]


def add_masks(up, me, pair_seeds):
    """Hospital `me` masks its encoded upload in place. pair_seeds[j] is the seed
    `me` shares with peer j; the lower index adds the stream, the higher subtracts
    it, so every pair cancels in the sum. A seed must never be reused across
    rounds: two uploads masked alike differ by exactly their plaintexts."""
    for j, seed in pair_seeds.items():
        rnd, sign = random.Random(seed), (1 if me < j else -1)
        for e in range(len(up)):
            up[e] = (up[e] + sign * rnd.getrandbits(320)) % MOD
    return up


def decode(uploads, shape):
    """Server: sum masked uploads mod 2^320 -> the float total, correctly rounded."""
    tot = [sum(col) % MOD for col in zip(*uploads)]
    tot = [t - MOD if t > MOD // 2 else t for t in tot]
    return np.array([math.ldexp(float(t), -SCALE_BITS) for t in tot]).reshape(shape)


def masked_sum(arrays, seed):
    """Sum per-hospital arrays under pairwise masks; only the total comes out.
    In-process simulation: pair seeds come from `seed` (src/net.py agrees them by
    Diffie-Hellman instead)."""
    n = len(arrays)
    ups = [add_masks(encode(a), i, {j: f"{seed}:{min(i, j)}:{max(i, j)}"
                                    for j in range(n) if j != i})
           for i, a in enumerate(arrays)]
    return decode(ups, np.shape(arrays[0]))


def exposed(revealed, n, kept):
    """Kept hospitals whose own sum the server can derive from the revealed sums."""
    if not revealed:
        return []
    M = np.array([[i in s for i in range(n)] for s in revealed], float)
    r = np.linalg.matrix_rank(M)
    return [k for k in kept
            if np.linalg.matrix_rank(np.vstack([M, np.eye(n)[k]])) == r]


def _judgeable(N_ref, N_k):
    # E12's rule: the reference must hold at least a tenth as many records of
    # every class k holds, or its disagreement says nothing about k's labels.
    return not np.any(N_ref < 0.1 * N_k)


def cross_checked_screen(stats, C, d, seed=0, liars=(), withhold=True):
    """Screen and aggregate without revealing any single upload.

    stats[k] = (A_k, B_k, n_k, class_counts_k), as fl.federated_deep_elm_exact
    builds them. `liars` report a positive score whatever their upload says.
    Dropping hospital d re-aggregates d's group without it; if d shared a group
    with one other hospital, that sum IS the other hospital's upload. With
    `withhold` such a hospital is left out of the model instead of exposed
    (info["withheld"]): it costs its data, not its privacy.
    Returns (beta or None, kept, info). beta is None when the sum check caught a
    lie: the round is aborted, info["cheat_detected"] is True.
    """
    n = len(stats)
    rng = np.random.default_rng(seed)
    if n < 4:
        # A group of one would publish that hospital's upload as its "sum".
        # Too few hospitals to judge anyone privately: one masked sum, no screen.
        A, B = (masked_sum([s[j] for s in stats], seed + j) for j in (0, 1))
        return (np.linalg.solve(A + np.eye(d) / C, B), list(range(n)),
                {"cheat_detected": False, "drops": [], "withheld": [],
                 "screened": False, "revealed": 1, "exposed": []})
    perm = rng.permutation(n)
    groups = [set(perm[:n // 2].tolist()), set(perm[n // 2:].tolist())]
    revealed, cache = [], {}

    def group_sum(g):
        key = frozenset(g)
        if key not in cache:
            s = int(rng.integers(2 ** 31))
            cache[key] = tuple(masked_sum([stats[i][j] for i in g], s + j)
                               for j in (0, 1, 3))
            revealed.append(key)
        return cache[key]

    info = {"cheat_detected": False, "drops": [], "withheld": [], "screened": True}
    kept = sorted(range(n))
    while True:
        sums = [group_sum(g) if g else None for g in groups]
        betas = [np.linalg.solve(s[0] + np.eye(d) / C, s[1]) if s else None
                 for s in sums]
        if len(kept) <= 2:
            break
        scores = {}
        for gi, g in enumerate(groups):
            other = 1 - gi
            if not g or betas[other] is None:
                continue
            reports = {}
            for k in g:
                r = float(np.sum(betas[other] * stats[k][1]))
                reports[k] = abs(r) + 1.0 if k in liars else r
            truth = float(np.sum(betas[other] * sums[gi][1]))
            if abs(sum(reports.values()) - truth) > 1e-6 * (1 + abs(truth)):
                info.update(cheat_detected=True, revealed=len(revealed),
                            exposed=exposed(revealed, n, kept))
                return None, kept, info
            for k in g:
                if _judgeable(sums[other][2], stats[k][3]):
                    scores[k] = reports[k] / stats[k][2]
        if not scores:
            break
        worst = min(scores, key=scores.get)
        if scores[worst] >= 0:
            break
        info["drops"].append(worst)
        kept.remove(worst)
        for g in groups:
            g.discard(worst)
        while withhold:
            pending = [frozenset(g) for g in groups if g and frozenset(g) not in cache]
            out = exposed(revealed + pending, n, kept)
            if not out:
                break
            for k in out:
                kept.remove(k)
                info["withheld"].append(k)
                for g in groups:
                    g.discard(k)

    A = sum(s[0] for s in sums if s)
    B = sum(s[1] for s in sums if s)
    info.update(revealed=len(revealed), exposed=exposed(revealed, n, kept))
    return np.linalg.solve(A + np.eye(d) / C, B), kept, info


def self_scored_screen(stats, C, d, seed=0, liars=()):
    """E12's leave-one-out loop where each hospital computes its own score.

    The server broadcasts the masked total over the kept hospitals; hospital k
    subtracts its own statistics and reports agree_k. Private (only sums over
    'everyone kept' are revealed) and exact for honest hospitals -- but the
    server has nothing to check a report against, so a liar is never dropped.
    """
    n = len(stats)
    rng = np.random.default_rng(seed)
    kept, revealed = list(range(n)), []
    info = {"cheat_detected": False, "drops": []}
    while len(kept) > 2:
        s = int(rng.integers(2 ** 31))
        A, B, N = (masked_sum([stats[i][j] for i in kept], s + j) for j in (0, 1, 3))
        revealed.append(frozenset(kept))
        scores = {}
        for k in kept:
            Ak, Bk, nk, Nk = stats[k]
            if not _judgeable(N - Nk, Nk):
                continue
            b = np.linalg.solve(A - Ak + np.eye(d) / C, B - Bk)
            agree = float(np.sum(b * Bk)) / nk
            scores[k] = abs(agree) + 1.0 if k in liars else agree
        if not scores:
            break
        worst = min(scores, key=scores.get)
        if scores[worst] >= 0:
            break
        info["drops"].append(worst)
        kept.remove(worst)
    info.update(revealed=len(revealed) + 1, exposed=exposed(revealed, n, kept))
    return aggregate_exact([stats[i] for i in kept], C, d), kept, info


if __name__ == "__main__":
    from .data import partition_iid
    from .experiments import get_split
    from .fl import federated_deep_elm_exact

    Xtr, Xte, ytr, yte, _ = get_split()
    parts = partition_iid(len(ytr), 5, seed=0)
    plain, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
    acc = lambda m: (m.predict(Xte) == yte).mean() * 100

    # 1. Rank audit: {0,1},{2,3,4} hides everyone; adding {1} exposes 0 and 1.
    assert exposed([{0, 1}, {2, 3, 4}], 5, range(5)) == []
    assert exposed([{0, 1}, {2, 3, 4}, {1}], 5, range(5)) == [0, 1]
    print("OK  exposure audit finds hospitals the revealed sums isolate")

    for mode in ("secure", "self"):
        # 2. Honest federation: nobody dropped, model exact (to mask round-off).
        m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, screen=mode)
        assert m.kept == [0, 1, 2, 3, 4], (mode, m.kept)
        assert np.allclose(m.beta, plain.beta, atol=1e-6), mode
        assert m.screen_info["exposed"] == [], (mode, m.screen_info)
        # 3. A label-flipping hospital that reports honestly is dropped.
        m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, poison=(0,),
                                        screen=mode)
        assert 0 not in m.kept, (mode, m.kept)
        print(f"OK  {mode}: honest run exact and unexposed; flipping hospital dropped "
              f"({acc(m):.2f}%)")

    # 3a. Fewer than 4 hospitals: no group of one is ever published.
    for k in (2, 3):
        p3 = partition_iid(len(ytr), k, seed=0)
        m, _ = federated_deep_elm_exact(p3, Xtr, ytr, seed=42, poison=(0,),
                                        screen="secure")
        assert not m.screen_info["screened"] and m.screen_info["exposed"] == []
    print("OK  2-3 hospitals: one masked sum, no screening, nobody exposed")

    # 3b. Attacker 0 sharing a group with one honest hospital: without
    #     withholding the partner is exposed; with it, the partner is left out.
    for s in range(20):
        un, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, poison=(0,),
                                         screen="secure-unprotected", mask_seed=s)
        if un.screen_info["exposed"]:
            break
    m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, poison=(0,),
                                    screen="secure", mask_seed=s)
    assert m.screen_info["exposed"] == [] and m.screen_info["withheld"], m.screen_info
    print(f"OK  partner of a dropped attacker: exposed {un.screen_info['exposed']} "
          f"without withholding, withheld {m.screen_info['withheld']} with it")

    # 4. The same hospital lying about its score: caught by the sum check under
    #    cross-checked screening, kept (undetected) under self-scoring.
    m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, poison=(0,),
                                    screen="secure", liars=(0,))
    assert m.screen_info["cheat_detected"] and m.beta is None
    m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, poison=(0,),
                                    screen="self", liars=(0,))
    assert 0 in m.kept and not m.screen_info["cheat_detected"]
    print(f"OK  lying attacker: sum check catches it; self-scoring keeps it "
          f"({acc(m):.2f}%)")
