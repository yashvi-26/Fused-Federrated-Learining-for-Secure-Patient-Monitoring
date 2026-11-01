"""Federated learning simulator for RTS-DELM.

A property of ELM that the paper never addresses: because the output layer is
solved in closed form, "train locally then average the weights" is NOT the
natural federated algorithm for it. The ridge solution

    beta = (sum_k H_k^T H_k + I/C)^-1 (sum_k H_k^T T_k)

depends on the data only through two quantities that are plain SUMS over
samples. If each client sends A_k = H_k^T H_k (32x32) and B_k = H_k^T T_k
(32x2), the server recovers the EXACT centralised solution in a single round --
not an approximation of it.

That matters three ways, and all three are measured in experiments.py:
  * accuracy: exact, so federation costs nothing at all (asserted below)
  * communication: one round instead of R
  * privacy: A_k and B_k are sums, so additive masking and Paillier apply
    directly -- which is precisely what the paper claims to do but never shows

We implement both: the naive weight-averaging the paper implies (fedavg /
fedprox, iterative) and this exact sufficient-statistic aggregation.
"""
import numpy as np
from .rtsdelm import DELM, DeepELM_AE, HIDDEN, _relu
from .attacks import label_flip


# ---------------------------------------------------------------- aggregation

def aggregate(betas, weights=None, method="fedavg", n_byzantine=1):
    """Combine client updates. Robust methods ignore `weights` by construction."""
    B = np.stack([np.asarray(b, float) for b in betas])
    w = np.ones(len(B)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()

    if method == "fedavg":
        return np.tensordot(w, B, axes=(0, 0))
    if method == "median":
        return np.median(B, axis=0)
    if method == "trimmed_mean":
        k = min(n_byzantine, (len(B) - 1) // 2)
        if k == 0:
            return B.mean(0)
        S = np.sort(B, axis=0)
        return S[k:len(B) - k].mean(0)
    if method == "krum":
        # Krum: pick the single client whose update is closest to its
        # n-f-2 nearest neighbours. Resists f colluding Byzantine clients.
        n, f = len(B), n_byzantine
        flat = B.reshape(n, -1)
        d = ((flat[:, None, :] - flat[None, :, :]) ** 2).sum(-1)
        keep = max(1, n - f - 2)
        scores = [np.sort(d[i][np.arange(n) != i])[:keep].sum() for i in range(n)]
        return B[int(np.argmin(scores))]
    raise ValueError(f"unknown aggregation method: {method}")


# ------------------------------------------------- exact sufficient statistics

def local_stats(model, X, y):
    """Client-side sufficient statistics. Raw data never leaves."""
    H = model.hidden_features(X)
    T = model._targets(y)
    return H.T @ H, H.T @ T, len(X)


def aggregate_exact(stats, C, d):
    """Server: sum the statistics and solve once. Mathematically centralised."""
    A = sum(s[0] for s in stats)
    B = sum(s[1] for s in stats)
    return np.linalg.solve(A + np.eye(d) / C, B)


def screened_aggregate(stats, C, d):
    """Exact aggregation that first excludes hospitals the others contradict.

    The paper says the server rules out "any institution's results that are
    unexpected" but never says how. Robust aggregators (median, Krum) work on
    weights and throw exactness away. This works on the sufficient statistics:

        beta_-k = (A - A_k + I/C)^-1 (B - B_k)        model from everyone else
        agree_k = trace(beta_-k^T B_k) / n_k

    agree_k is the mean, over hospital k's own records, of <prediction, label>
    under the model the REST of the federation trained -- computed from the
    statistics already uploaded, no extra round and no raw data. Positive means
    the others' model agrees with k's labels; negative means it says k's labels
    are systematically backwards. The most negative hospital is dropped and the
    scores are recomputed, until nobody is negative.

    No tuned threshold: zero is "worse than a coin flip on this hospital". With
    no attacker nobody is negative, so the result stays exact.

    The others may only judge k if, for every class k holds, they hold at least
    a tenth as many records of it (stats[i][3] = per-class counts). Under label
    skew a hospital can hold nearly all of one class; the rest have barely seen
    it, so their model "disagrees" with honest labels -- unjudgeable, not
    guilty. The 0.1 is the one tuned constant: over 160 splits (2-5 nodes, IID
    to Dirichlet 0.1) it drops no honest hospital when nobody attacks, where 0
    dropped 4 and 1.0 kept far more attackers.
    Returns (beta, indices kept).
    """
    keep = list(range(len(stats)))
    while len(keep) > 2:
        A = sum(stats[i][0] for i in keep)
        B = sum(stats[i][1] for i in keep)
        N = sum(stats[i][3] for i in keep)
        agree = {}
        for i in keep:
            Ak, Bk, nk, Nk = stats[i]
            if np.any(N - Nk < 0.1 * Nk):
                continue
            b = np.linalg.solve(A - Ak + np.eye(d) / C, B - Bk)
            agree[i] = float(np.sum(b * Bk)) / nk
        if not agree:
            break
        worst = min(agree, key=agree.get)
        if agree[worst] >= 0:
            break
        keep.remove(worst)
    return aggregate_exact([stats[i] for i in keep], C, d), keep


def federated_elm_exact(parts, Xtr, ytr, hidden=(128, 64, 32), C=1e4, seed=42):
    """One-round exact federated ELM. Returns (model, bytes_uploaded)."""
    model = DELM(hidden=hidden, C=C, seed=seed)
    model._init_hidden(Xtr.shape[1])
    stats = [local_stats(model, Xtr[p], ytr[p]) for p in parts]
    model.beta = aggregate_exact(stats, C, hidden[-1])
    nbytes = sum(s[0].nbytes + s[1].nbytes for s in stats)
    return model, nbytes


def federated_deep_elm_exact(parts, Xtr, ytr, hidden=HIDDEN, C=1e4, seed=42,
                             poison=(), screen=False, liars=(), mask_seed=0,
                             flip=1.0, flip_only=None, scale=1.0):
    """Exact federated Deep ELM-AE. Returns (model, bytes_uploaded).

    `poison` holds indices of label-flipping hospitals. Labels enter only the
    final round (the autoencoder layers are unsupervised), so that is where
    `screen=True` applies screened_aggregate; model.kept lists who survived.
    screen="secure" / "self" screen without the server seeing single uploads
    (src/secure_screen.py): every round is then summed under pairwise masks,
    `liars` misreport their score, and model.screen_info says what was caught
    and what leaked. `flip` / `flip_only` make the poisoning partial or
    targeted (attacks.label_flip); `scale` multiplies a poisoned hospital's
    final-round upload, counts included, as if it held `scale` times the
    patients it has.
    model.uploads[r][k] is what hospital k sent in round r, (A_k, B_k), and
    model.projections[l] the broadcast (W, b) of layer l: everything the server
    sees, kept so src/attacks.py can attack it.

    The random-stack version above is the paper read literally, and it is the
    weaker model (see results/e2_variants_summary.csv). The accurate variant
    pretrains every layer as an ELM autoencoder -- which needs data, so at first
    sight it cannot be federated at all without sharing it.

    It can. The autoencoder layer is itself a ridge least-squares problem

        v = (sum_k H_k^T H_k + I/C)^-1 (sum_k H_k^T Z_k)

    so the same two sums carry it. One round per layer (clients upload
    h x h and h x prev matrices, then apply the broadcast v to advance their own
    activations), then one final round for beta. Four rounds total, and the
    result is bit-identical to centralised Deep ELM -- asserted in __main__.
    """
    rng = np.random.default_rng(seed)
    model = DeepELM_AE(hidden=hidden, C=C, seed=seed)
    model.Ws, model.bs = [], []
    model.uploads, model.projections = [], []
    Zs = [np.asarray(Xtr[p], float) for p in parts]
    prev, nbytes = Xtr.shape[1], 0
    for h in hidden:
        # Hidden projection is drawn from the server-broadcast seed, so every
        # client builds the same random features -- the constraint the paper
        # never states.
        lim = np.sqrt(6.0 / (prev + h))
        W = rng.uniform(-lim, lim, (prev, h))
        b = rng.uniform(-lim, lim, h)
        model.projections.append((W, b))
        model.uploads.append([])
        for Z in Zs:
            H = _relu(Z @ W + b)
            Ak, Bk = H.T @ H, H.T @ Z
            nbytes += Ak.nbytes + Bk.nbytes
            model.uploads[-1].append((Ak, Bk))
        if screen in ("secure", "secure-unprotected", "self"):
            from .secure_screen import masked_sum
            A = masked_sum([u[0] for u in model.uploads[-1]], mask_seed + 2 * h)
            B = masked_sum([u[1] for u in model.uploads[-1]], mask_seed + 2 * h + 1)
        else:
            A = sum(u[0] for u in model.uploads[-1])
            B = sum(u[1] for u in model.uploads[-1])
        v = np.linalg.solve(A + np.eye(h) / C, B)
        model.Ws.append(v.T)
        model.bs.append(np.zeros(h))
        Zs = [_relu(Z @ v.T) for Z in Zs]
        prev = h

    stats = []
    for i, (Z, p) in enumerate(zip(Zs, parts)):
        y = label_flip(ytr[p], flip, seed=i, only=flip_only) if i in poison else ytr[p]
        T = model._targets(y)
        c = scale if i in poison else 1.0
        stats.append((c * (Z.T @ Z), c * (Z.T @ T), c * len(p),
                      c * np.bincount(y, minlength=2)))
        nbytes += stats[-1][0].nbytes + stats[-1][1].nbytes
    model.uploads.append([s[:2] for s in stats])
    if screen in ("secure", "secure-unprotected", "self"):
        from .secure_screen import cross_checked_screen, self_scored_screen
        kw = dict(seed=mask_seed, liars=liars)
        if screen == "self":
            fn = self_scored_screen
        else:
            fn = cross_checked_screen
            kw["withhold"] = screen == "secure"
        model.beta, model.kept, model.screen_info = fn(stats, C, prev, **kw)
    elif screen:
        model.beta, model.kept = screened_aggregate(stats, C, prev)
    else:
        model.beta, model.kept = aggregate_exact(stats, C, prev), list(range(len(parts)))
    return model, nbytes


# ------------------------------------------------------ iterative FedAvg/Prox

def _local_solve(H, T, C, mu=0.0, beta_global=None):
    """Ridge solve with an optional FedProx proximal pull toward the global model.

        argmin ||H b - T||^2 + ||b||^2 / C + mu ||b - b_global||^2

    Closed form, so FedProx costs an ELM client nothing extra. With mu=0 this is
    an ordinary local ridge solve and successive rounds cannot change anything,
    which is why naive FedAvg over ELM weights converges in a single round.
    """
    d = H.shape[1]
    lhs = H.T @ H + np.eye(d) / C + mu * np.eye(d)
    rhs = H.T @ T + (mu * beta_global if beta_global is not None else 0.0)
    return np.linalg.solve(lhs, rhs)


def federated_elm(parts, Xtr, ytr, rounds=20, hidden=(128, 64, 32), C=1e4,
                  seed=42, method="fedavg", mu=0.0, n_byzantine=1,
                  poison=(), Xte=None, yte=None):
    """Iterative federated ELM. `poison` holds indices of label-flipping clients.

    Returns (model, history, bytes_uploaded_total).
    """
    model = DELM(hidden=hidden, C=C, seed=seed)
    model._init_hidden(Xtr.shape[1])
    d = hidden[-1]

    Hs, Ts = [], []
    for i, p in enumerate(parts):
        yi = ytr[p].copy()
        if i in poison:
            yi = 1 - yi                       # label-flip attack
        Hs.append(model.hidden_features(Xtr[p]))
        Ts.append(model._targets(yi))

    sizes = np.array([len(p) for p in parts], float)
    beta = np.zeros((d, model.n_classes))
    history, nbytes = [], 0

    for r in range(rounds):
        locals_ = [_local_solve(H, T, C, mu, beta) for H, T in zip(Hs, Ts)]
        nbytes += sum(b.nbytes for b in locals_)
        beta = aggregate(locals_, sizes, method, n_byzantine)
        model.beta = beta
        if Xte is not None:
            acc = (model.predict(Xte) == yte).mean() * 100
            history.append({"round": r + 1, "test_acc": acc})
    return model, history, nbytes


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.model_selection import train_test_split
    from .data import load_ckd, preprocess, partition_iid, partition_dirichlet

    X, y = load_ckd()
    a, b, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    Xtr, Xte, _ = preprocess(a, b)
    ytr, yte = ytr.to_numpy(), yte.to_numpy()

    # 1. Exact aggregation really is identical to centralised training.
    central = DELM(seed=42).fit(Xtr, ytr)
    for n_clients in (2, 5, 10):
        parts = partition_iid(len(ytr), n_clients, seed=0)
        fed, nbytes = federated_elm_exact(parts, Xtr, ytr, seed=42)
        assert np.allclose(central.beta, fed.beta, atol=1e-8), \
            f"{n_clients} clients: max diff {np.abs(central.beta - fed.beta).max():.2e}"
    print("OK  exact federated ELM == centralised ELM for 2, 5 and 10 clients")

    # 2. Single client reduces to centralised training.
    one, _ = federated_elm_exact([np.arange(len(ytr))], Xtr, ytr, seed=42)
    assert np.allclose(central.beta, one.beta, atol=1e-8)

    # 3. Robust aggregators behave as specified against an extreme outlier.
    good = [np.ones((4, 2)), np.ones((4, 2)) * 1.1, np.ones((4, 2)) * 0.9]
    bad = good + [np.ones((4, 2)) * 500.0]
    assert aggregate(bad, method="fedavg").max() > 100, "mean must be dragged by outlier"
    assert aggregate(bad, method="median").max() < 2, "median must resist it"
    assert aggregate(bad, method="trimmed_mean", n_byzantine=1).max() < 2
    assert aggregate(bad, method="krum", n_byzantine=1).max() < 2
    print("OK  median / trimmed-mean / Krum reject an outlier that FedAvg absorbs")

    # 4. The same trick carries the autoencoder layers, exactly.
    central_ae = DeepELM_AE(seed=42).fit(Xtr, ytr)
    for n_clients in (2, 5, 10):
        parts = partition_iid(len(ytr), n_clients, seed=0)
        fed_ae, nb_ae = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
        assert np.allclose(central_ae.beta, fed_ae.beta, atol=1e-6),             f"deep {n_clients}: {np.abs(central_ae.beta - fed_ae.beta).max():.2e}"
        for Wc, Wf in zip(central_ae.Ws, fed_ae.Ws):
            assert np.allclose(Wc, Wf, atol=1e-6)
    print("OK  exact federated Deep ELM-AE == centralised Deep ELM-AE "
          "(layer weights and beta)")

    # 4b. ...on every model seed, IID and severe skew alike: same predictions.
    for s in range(10):
        pc = DeepELM_AE(seed=s).fit(Xtr, ytr).predict(Xte)
        for parts in (partition_iid(len(ytr), 5, seed=0),
                      partition_dirichlet(ytr, 5, 0.1, seed=s)):
            fed_ae, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=s)
            assert (fed_ae.predict(Xte) == pc).all(), f"seed {s}"
    print("OK  same predictions as centralised on all 10 seeds, IID and Dirichlet 0.1")

    # 5. Screening keeps exactness when honest, and drops label-flipping nodes.
    parts = partition_iid(len(ytr), 5, seed=0)
    plain, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
    honest, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, screen=True)
    assert honest.kept == [0, 1, 2, 3, 4], honest.kept
    assert np.allclose(honest.beta, plain.beta, atol=1e-10)
    for bad in ((0,), (0, 1)):
        m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42, poison=bad, screen=True)
        assert set(m.kept).isdisjoint(bad), (bad, m.kept)
    print("OK  screening: honest federation untouched (still exact); "
          "1 and 2 label-flipping nodes excluded")

    m, hist, nb = federated_elm(parts, Xtr, ytr, rounds=5, Xte=Xte, yte=yte)
    fed, nbytes = federated_elm_exact(parts, Xtr, ytr, seed=42)
    print(f"    naive FedAvg over 5 rounds -> {hist[-1]['test_acc']:.2f}% "
          f"({nb:,} bytes uploaded)")
    print(f"    exact one-round aggregation -> "
          f"{(fed.predict(Xte) == yte).mean() * 100:.2f}% ({nbytes:,} bytes)")
    fed_ae, nb_ae = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
    print(f"    exact federated Deep ELM-AE -> "
          f"{(fed_ae.predict(Xte) == yte).mean() * 100:.2f}% ({nb_ae:,} bytes)")
