"""Exact federated Deep ELM-AE over a real network: one process per hospital.

    python -m src.net server   --hospitals 4 [--host 0.0.0.0] [--port 6000]
    python -m src.net hospital --data site:Cleveland --server HOST:6000
    python -m src.net local    --hospitals 4      # server + hospitals on this machine
    python -m src.net check                        # self-check, see bottom

Same rounds as fl.federated_deep_elm_exact: one preprocessing round (column
sums), one per autoencoder layer, one for beta. Every upload is masked:
hospitals agree a secret with every peer by Diffie-Hellman (public keys relayed
by the server, which cannot derive the secrets), and mask with secure_screen's
exact integer masks, a fresh stream per round. The server only ever decodes
totals. A hospital that disconnects mid-round is dropped and the round restarts
among the survivors with masks between them only (Bonawitz et al.'s
secret-shared recovery avoids the restart; not implemented).

Transport is multiprocessing.connection: authenticated (HMAC with the shared
authkey) framed messages over TCP, standard library only. It pickles, so run
it only between machines that share the authkey -- a LAN demo, not the internet.
The server is assumed honest-but-curious: one that swapped public keys could
unmask uploads.
"""
import argparse
import hashlib
import os
import pickle
import secrets
import time
from multiprocessing import Process
from multiprocessing.connection import Client, Listener

import numpy as np

from .data import (load_heart, HEART_SITES, client_summary, combine_summaries,
                   apply_transform, partition_iid)
from .rtsdelm import DeepELM_AE, HIDDEN, _relu
from .secure_screen import encode, add_masks, decode

AUTHKEY = os.environ.get("FL_AUTHKEY", "minor-project-demo").encode()
SEED, C = 42, 1e4


# ------------------------------------------------- Diffie-Hellman, RFC 3526

def _pi_bits(n):
    """floor(pi * 2^n) by Machin's formula in integer arithmetic."""
    guard = n + 64
    def atan_inv(x):
        s, t, k, x2 = 0, (1 << guard) // x, 1, x * x
        while t:
            s += t // k if (k // 2) % 2 == 0 else -(t // k)
            t //= x2
            k += 2
        return s
    return (16 * atan_inv(5) - 4 * atan_inv(239)) >> 64


# RFC 3526 group 14 (2048-bit MODP), defined from pi rather than pasted as hex;
# check() compares its leading digits with the RFC.
P = 2 ** 2048 - 2 ** 1984 - 1 + 2 ** 64 * (_pi_bits(1918) + 124476)
G = 2


def _pair_seed(secret, me, peer, tag):
    lo, hi = min(me, peer), max(me, peer)
    return hashlib.sha256(f"{secret}:{lo}:{hi}:{tag}".encode()).hexdigest()


def _pack(ints):
    return b"".join(v.to_bytes(40, "little") for v in ints)


def _unpack(blob):
    return [int.from_bytes(blob[i:i + 40], "little") for i in range(0, len(blob), 40)]


# ------------------------------------------------------------------ hospital

def load_part(spec, test_size=0.30):
    """'site:Cleveland' = that hospital's own patients; 'iid:2/6' = part 2 of 6 of
    all four sites' patients. Returns (X_train df, y_train, X_test df, y_test)."""
    from sklearn.model_selection import train_test_split
    from .experiments import _heart_cols, HEART_FEATURES, HEART_KEEP
    X, y, site = load_heart()
    X, y, site = _heart_cols(X, HEART_FEATURES[HEART_KEEP]), y.to_numpy(), site.to_numpy()
    tr, te = [], []
    for k in HEART_SITES:                      # same per-site split as E18/E19
        idx = np.flatnonzero(site == k)
        a, b = train_test_split(idx, test_size=test_size, random_state=0, stratify=y[idx])
        tr.append((k, a))
        te.append((k, b))
    kind, arg = spec.split(":", 1)
    if kind == "site":
        a, b = dict(tr)[arg], dict(te)[arg]
    else:
        i, n = (int(v) for v in arg.split("/"))
        all_tr = np.concatenate([a for _, a in tr])
        a, b = all_tr[partition_iid(len(all_tr), n, seed=0)[i]], \
            np.concatenate([b for _, b in te])
    return X.iloc[a], y[a], X.iloc[b], y[b]


def hospital(spec, address, drop_at=None, kx="dh"):
    """Run one hospital. drop_at='layer1' exits mid-round to test drop-out.
    kx picks how pair secrets are agreed: 'dh' (default), 'ecdh', 'rsa', 'rsa3072'
    (see src/keyx.py)."""
    from .keyx import KeyExchange
    Xtr, ytr, Xte, yte = load_part(spec)
    cols = list(Xtr.columns)
    kex = KeyExchange(kx)
    conn = Client(address, authkey=AUTHKEY)
    conn.send(("hello", spec, len(ytr), kex.public(), kx))
    _, me, pubs = conn.recv()
    incoming = None
    if kex.interactive:                     # RSA key transport: one extra relayed round
        conn.send(("keys", kex.outgoing(me, pubs)))
        _, incoming = conn.recv()
    shared = kex.agree(me, pubs, incoming)

    active = list(pubs)  # survivors so far; a dropped hospital stays dropped

    def upload(tag, arr):
        """Send arr masked; redo with the survivors if the server says so."""
        attempt = 0
        while True:
            seeds = {j: _pair_seed(shared[j], me, j, f"{tag}:{attempt}")
                     for j in active if j != me}
            conn.send(("up", tag, _pack(add_masks(encode(arr), me, seeds))))
            msg = conn.recv()
            if msg[0] != "redo":
                return msg
            active[:], attempt = msg[1], attempt + 1

    summ = client_summary(Xtr, cols, [])
    vec = np.concatenate([[summ["n"]], summ["count"], summ["s1"], summ["s2"]])
    _, total = upload("prep", vec)
    n, d = int(round(total[0])), len(cols)
    count, s1, s2 = (total[1 + i * d:1 + (i + 1) * d] for i in range(3))
    import pandas as pd
    as_series = lambda v: pd.Series(v, index=cols)
    prm = combine_summaries([{"n": n, "count": as_series(count), "s1": as_series(s1),
                              "s2": as_series(s2), "cat": {}}])
    Z, Zte = apply_transform(Xtr, prm), apply_transform(Xte, prm)

    rng = np.random.default_rng(SEED)          # same projections at every site
    model = DeepELM_AE(hidden=HIDDEN, C=C, seed=SEED)
    model.Ws, model.bs, prev = [], [], Z.shape[1]
    for li, h in enumerate(HIDDEN, 1):
        lim = np.sqrt(6.0 / (prev + h))
        W, b = rng.uniform(-lim, lim, (prev, h)), rng.uniform(-lim, lim, h)
        H = _relu(Z @ W + b)
        if drop_at == f"layer{li}":
            conn.close()
            return
        _, v = upload(f"layer{li}", np.concatenate([(H.T @ H).ravel(), (H.T @ Z).ravel()]))
        model.Ws.append(v.T)
        model.bs.append(np.zeros(h))
        Z, prev = _relu(Z @ v.T), h
    T = model._targets(ytr)
    _, model.beta = upload("beta", np.concatenate([(Z.T @ Z).ravel(), (Z.T @ T).ravel()]))
    conn.send(("eval", float((model.predict(Zte) == yte).mean() * 100), len(yte),
               {"keygen_s": kex.keygen_s, "agree_s": kex.agree_s}))
    conn.close()


# -------------------------------------------------------------------- server

def server(n_hospitals, host="127.0.0.1", port=6000, log=print):
    """Coordinate one federated training. Returns what it saw and measured."""
    out = {"rounds": [], "dropped": [], "evals": {}}
    with Listener((host, port), authkey=AUTHKEY) as lst:
        log(f"server: waiting for {n_hospitals} hospitals on {host}:{port}")
        conns, pubs, names = {}, {}, {}
        t0 = time.perf_counter()
        scheme = "dh"
        for i in range(n_hospitals):
            c = lst.accept()
            hello = c.recv()
            spec, n, pub = hello[1:4]
            scheme = hello[4] if len(hello) > 4 else "dh"
            conns[i], pubs[i], names[i] = c, pub, spec
            log(f"server: hospital {i} joined ({spec}, {n} patients)")
        out["connect_s"] = time.perf_counter() - t0
        t_kx = time.perf_counter()
        for i, c in conns.items():
            c.send(("setup", i, pubs))
        if scheme.startswith("rsa"):
            # Key transport: relay each ciphertext to the hospital it is for.
            inbox = {i: {} for i in conns}
            for i, c in conns.items():
                _, cts = c.recv()
                for j, ct in cts.items():
                    inbox[j][i] = ct
            for i, c in conns.items():
                c.send(("keys", inbox[i]))
        out["kx_scheme"] = scheme
        out["kx_relay_s"] = time.perf_counter() - t_kx

        def gather(tag):
            """One masked round. Returns the decoded total."""
            t, nbytes, tries = time.perf_counter(), 0, 0
            while True:
                ups, lost = {}, []
                for i, c in conns.items():
                    try:
                        _, got_tag, blob = c.recv()
                        assert got_tag == tag, (got_tag, tag)
                        ups[i], nbytes = _unpack(blob), nbytes + len(blob)
                    except (EOFError, ConnectionError, OSError):
                        lost.append(i)
                if not lost:
                    break
                for i in lost:
                    log(f"server: hospital {i} ({names[i]}) dropped in {tag}; redoing")
                    conns.pop(i)
                    out["dropped"].append((tag, names[i]))
                tries += 1
                for c in conns.values():
                    c.send(("redo", sorted(conns)))
            first = next(iter(ups.values()))
            total = decode(list(ups.values()), (len(first),))
            out["rounds"].append({"round": tag, "seconds": time.perf_counter() - t,
                                  "bytes_up": nbytes, "senders": len(ups),
                                  "restarts": tries})
            return total

        def broadcast(tag, arr):
            for c in conns.values():
                c.send((tag, arr))

        t_train = time.perf_counter()
        broadcast("prep", gather("prep"))
        for li, h in enumerate(HIDDEN, 1):
            flat = gather(f"layer{li}")
            prev = (len(flat) - h * h) // h
            A, B = flat[:h * h].reshape(h, h), flat[h * h:].reshape(h, prev)
            broadcast(f"layer{li}", np.linalg.solve(A + np.eye(h) / C, B))
        h = HIDDEN[-1]
        flat = gather("beta")
        A, B = flat[:h * h].reshape(h, h), flat[h * h:].reshape(h, -1)
        out["beta"] = np.linalg.solve(A + np.eye(h) / C, B)
        broadcast("beta", out["beta"])
        out["train_s"] = time.perf_counter() - t_train
        for i, c in conns.items():
            msg = c.recv()
            acc, n_test = msg[1], msg[2]
            out["evals"][names[i]] = (acc, n_test)
            if len(msg) > 3:
                out.setdefault("kx_times", {})[names[i]] = msg[3]
            log(f"server: {names[i]} reports {acc:.2f}% on its {n_test} test patients")
            c.close()
    return out


def run_local(specs, port=0, drop=None):
    """Server in this process, one OS process per hospital, over localhost TCP.
    drop = (index, 'layerK') makes that hospital disconnect mid-round."""
    if not port:
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    procs = [Process(target=hospital, args=(sp, ("127.0.0.1", port),
                                            drop[1] if drop and drop[0] == i else None))
             for i, sp in enumerate(specs)]
    for p in procs:
        p.start()
        time.sleep(0.2)
    try:
        return server(len(specs), port=port, log=lambda *_: None)
    finally:
        for p in procs:
            p.join(timeout=60)


def check():
    """Self-check: the network run equals the in-process simulator."""
    from .fl import federated_deep_elm_exact
    assert format(P, "x").startswith("ffffffffffffffffc90fdaa22168c234c4c6628b80dc1cd1"), \
        "RFC 3526 group 14 prime"
    assert pow(G, (P - 1) // 2, P) in (1, P - 1)
    print("OK  RFC 3526 2048-bit prime rebuilt from pi")

    specs = [f"site:{k}" for k in HEART_SITES]
    parts = [load_part(sp) for sp in specs]
    cols = list(parts[0][0].columns)
    import pandas as pd
    Xtr = pd.concat([p[0] for p in parts])
    ytr = np.concatenate([p[1] for p in parts])
    prm = combine_summaries([client_summary(p[0], cols, []) for p in parts])
    idx = np.split(np.arange(len(ytr)), np.cumsum([len(p[1]) for p in parts])[:-1])
    sim, _ = federated_deep_elm_exact(idx, apply_transform(Xtr, prm), ytr, seed=SEED)

    out = run_local(specs)
    assert np.allclose(out["beta"], sim.beta, atol=1e-8), \
        np.abs(out["beta"] - sim.beta).max()
    print(f"OK  4 hospital processes over TCP == in-process simulator "
          f"(max |beta diff| {np.abs(out['beta'] - sim.beta).max():.1e})")
    for k, (acc, n) in out["evals"].items():
        print(f"    {k:22s} {acc:6.2f}% on {n} own test patients")

    out = run_local(specs, drop=(3, "layer2"))
    assert out["dropped"] == [("layer2", specs[3])] and len(out["evals"]) == 3
    print(f"OK  {specs[3]} disconnects in layer 2: round restarts, 3 survivors finish")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["server", "hospital", "local", "check"])
    ap.add_argument("--hospitals", type=int, default=4)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--data", help="site:<name> or iid:<i>/<n>")
    ap.add_argument("--server", help="HOST:PORT")
    ap.add_argument("--kx", default="dh", choices=["dh", "dh_ossl", "ecdh", "rsa", "rsa3072"],
                    help="pair-secret scheme (hospitals must all use the same one)")
    a = ap.parse_args()
    if a.role == "server":
        server(a.hospitals, a.host, a.port)
    elif a.role == "hospital":
        host, port = a.server.rsplit(":", 1)
        hospital(a.data, (host, int(port)), kx=a.kx)
    elif a.role == "local":
        specs = ([f"site:{k}" for k in HEART_SITES] if a.hospitals == 4
                 else [f"iid:{i}/{a.hospitals}" for i in range(a.hospitals)])
        out = run_local(specs, a.port if a.port != 6000 else 0)
        for r in out["rounds"]:
            print(f"{r['round']:7s} {r['seconds'] * 1000:8.1f} ms  "
                  f"{r['bytes_up'] / 1024:9.1f} KiB up")
        for k, (acc, n) in out["evals"].items():
            print(f"{k:22s} {acc:6.2f}% on {n} test patients")
    else:
        check()
