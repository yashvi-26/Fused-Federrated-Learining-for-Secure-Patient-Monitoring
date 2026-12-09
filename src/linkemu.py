"""Two-laptop topology on one machine, with the Wi-Fi hop emulated.

Laptop A runs the server plus Cleveland and Hungary (loopback, as in the guide).
Laptop B's hospitals (Switzerland, VA Long Beach) reach the server through a TCP
relay that imposes a one-way delay with jitter and a shared bandwidth cap per
direction, the way two programs on one laptop share one Wi-Fi radio.

The protocol, masking and model are the unmodified src.net code; only the
link between "laptop B" and "laptop A" is emulated.

    python -m src.linkemu          -> results/e23_two_laptop_raw.csv, e23_two_laptop.csv
"""
import csv
import random
import socket
import threading
import time
from multiprocessing import Process

import numpy as np

from .data import HEART_SITES
from .net import hospital, server

PROFILES = [  # name, one-way delay ms, jitter ms, Mbit/s per direction
    ("Loopback (no Wi-Fi hop)", 0.0, 0.0, None),
    ("Router Wi-Fi, 5 GHz", 2.0, 1.0, 120.0),
    ("Phone hotspot, 2.4 GHz", 6.0, 3.0, 30.0),
    ("Congested hotspot", 15.0, 8.0, 8.0),
]


class Bucket:
    """Bandwidth shared by every connection crossing the link in one direction."""

    def __init__(self, mbit):
        self.rate = None if mbit is None else mbit * 1e6 / 8  # bytes/s
        self.free_at = 0.0
        self.lock = threading.Lock()

    def reserve(self, n):
        if self.rate is None:
            return time.perf_counter()
        with self.lock:
            start = max(time.perf_counter(), self.free_at)
            self.free_at = start + n / self.rate
            return self.free_at


def _pipe(src, dst, bucket, delay, jitter, stats, key):
    q, cv, done = [], threading.Condition(), [False]

    def reader():
        while True:
            try:
                b = src.recv(65536)
            except OSError:
                b = b""
            if not b:
                with cv:
                    done[0] = True
                    cv.notify()
                return
            sent_by = bucket.reserve(len(b))  # serialisation on the radio
            d = max(0.0, random.gauss(delay, jitter / 2)) / 1000 if delay else 0.0
            with cv:
                q.append((sent_by + d, b))
                cv.notify()
            stats[key] += len(b)

    def writer():
        last = 0.0
        while True:
            with cv:
                while not q and not done[0]:
                    cv.wait()
                if not q and done[0]:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    return
                due, b = q.pop(0)
            due = max(due, last)  # TCP keeps order
            w = due - time.perf_counter()
            if w > 0:
                time.sleep(w)
            last = due
            try:
                dst.sendall(b)
            except OSError:
                return

    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=writer, daemon=True).start()


def relay(listen_port, target, delay, jitter, mbit, stats, ready):
    up, down = Bucket(mbit), Bucket(mbit)
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", listen_port))
    ls.listen()
    ready.set()
    ls.settimeout(1.0)
    while not stats["stop"]:
        try:
            c, _ = ls.accept()
        except socket.timeout:
            continue
        s = socket.create_connection(target)
        for so in (c, s):
            so.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _pipe(c, s, up, delay, jitter, stats, "up_bytes")
        _pipe(s, c, down, delay, jitter, stats, "down_bytes")
    ls.close()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_once(profile, drop=None, kx="dh"):
    name, delay, jitter, mbit = profile
    sport, rport = _free_port(), _free_port()
    stats = {"up_bytes": 0, "down_bytes": 0, "stop": False}
    ready = threading.Event()
    threading.Thread(target=relay, args=(rport, ("127.0.0.1", sport), delay, jitter,
                                         mbit, stats, ready), daemon=True).start()
    ready.wait()
    specs = [f"site:{k}" for k in HEART_SITES]
    laptop_b = {"site:Switzerland", "site:VA Long Beach"}
    result = {}
    t = threading.Thread(target=lambda: result.update(
        server(4, "127.0.0.1", sport, log=lambda *_: None)))
    t.start()
    time.sleep(0.3)
    procs = []
    for sp in specs:
        port = rport if sp in laptop_b else sport
        d = drop[1] if drop and drop[0] == sp else None
        p = Process(target=hospital, args=(sp, ("127.0.0.1", port), d, kx))
        p.start()
        procs.append(p)
        time.sleep(0.2)
    t.join(timeout=600)
    for p in procs:
        p.join(timeout=60)
    stats["stop"] = True
    return result, stats


def _simulator_beta():
    """The in-process simulator's model, as in src.net.check."""
    import pandas as pd
    from .data import apply_transform, client_summary, combine_summaries
    from .fl import federated_deep_elm_exact
    from .net import SEED, load_part
    parts = [load_part(f"site:{k}") for k in HEART_SITES]
    cols = list(parts[0][0].columns)
    Xtr = pd.concat([p[0] for p in parts])
    ytr = np.concatenate([p[1] for p in parts])
    prm = combine_summaries([client_summary(p[0], cols, []) for p in parts])
    idx = np.split(np.arange(len(ytr)), np.cumsum([len(p[1]) for p in parts])[:-1])
    sim, _ = federated_deep_elm_exact(idx, apply_transform(Xtr, prm), ytr, seed=SEED)
    return sim.beta


def _plain_reference(drop_site=None, drop_layer=2):
    """Same rounds as src.net with plain (unmasked) sums, computed in one
    process: the model the network run must reproduce. A dropped site counts in
    every round before drop_layer and in none from it on."""
    import pandas as pd
    from .data import apply_transform, client_summary, combine_summaries
    from .net import C, SEED, load_part
    from .rtsdelm import DeepELM_AE, HIDDEN, _relu
    specs = [f"site:{k}" for k in HEART_SITES]
    parts = {sp: load_part(sp) for sp in specs}
    cols = list(parts[specs[0]][0].columns)
    prm = combine_summaries([client_summary(parts[sp][0], cols, []) for sp in specs])
    Z = {sp: apply_transform(parts[sp][0], prm) for sp in specs}
    Zte = {sp: apply_transform(parts[sp][2], prm) for sp in specs}
    rng = np.random.default_rng(SEED)
    model = DeepELM_AE(hidden=HIDDEN, C=C, seed=SEED)
    model.Ws, model.bs, prev = [], [], Z[specs[0]].shape[1]
    live = list(specs)
    for li, h in enumerate(HIDDEN, 1):
        if li == drop_layer and drop_site:
            live.remove(drop_site)
        lim = np.sqrt(6.0 / (prev + h))
        W, b = rng.uniform(-lim, lim, (prev, h)), rng.uniform(-lim, lim, h)
        Hs = {sp: _relu(Z[sp] @ W + b) for sp in live}
        A = sum(Hs[sp].T @ Hs[sp] for sp in live)
        B = sum(Hs[sp].T @ Z[sp] for sp in live)
        v = np.linalg.solve(A + np.eye(h) / C, B)
        model.Ws.append(v.T)
        model.bs.append(np.zeros(h))
        Z = {sp: _relu(Z[sp] @ v.T) for sp in live}
        prev = h
    h = HIDDEN[-1]
    A = sum(Z[sp].T @ Z[sp] for sp in live)
    B = sum(Z[sp].T @ model._targets(parts[sp][1]) for sp in live)
    model.beta = np.linalg.solve(A + np.eye(h) / C, B)
    acc = {sp: float((model.predict(Zte[sp]) == parts[sp][3]).mean() * 100) for sp in live}
    return model.beta, acc


def main(repeats=5):
    raw, summ = [], []
    for prof in PROFILES:
        for scen, drop in (("4 sites", None),
                           ("VA drops in layer 2", ("site:VA Long Beach", "layer2"))):
            reps = repeats if drop is None else 3
            for r in range(reps):
                out, st = run_once(prof, drop)
                for rd in out["rounds"]:
                    raw.append({"profile": prof[0], "scenario": scen, "repeat": r,
                                "round": rd["round"], "seconds": round(rd["seconds"], 4),
                                "bytes_up": rd["bytes_up"], "senders": rd["senders"],
                                "restarts": rd["restarts"],
                                "train_s": round(out["train_s"], 4),
                                "wifi_up_bytes": st["up_bytes"],
                                "wifi_down_bytes": st["down_bytes"]})
                print(prof[0], scen, r, f"{out['train_s']:.3f}s",
                      {k: v[0] for k, v in out["evals"].items()}, flush=True)
                if r == 0:
                    beta0 = out["beta"] if drop is None else None
                summ.append({"profile": prof[0], "scenario": scen, "repeat": r,
                             "train_s": out["train_s"],
                             "wifi_mb": (st["up_bytes"] + st["down_bytes"]) / 1e6,
                             "evals": out["evals"], "beta": out["beta"]})
    with open("results/e23_two_laptop_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]))
        w.writeheader()
        w.writerows(raw)
    ref = _simulator_beta()
    drop_ref, drop_acc = _plain_reference("site:VA Long Beach", 2)
    print("plain reference after drop:", drop_acc)
    rows = []
    for prof in PROFILES:
        for scen in ("4 sites", "VA drops in layer 2"):
            ss = [s for s in summ if s["profile"] == prof[0] and s["scenario"] == scen]
            ts = np.array([s["train_s"] for s in ss])
            r_ = ref if scen == "4 sites" else drop_ref
            diff = max(float(np.abs(s["beta"] - r_).max()) for s in ss)
            ev = ss[0]["evals"]
            rows.append({"profile": prof[0], "scenario": scen, "runs": len(ss),
                         "train_s_median": round(float(np.median(ts)), 3),
                         "train_s_min": round(float(ts.min()), 3),
                         "train_s_max": round(float(ts.max()), 3),
                         "wifi_MB_per_run": round(float(np.mean([s["wifi_mb"] for s in ss])), 3),
                         "max_beta_diff_vs_reference": diff,
                         **{f"acc_{k.split(':')[1]}": round(v[0], 2) for k, v in ev.items()}})
    with open("results/e23_two_laptop.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r},
                                                key=lambda k: list(rows[0]).index(k)
                                                if k in rows[0] else 99))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
