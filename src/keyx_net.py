"""E24b: the full networked protocol (src/net.py) with each key-agreement scheme.

Four heart-disease hospitals, two of them behind the emulated phone-hotspot link of
E23. Checks that the trained model is identical whatever the scheme (the masks
cancel exactly in every case) and measures what the key setup costs.

    python -m src.keyx_net   -> results/e24_keyx_net.csv, e24_keyx_net_raw.csv
"""
import csv
import statistics as stt

import numpy as np

from .keyx import SCHEMES, SECURITY_BITS
from .linkemu import PROFILES, _simulator_beta, run_once


def main(repeats=5):
    ref = _simulator_beta()
    raw = []
    for prof in (PROFILES[0], PROFILES[2]):
        for s in SCHEMES:
            for r in range(repeats):
                out, st = run_once(prof, None, s)
                kt = out["kx_times"]
                raw.append({"profile": prof[0], "scheme": s, "repeat": r,
                            "kx_hospital_ms": 1000 * max(v["keygen_s"] + v["agree_s"] for v in kt.values()),
                            "kx_wall_ms": 1000 * out["kx_relay_s"],
                            "train_s": out["train_s"],
                            "max_beta_diff": float(np.abs(out["beta"] - ref).max()),
                            **{"acc_" + k.split(":")[1]: v[0] for k, v in out["evals"].items()}})
                print(raw[-1], flush=True)
    with open("results/e24_keyx_net_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    rows = []
    for prof in (PROFILES[0], PROFILES[2]):
        for s in SCHEMES:
            rr = [x for x in raw if x["profile"] == prof[0] and x["scheme"] == s]
            rows.append({"profile": prof[0], "scheme": s, "runs": len(rr),
                         "security_bits": SECURITY_BITS[s],
                         "kx_hospital_ms": round(stt.median(x["kx_hospital_ms"] for x in rr), 2),
                         "kx_wall_ms": round(stt.median(x["kx_wall_ms"] for x in rr), 2),
                         "train_s": round(stt.median(x["train_s"] for x in rr), 3),
                         "max_beta_diff": max(x["max_beta_diff"] for x in rr),
                         "acc_identical": len({tuple(sorted((k, v) for k, v in x.items() if k.startswith("acc_"))) for x in rr}) == 1})
    with open("results/e24_keyx_net.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
