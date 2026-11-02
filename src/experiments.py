"""Runs every experiment and writes results/*.csv.

Entry point: python -m src.experiments --all

Nothing in the deck or the findings document is typed by hand; every number
traces back to a CSV produced here.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

from .data import (load_ckd, preprocess, preprocess_federated, client_summary,
                   combine_summaries, apply_transform, partition_iid,
                   partition_dirichlet, load_heart, HEART_SITES, HEART_ONEHOT)
from .rtsdelm import DELM, DeepELM_AE, OSELM, make_variant_b, HIDDEN
from .metrics import all_metrics
from .fl import (federated_elm, federated_elm_exact,
                 federated_deep_elm_exact, local_stats)
from .crypto import secure_aggregate_masked, paillier_aggregate
from .attacks import (membership_inference_auc, attack_advantage, gaussian_mechanism,
                      invert_upload, match_records)

warnings.filterwarnings("ignore")
RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)
SEEDS = range(10)

# The paper's own reported figures, carried alongside ours for comparison.
PAPER = {"train_acc": 98.21, "test_acc": 95.83, "miss": 4.17, "precision": 96.81}

# Table 5 of the paper, reproduced verbatim as literature context.
TABLE5 = [
    ("Amirgaliyev et al. [43]", 94.62, 91.50),
    ("Hosseinzadeh et al. [44]", 97.00, 93.10),
    ("Senan et al. [45]", 98.00, 94.00),
    ("Abbas et al. [39]", 96.30, 93.00),
    ("Rehman et al. [15]", 97.00, 95.31),
    ("Ghazal et al. [40]", 87.70, 85.00),
    ("Proposed FFL (paper's claim)", 98.21, 96.81),
]

MODELS = {
    "A1 Random stack 128/64/32 (literal reading)": lambda s: DELM(hidden=HIDDEN, seed=s),
    "A2 ELM-AE Deep ELM 128/64/32 (canonical)": lambda s: DeepELM_AE(hidden=HIDDEN, seed=s),
    "A3 Single-layer ELM (1024)": lambda s: DELM(hidden=(1024,), seed=s),
    "B MLP Adam lr.001 b32 100ep (hyperparam reading)": lambda s: make_variant_b(seed=s),
}


def get_split(seed=42):
    X, y = load_ckd()
    a, b, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    Xtr, Xte, cols = preprocess(a, b)
    return Xtr, Xte, ytr.to_numpy(), yte.to_numpy(), cols


def save(df, name):
    p = RESULTS / (name + ".csv")
    df.to_csv(p, index=False)
    print("  -> results/" + name + ".csv  (" + str(len(df)) + " rows)")
    return df


def e2_e3_variants():
    """Both readings of the paper's method, 10 seeds each."""
    print("E2/E3  RTS-DELM variants")
    Xtr, Xte, ytr, yte, _ = get_split()
    rows = []
    for name, make in MODELS.items():
        for s in SEEDS:
            t0 = time.perf_counter()
            m = make(s).fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            tr = all_metrics(ytr, m.predict(Xtr))
            te = all_metrics(yte, m.predict(Xte))
            row = {"model": name, "seed": s, "fit_seconds": fit_s,
                   "train_acc": tr["accuracy"]}
            for k, v in te.items():
                row["test_" + k] = v
            rows.append(row)
    df = pd.DataFrame(rows)
    summ = (df.groupby("model")
              .agg(train_acc=("train_acc", "mean"),
                   test_acc=("test_accuracy", "mean"),
                   test_acc_std=("test_accuracy", "std"),
                   precision=("test_precision", "mean"),
                   sensitivity=("test_sensitivity", "mean"),
                   specificity=("test_specificity", "mean"),
                   f1=("test_f1", "mean"),
                   fit_seconds=("fit_seconds", "mean"))
              .reset_index())
    for k, v in PAPER.items():
        summ["paper_" + k] = v
    save(df, "e2_variants_raw")
    return save(summ, "e2_variants_summary")


def e4_federated():
    """Client-count scaling plus confusion matrices in the paper's own layout."""
    print("E4  federated training")
    Xtr, Xte, ytr, yte, _ = get_split()
    rows = []
    for n_clients in (1, 2, 3, 5, 10, 20):
        parts = partition_iid(len(ytr), n_clients, seed=0)
        m, nb = federated_elm_exact(parts, Xtr, ytr, seed=42)
        tr = all_metrics(ytr, m.predict(Xtr))
        te = all_metrics(yte, m.predict(Xte))
        md, nbd = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
        ted = all_metrics(yte, md.predict(Xte))
        _, hist, nb_avg = federated_elm(parts, Xtr, ytr, rounds=20,
                                        Xte=Xte, yte=yte, seed=42)
        rows.append({"n_clients": n_clients,
                     "exact_train_acc": tr["accuracy"],
                     "exact_test_acc": te["accuracy"],
                     "exact_bytes": nb,
                     "deep_exact_test_acc": ted["accuracy"],
                     "deep_exact_bytes": nbd,
                     "fedavg_test_acc": hist[-1]["test_acc"],
                     "fedavg_bytes_20r": nb_avg,
                     "tn": te["tn"], "fp": te["fp"],
                     "fn": te["fn"], "tp": te["tp"]})
    save(pd.DataFrame(rows), "e4_federated_scaling")

    parts = partition_iid(len(ytr), 5, seed=0)
    builders = [
        ("A2 ELM-AE Deep ELM", lambda: DeepELM_AE(seed=42).fit(Xtr, ytr)),
        ("B MLP Adam", lambda: make_variant_b(42).fit(Xtr, ytr)),
        ("Exact federated ELM (5 nodes)",
         lambda: federated_elm_exact(parts, Xtr, ytr, seed=42)[0]),
        ("Exact federated Deep ELM-AE (5 nodes)",
         lambda: federated_deep_elm_exact(parts, Xtr, ytr, seed=42)[0]),
    ]
    conf = []
    for label, make in builders:
        m = make()
        for stage, Xs, ys in [("Training (70%, N=280)", Xtr, ytr),
                              ("Validation (30%, N=120)", Xte, yte)]:
            r = all_metrics(ys, m.predict(Xs))
            conf.append({"model": label, "stage": stage, "N": r["n"],
                         "actual_neg_pred_neg": r["tn"],
                         "actual_neg_pred_pos": r["fp"],
                         "actual_pos_pred_neg": r["fn"],
                         "actual_pos_pred_pos": r["tp"],
                         "accuracy": r["accuracy"], "miss_rate": r["miss_rate"],
                         "precision": r["precision"],
                         "sensitivity": r["sensitivity"],
                         "specificity": r["specificity"], "f1": r["f1"]})
    return save(pd.DataFrame(conf), "e4_confusion_tables")


def e5_baselines():
    """Our measurements set against the literature numbers in the paper's Table 5."""
    print("E5  baselines vs Table 5")
    Xtr, Xte, ytr, yte, _ = get_split()
    parts = partition_iid(len(ytr), 5, seed=0)
    rows = []
    for n, a, p in TABLE5:
        rows.append({"method": n, "accuracy": a, "precision": p,
                     "source": "paper Table 5 (reported)"})

    for name, make in MODELS.items():
        res = [all_metrics(yte, make(s).fit(Xtr, ytr).predict(Xte)) for s in SEEDS]
        rows.append({"method": "Ours: " + name,
                     "accuracy": float(np.mean([r["accuracy"] for r in res])),
                     "precision": float(np.mean([r["precision"] for r in res])),
                     "source": "this work (mean of 10 seeds)"})

    for label, mu in [("Ours: FedAvg (naive weight averaging)", 0.0),
                      ("Ours: FedProx (mu=0.01)", 0.01)]:
        m, _, _ = federated_elm(parts, Xtr, ytr, rounds=20, mu=mu,
                                Xte=Xte, yte=yte, seed=42)
        r = all_metrics(yte, m.predict(Xte))
        rows.append({"method": label, "accuracy": r["accuracy"],
                     "precision": r["precision"], "source": "this work"})

    m, _ = federated_elm_exact(parts, Xtr, ytr, seed=42)
    r = all_metrics(yte, m.predict(Xte))
    rows.append({"method": "Ours: Exact federated ELM (5 nodes, 1 round)",
                 "accuracy": r["accuracy"], "precision": r["precision"],
                 "source": "this work"})

    m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
    r = all_metrics(yte, m.predict(Xte))
    rows.append({"method": "Ours: Exact federated Deep ELM-AE (5 nodes, 4 rounds)",
                 "accuracy": r["accuracy"], "precision": r["precision"],
                 "source": "this work"})
    return save(pd.DataFrame(rows), "e5_baseline_comparison")


def e6_cross_validation():
    """Is 98.21% a real effect or one lucky split? 10 seeds x stratified 5-fold."""
    print("E6  repeated stratified cross-validation")
    X, y = load_ckd()
    rows = []
    for name, make in MODELS.items():
        for s in SEEDS:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            for fold, (tr_i, te_i) in enumerate(skf.split(X, y)):
                Xa, Xb, _ = preprocess(X.iloc[tr_i], X.iloc[te_i])
                ya = y.iloc[tr_i].to_numpy()
                yb = y.iloc[te_i].to_numpy()
                r = all_metrics(yb, make(s).fit(Xa, ya).predict(Xb))
                rows.append({"model": name, "seed": s, "fold": fold,
                             "accuracy": r["accuracy"], "precision": r["precision"],
                             "sensitivity": r["sensitivity"], "f1": r["f1"]})
    df = pd.DataFrame(rows)
    summ = df.groupby("model")["accuracy"].agg(
        ["mean", "std", "min", "max", "count"]).reset_index()
    summ["ci95_lo"] = summ["mean"] - 1.96 * summ["std"] / np.sqrt(summ["count"])
    summ["ci95_hi"] = summ["mean"] + 1.96 * summ["std"] / np.sqrt(summ["count"])
    summ["paper_claim"] = PAPER["test_acc"]
    summ["paper_within_ci"] = ((summ["ci95_lo"] <= PAPER["test_acc"]) &
                               (PAPER["test_acc"] <= summ["ci95_hi"]))
    save(df, "e6_cv_raw")
    return save(summ, "e6_cv_summary")


def e7_crypto():
    """What secure aggregation actually costs, against the paper's '+15%'."""
    print("E7  secure aggregation overhead")
    Xtr, Xte, ytr, yte, _ = get_split()
    parts = partition_iid(len(ytr), 5, seed=0)
    model = DELM(seed=42)
    model._init_hidden(Xtr.shape[1])
    stats = [local_stats(model, Xtr[p], ytr[p]) for p in parts]

    payloads = {
        "beta only (32x2)": [s[1] for s in stats],
        "sufficient stats A,B (32x34)":
            [np.concatenate([s[0], s[1]], axis=1) for s in stats],
    }
    rows = []
    for pname, vecs in payloads.items():
        n_vals = int(np.prod(np.shape(vecs[0]))) * len(vecs)

        t0 = time.perf_counter()
        for _ in range(100):
            sum(vecs)
        t_plain = (time.perf_counter() - t0) / 100

        _, t_mask = secure_aggregate_masked(vecs)

        for key_size in (1024, 2048):
            # A full 2048-bit pass over the large payload costs minutes.
            # Encryption is per-value, so measure a 64-value subset and scale
            # linearly, flagging the row as extrapolated.
            big = n_vals > 1000
            if key_size == 2048 and big:
                sub = [v.ravel()[:64] for v in vecs]
            else:
                sub = vecs
            n_sub = int(np.prod(np.shape(sub[0]))) * len(sub)
            _, timings, sizes = paillier_aggregate(sub, key_size=key_size)
            scale = n_vals / n_sub
            t_he = (timings["encrypt"] + timings["aggregate"] + timings["decrypt"]) * scale
            rows.append({
                "payload": pname, "n_values_total": n_vals, "key_bits": key_size,
                "extrapolated": scale > 1.0, "scale_factor": scale,
                "plaintext_seconds": t_plain,
                "masked_seconds": t_mask,
                "paillier_seconds": t_he,
                "paillier_keygen_seconds": timings["keygen"],
                "masking_overhead_pct": 100 * (t_mask - t_plain) / t_plain,
                # The paper's +15% is a time overhead, so compare time to time.
                "time_ratio": t_he / t_plain,
                "paillier_overhead_pct": 100 * (t_he - t_plain) / t_plain,
                "plaintext_bytes": n_vals * 8,
                "ciphertext_bytes": int(n_vals * 2 * key_size / 8),
                "bandwidth_inflation_x": (2 * key_size / 8) / 8.0,
                "paper_claimed_overhead_pct": 15.0})
    return save(pd.DataFrame(rows), "e7_crypto_overhead")


def e8_privacy():
    """Membership-inference AUC, the measurement the paper's claim lacks."""
    print("E8  membership inference")
    Xtr, Xte, ytr, yte, _ = get_split()
    parts = partition_iid(len(ytr), 5, seed=0)
    rows = []

    for name, make in MODELS.items():
        for s in list(SEEDS)[:5]:
            m = make(s).fit(Xtr, ytr)
            auc = membership_inference_auc(m, Xtr, ytr, Xte, yte)
            rows.append({"setting": name, "seed": s, "mia_auc": auc,
                         "attack_advantage": attack_advantage(auc),
                         "test_acc": all_metrics(yte, m.predict(Xte))["accuracy"],
                         "note": "centralised"})

    m, _ = federated_elm_exact(parts, Xtr, ytr, seed=42)
    auc = membership_inference_auc(m, Xtr, ytr, Xte, yte)
    rows.append({"setting": "Exact federated ELM (plaintext)", "seed": 42,
                 "mia_auc": auc, "attack_advantage": attack_advantage(auc),
                 "test_acc": all_metrics(yte, m.predict(Xte))["accuracy"],
                 "note": "federated, no encryption"})

    # Secure aggregation hides individual updates but cannot change the model
    # that is published, so a model-level attack is unaffected. Negative result,
    # and an important one: encryption protects transport, not the model.
    rows.append({"setting": "+ secure aggregation (masking / Paillier)", "seed": 42,
                 "mia_auc": auc, "attack_advantage": attack_advantage(auc),
                 "test_acc": all_metrics(yte, m.predict(Xte))["accuracy"],
                 "note": "bit-identical model to the row above"})

    # Differential privacy does perturb the model, so it does move the AUC.
    base, _ = federated_elm_exact(parts, Xtr, ytr, seed=42)
    for sigma in (0.0, 0.01, 0.1, 0.5, 1.0, 2.0):
        m_dp = DELM(seed=42)
        m_dp._init_hidden(Xtr.shape[1])
        m_dp.beta = gaussian_mechanism(base.beta, sigma, seed=1)
        auc = membership_inference_auc(m_dp, Xtr, ytr, Xte, yte)
        rows.append({"setting": "+ DP output perturbation (sigma=" + str(sigma) + ")",
                     "seed": 42, "mia_auc": auc,
                     "attack_advantage": attack_advantage(auc),
                     "test_acc": all_metrics(yte, m_dp.predict(Xte))["accuracy"],
                     "note": "Gaussian noise added to aggregated beta"})
    return save(pd.DataFrame(rows), "e8_privacy_mia")


def e9_heterogeneity():
    """Non-IID degradation and poisoning robustness: both claimed, neither shown."""
    print("E9  heterogeneity and poisoning")
    Xtr, Xte, ytr, yte, _ = get_split()
    rows = []
    for alpha in (0.1, 0.3, 0.5, 1.0, 5.0, 10.0):
        for s in list(SEEDS)[:5]:
            parts = partition_dirichlet(ytr, 5, alpha=alpha, seed=s)
            ex, _ = federated_elm_exact(parts, Xtr, ytr, seed=42)
            _, hist, _ = federated_elm(parts, Xtr, ytr, rounds=20,
                                       Xte=Xte, yte=yte, seed=42)
            rows.append({"alpha": alpha, "seed": s,
                         "exact_test_acc": all_metrics(yte, ex.predict(Xte))["accuracy"],
                         "fedavg_test_acc": hist[-1]["test_acc"],
                         "client_sizes": "|".join(str(len(p)) for p in parts)})
    raw = pd.DataFrame(rows)
    save(raw, "e9_noniid_raw")
    summ = (raw.groupby("alpha")[["exact_test_acc", "fedavg_test_acc"]]
               .agg(["mean", "std"]).round(2))
    summ.columns = ["_".join(c) for c in summ.columns]
    save(summ.reset_index(), "e9_noniid_summary")

    prows = []
    parts = partition_iid(len(ytr), 5, seed=0)
    for n_bad in (0, 1, 2):
        for method in ("fedavg", "median", "trimmed_mean", "krum"):
            m, _, _ = federated_elm(parts, Xtr, ytr, rounds=20, method=method,
                                    n_byzantine=max(n_bad, 1),
                                    poison=tuple(range(n_bad)),
                                    Xte=Xte, yte=yte, seed=42)
            r = all_metrics(yte, m.predict(Xte))
            prows.append({"n_malicious": n_bad, "aggregation": method,
                          "test_acc": r["accuracy"],
                          "sensitivity": r["sensitivity"],
                          "specificity": r["specificity"]})
    return save(pd.DataFrame(prows), "e9_poisoning")


def e10_sequential():
    """OS-ELM latency: the 'real-time sequential' claim made literal."""
    print("E10  sequential / real-time updates")
    Xtr, Xte, ytr, yte, _ = get_split()
    t0 = time.perf_counter()
    DELM(seed=42).fit(Xtr, ytr)
    full_ms = (time.perf_counter() - t0) * 1000

    rows = []
    for chunk in (1, 5, 10, 25):
        m = OSELM(seed=42).fit(Xtr[:60], ytr[:60])
        lat = []
        for s in range(60, len(ytr) - chunk, chunk):
            t0 = time.perf_counter()
            m.partial_fit(Xtr[s:s + chunk], ytr[s:s + chunk])
            lat.append((time.perf_counter() - t0) * 1000)
        rows.append({"chunk_size": chunk, "n_updates": len(lat),
                     "mean_latency_ms": float(np.mean(lat)),
                     "p95_latency_ms": float(np.percentile(lat, 95)),
                     "final_test_acc": all_metrics(yte, m.predict(Xte))["accuracy"],
                     "batch_retrain_ms": full_ms,
                     "speedup_vs_retrain": full_ms / float(np.mean(lat))})
    return save(pd.DataFrame(rows), "e10_sequential_latency")


SPLITS = {"IID": None, "Dirichlet 0.5": 0.5, "Dirichlet 0.1": 0.1}


def _parts(ytr, alpha, seed, n=5):
    return (partition_iid(len(ytr), n, seed=seed) if alpha is None
            else partition_dirichlet(ytr, n, alpha, seed=seed))


def e11_preprocessing():
    """Where do the scaling statistics come from? Every other experiment uses a
    pooled fit, which a real federation does not have."""
    print("E11  federated preprocessing")
    X, y = load_ckd()
    a, b, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    ytr, yte = ytr.to_numpy(), yte.to_numpy()
    rows = []
    for split, alpha in SPLITS.items():
        for s in list(SEEDS)[:5]:
            parts = _parts(ytr, alpha, s)
            Xa, Xb, _ = preprocess(a, b)
            m, _ = federated_deep_elm_exact(parts, Xa, ytr)
            pooled = (m.predict(Xb) == yte).mean() * 100

            Xa, Xb, _ = preprocess_federated(a, b, parts)
            m, _ = federated_deep_elm_exact(parts, Xa, ytr)
            fed = (m.predict(Xb) == yte).mean() * 100

            # The paper read literally: each hospital scales with its own
            # statistics. A new patient is scaled by whichever hospital sees
            # them, so average over hospitals.
            local = [combine_summaries([client_summary(a.iloc[p])]) for p in parts]
            Xl = np.zeros_like(Xa)
            for p, prm in zip(parts, local):
                Xl[p] = apply_transform(a.iloc[p], prm)
            m, _ = federated_deep_elm_exact(parts, Xl, ytr)
            loc = np.mean([(m.predict(apply_transform(b, prm)) == yte).mean() * 100
                           for prm in local])
            rows.append({"split": split, "seed": s,
                         "pooled_median_acc": pooled,
                         "federated_exact_acc": fed,
                         "local_only_acc": loc})
    raw = pd.DataFrame(rows)
    save(raw, "e11_preprocessing_raw")
    summ = raw.groupby("split", sort=False).agg(["mean", "std"]).drop(columns="seed")
    summ.columns = ["_".join(c) for c in summ.columns]
    return save(summ.round(2).reset_index(), "e11_preprocessing")


def e12_screening():
    """Robust AND exact: leave-one-out screening of sufficient statistics."""
    print("E12  screened exact aggregation under label-flip poisoning")
    Xtr, Xte, ytr, yte, _ = get_split()
    rows = []
    for split, alpha in SPLITS.items():
        for n_bad in (0, 1, 2):
            bad = set(range(n_bad))
            for s in list(SEEDS)[:5]:
                parts = _parts(ytr, alpha, s)
                plain, _ = federated_deep_elm_exact(parts, Xtr, ytr, poison=bad)
                scr, _ = federated_deep_elm_exact(parts, Xtr, ytr, poison=bad,
                                                  screen=True)
                rows.append({"split": split, "n_malicious": n_bad, "seed": s,
                             "exact_acc": (plain.predict(Xte) == yte).mean() * 100,
                             "screened_acc": (scr.predict(Xte) == yte).mean() * 100,
                             "honest_excluded": len(set(range(5)) - bad - set(scr.kept)),
                             "malicious_kept": len(bad & set(scr.kept)),
                             "malicious_share_of_data":
                                 sum(len(parts[i]) for i in bad) / len(ytr)})
    raw = pd.DataFrame(rows)
    save(raw, "e12_screening_raw")
    summ = (raw.groupby(["split", "n_malicious"], sort=False)
               .agg(exact_acc=("exact_acc", "mean"),
                    screened_acc=("screened_acc", "mean"),
                    screened_std=("screened_acc", "std"),
                    honest_excluded=("honest_excluded", "sum"),
                    malicious_kept=("malicious_kept", "sum"),
                    runs=("seed", "count"))
               .round(2).reset_index())
    return save(summ, "e12_screening")


def _invert(job):
    split, case, hospital, X, A, B, W, b, restart = job
    t0 = time.perf_counter()
    X_hat, res = invert_upload(A, B, W, b, len(X), seed=restart)
    pct, med = match_records(X_hat, X)
    return {"split": split, "case": case, "hospital": hospital, "n_records": len(X),
            "restart": restart, "pct_recovered": pct, "median_abs_err": med,
            "residual": res, "seconds": time.perf_counter() - t0}


def e13_reconstruction():
    """Can a curious server rebuild patient records from what a hospital uploads?

    Attacks the real first-layer upload (A_k = H'H, B_k = H'X) with the public
    W, b. The sum over all hospitals is what secure aggregation reveals; it is
    the same matrix under any partition, so it is attacked once.
    """
    print("E13  record reconstruction from uploads")
    Xtr, Xte, ytr, yte, _ = get_split()
    jobs = []
    for split, alpha in (("IID", None), ("Dirichlet 0.1", 0.1)):
        parts = _parts(ytr, alpha, 0)
        m, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
        W, b = m.projections[0]
        for k, (p, (A, B)) in enumerate(zip(parts, m.uploads[0])):
            for r in range(3):
                jobs.append((split, "one hospital, A_k and B_k", k, Xtr[p], A, B, W, b, r))
                jobs.append((split, "one hospital, A_k only", k, Xtr[p], A, None, W, b, r))
    A = sum(u[0] for u in m.uploads[0])
    B = sum(u[1] for u in m.uploads[0])
    sums = [("any (sum is partition-free)", "sum over all hospitals", -1, Xtr, A, B, W, b, r)
            for r in range(3)]
    # One process per core; stop each one's BLAS from claiming every core too.
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with ProcessPoolExecutor() as ex:
        raw = pd.DataFrame(list(ex.map(_invert, sums + jobs)))
    save(raw, "e13_reconstruction_raw")
    # The attacker cannot see the true records, so per upload it keeps the
    # restart that fits the upload best.
    best = raw.loc[raw.groupby(["split", "case", "hospital"]).residual.idxmin()]
    return save(best.drop(columns="restart").reset_index(drop=True), "e13_reconstruction")


def e14_fedprox():
    """FedProx, the paper's other named baseline, in naive averaging's 20-round loop.

    For an ELM it is closed form: each hospital solves a ridge problem pulled
    toward the global beta (fl._local_solve with mu > 0). mu = 0 is naive
    averaging; exact aggregation on the same random-stack model is the
    reference both are trying to reach.
    """
    print("E14  FedProx vs naive averaging vs exact")
    Xtr, Xte, ytr, yte, _ = get_split()
    rows = []
    for split, alpha in (("IID", None), ("Dirichlet 0.1", 0.1)):
        for s in SEEDS:
            parts = _parts(ytr, alpha, s)
            for mu in (0.0, 0.1, 1.0, 10.0):
                m, _, _ = federated_elm(parts, Xtr, ytr, rounds=20, mu=mu, seed=s)
                rows.append({"split": split, "seed": s,
                             "method": "naive averaging" if mu == 0 else "FedProx",
                             "mu": mu, "test_acc": (m.predict(Xte) == yte).mean() * 100})
            m, _ = federated_elm_exact(parts, Xtr, ytr, seed=s)
            rows.append({"split": split, "seed": s, "method": "exact aggregation",
                         "mu": float("nan"),
                         "test_acc": (m.predict(Xte) == yte).mean() * 100})
    raw = pd.DataFrame(rows)
    save(raw, "e14_fedprox_raw")
    summ = (raw.groupby(["split", "method", "mu"], sort=False, dropna=False)
               .test_acc.agg(test_acc_mean="mean", test_acc_std="std", runs="count")
               .round(2).reset_index())
    return save(summ, "e14_fedprox")


def _best_ms(fn, repeats):
    """Median wall time of `repeats` calls, in ms (median resists OS jitter)."""
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return float(np.median(out))


def e15_hardware():
    """Wall-clock cost of every model on the test laptop, one process, one thread pool."""
    print("E15  hardware benchmark")
    import platform
    Xtr, Xte, ytr, yte, _ = get_split()
    parts = partition_iid(len(ytr), 5, seed=0)
    one = Xte[:1]
    models = {
        "A1 Random stack 128/64/32": lambda: DELM(seed=42),
        "A2 Deep ELM-AE 128/64/32": lambda: DeepELM_AE(seed=42),
        "A3 Single-layer ELM 1024": lambda: DELM(hidden=(1024,), seed=42),
        "B MLP Adam 100 epochs": lambda: make_variant_b(seed=42),
    }
    rows = []
    for name, make in models.items():
        m = make().fit(Xtr, ytr)
        n_par = (sum(c.size + i.size for c, i in zip(m.coefs_, m.intercepts_))
                 if hasattr(m, "coefs_") else
                 sum(W.size + np.count_nonzero(b) for W, b in zip(m.Ws, m.bs))
                 + m.beta.size)   # ELM-AE layers carry no bias
        rows.append({"what": name, "train_ms": _best_ms(lambda: make().fit(Xtr, ytr), 5),
                     "predict_1_patient_ms": _best_ms(lambda: m.predict(one), 200),
                     "predict_120_patients_ms": _best_ms(lambda: m.predict(Xte), 50),
                     "parameters": int(n_par),
                     "test_acc": (m.predict(Xte) == yte).mean() * 100})

    # Federated Deep ELM-AE, 5 hospitals, split into client and server work.
    fed_ms = _best_ms(lambda: federated_deep_elm_exact(parts, Xtr, ytr, seed=42), 5)
    m, nbytes = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
    H = [m.hidden_features(Xtr[p]) for p in parts]
    T = [m._targets(ytr[p]) for p in parts]
    client_ms = _best_ms(lambda: (H[0].T @ H[0], H[0].T @ T[0]), 200)
    A, B = sum(h.T @ h for h in H), sum(h.T @ t for h, t in zip(H, T))
    server_ms = _best_ms(lambda: np.linalg.solve(A + np.eye(32) / 1e4, B), 200)
    rows += [{"what": "Federated Deep ELM-AE, 5 hospitals, all 4 rounds",
              "train_ms": fed_ms, "parameters": m.beta.size + sum(W.size for W in m.Ws),
              "upload_bytes_total": nbytes,
              "test_acc": (m.predict(Xte) == yte).mean() * 100},
             {"what": "One hospital, final-round statistics (56 patients)",
              "train_ms": client_ms},
             {"what": "Server, sum + 32x32 solve", "train_ms": server_ms}]
    df = pd.DataFrame(rows)
    df["machine"] = platform.processor()
    df["python"] = platform.python_version()
    df["numpy"] = np.__version__
    return save(df, "e15_hardware")


SCREENS = {"E12 leave-one-out (server sees uploads)": dict(screen=True),
           "Self-scored leave-one-out (masked)": dict(screen="self"),
           "Cross-checked groups, no withholding (masked)": dict(screen="secure-unprotected"),
           "Cross-checked groups (masked)": dict(screen="secure")}


def _screen_run(job):
    n_hosp, split, alpha, n_bad, s, name, lie = job
    Xtr, Xte, ytr, yte, _ = get_split()
    parts, bad = _parts(ytr, alpha, s, n_hosp), set(range(n_bad))
    m, _ = federated_deep_elm_exact(parts, Xtr, ytr, poison=bad, mask_seed=s,
                                    liars=bad if lie else (), **SCREENS[name])
    info = getattr(m, "screen_info", {})
    aborted = m.beta is None
    return {"hospitals": n_hosp, "split": split, "n_malicious": n_bad, "seed": s, "screen": name,
            "attacker_lies": lie,
            "acc": np.nan if aborted else (m.predict(Xte) == yte).mean() * 100,
            "cheat_detected": info.get("cheat_detected", False),
            "honest_excluded": 0 if aborted else len(set(range(n_hosp)) - bad - set(m.kept)),
            "malicious_kept": 0 if aborted else len(bad & set(m.kept)),
            "honest_withheld": len(set(info.get("withheld", [])) - bad),
            "honest_exposed": len(set(info.get("exposed", [])) - bad),
            "sums_revealed": info.get("revealed", np.nan)}


def e16_secure_screening():
    """E12 screening without the server seeing a single upload (decision.md wk 1-2).

    Same splits, attackers and seeds as E12. Each attacker either reports its
    score honestly or lies (reports a positive score). E12 reads the uploads, so
    lying does not apply to it. Run at 5 hospitals (as E12), and at 6 and 10:
    groups of 3+ mean one drop can no longer isolate a partner. Dirichlet 0.1
    over 10 hospitals is skipped: 2 classes at alpha 0.1 leave most hospitals
    with under 4 patients, and partition_dirichlet finds no valid split.
    """
    print("E16  screening under secure aggregation")
    jobs = [(n_hosp, split, alpha, n_bad, s, name, lie) for n_hosp in (5, 6, 10)
            for split, alpha in SPLITS.items() for n_bad in (0, 1, 2)
            for s in list(SEEDS)[:5] for name in SCREENS
            for lie in ((False, True) if n_bad and "masked" in name else (False,))
            if not (n_hosp == 10 and alpha == 0.1)]
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with ProcessPoolExecutor() as ex:
        raw = pd.DataFrame(list(ex.map(_screen_run, jobs)))
    save(raw, "e16_secure_screening_raw")
    summ = (raw.groupby(["hospitals", "split", "n_malicious", "screen", "attacker_lies"],
                        sort=False)
               .agg(acc=("acc", "mean"), acc_std=("acc", "std"),
                    cheat_detected=("cheat_detected", "sum"),
                    honest_excluded=("honest_excluded", "sum"),
                    malicious_kept=("malicious_kept", "sum"),
                    honest_withheld=("honest_withheld", "sum"),
                    honest_exposed=("honest_exposed", "sum"),
                    runs=("seed", "count"))
               .round(2).reset_index())
    return save(summ, "e16_secure_screening")


HEART_FEATURES = {
    "all 22 (impute ca, thal)": [],
    "drop ca, thal": ["ca", "thal_"],
    "drop ca, thal, slope, chol": ["ca", "thal_", "slope_", "chol"],
}


HEART_KEEP = "drop ca, thal, slope, chol"      # chosen by E17, decision.md 22 Oct


def _heart_cols(X, drop):
    """X without the dropped columns; a name ending in '_' drops a one-hot group."""
    return X[[c for c in X.columns if not any(
        c == d or (d.endswith("_") and c.startswith(d)) for d in drop)]]


def _rates(y, pred):
    r = all_metrics(y, pred)
    return {"acc": r["accuracy"], "sensitivity": r["sensitivity"],
            "specificity": r["specificity"],
            "balanced_acc": (r["sensitivity"] + r["specificity"]) / 2}


def _heart_eval(X, y, site, train_sites, test_mask, model_seed):
    """Exact federation over the training sites, preprocessing from site sums."""
    tr = np.flatnonzero(~test_mask)
    parts = [np.flatnonzero(site.to_numpy()[tr] == s) for s in train_sites]
    parts = [p for p in parts if len(p)]
    cols = list(X.columns)
    Xa, Xb, _ = preprocess_federated(X.iloc[tr], X[test_mask], parts, cols, [])
    m, _ = federated_deep_elm_exact(parts, Xa, y[tr], seed=model_seed)
    return _rates(y[test_mask], m.predict(Xb))


def e17_heart_sites():
    """UCI Heart Disease, 4 real hospitals: how different they are, and which
    features survive when 3 of 4 sites never record `ca` (decision.md wk 3).

    Two evaluations. A stratified 70/30 split of the pooled patients, trained as
    exact federation over the 4 sites (equal to pooling). And leave-one-site-out:
    train on 3 hospitals, test on the 4th -- the only view in which a feature that
    is imputed as a constant at some sites can betray "which hospital" instead of
    "which patient". Majority class of the training sites is the floor to beat.
    """
    print("E17  heart disease: sites and feature sets")
    X, y, site = load_heart()
    y = y.to_numpy()
    base = [c for c in X.columns if "_" not in c] + \
           [c + "_" + str(v[0]) for c, v in HEART_ONEHOT.items()]
    prof = pd.DataFrame({"patients": site.value_counts(sort=False),
                         "positive_pct": pd.Series(y).groupby(site.to_numpy()).mean() * 100})
    miss = X[base].isna().groupby(site.to_numpy()).mean() * 100
    miss.columns = ["missing_pct_" + c.split("_")[0] for c in base]
    save(prof.join(miss).round(1).reindex(list(HEART_SITES)).rename_axis("site")
         .reset_index(), "e17_heart_sites")

    rows = []
    for fname, drop in HEART_FEATURES.items():
        Xf = _heart_cols(X, drop)
        for s in list(SEEDS)[:5]:
            idx = np.arange(len(y))
            _, te = train_test_split(idx, test_size=0.30, random_state=s, stratify=y)
            mask = np.isin(idx, te)
            rows.append({"features": fname, "n_features": Xf.shape[1],
                         "evaluation": "pooled 70/30", "seed": s,
                         "majority_acc": (y[mask] == np.bincount(y[~mask]).argmax()).mean() * 100,
                         **_heart_eval(Xf, y, site, list(HEART_SITES), mask, s)})
        for held in HEART_SITES:
            mask = (site == held).to_numpy()
            train_sites = [x for x in HEART_SITES if x != held]
            for s in SEEDS:
                rows.append({"features": fname, "n_features": Xf.shape[1],
                             "evaluation": "test on " + held, "seed": s,
                             "majority_acc": (y[mask] == np.bincount(y[~mask]).argmax()).mean() * 100,
                             **_heart_eval(Xf, y, site, train_sites, mask, s)})
    raw = pd.DataFrame(rows)
    save(raw, "e17_heart_features_raw")
    summ = (raw.groupby(["evaluation", "features"], sort=False)
               .agg(n_features=("n_features", "first"),
                    acc=("acc", "mean"), acc_std=("acc", "std"),
                    balanced_acc=("balanced_acc", "mean"),
                    sensitivity=("sensitivity", "mean"),
                    specificity=("specificity", "mean"),
                    majority_acc=("majority_acc", "mean"))
               .round(2).reset_index())
    return save(summ, "e17_heart_features")


def _score(m, X):
    d = m.decision(X)
    return d[:, 1] - d[:, 0]


def e18_heart_federation():
    """Does a hospital gain from federating with the other three, on its OWN
    patients? Per site, 70/30 split of that site's patients, 5 seeds:

      * alone: the site trains on its own 70% (its own preprocessing too)
      * federated: exact federation over all four sites' 70%
      * federated + site threshold: same model, but each site moves the decision
        cut-off so the share it calls positive on its own training patients
        equals its own positive rate -- one number it knows locally, nothing
        shared. Aimed at the base-rate gap E17 found (VA specificity 35%).
    """
    print("E18  heart disease: alone vs federated, per site")
    X, y, site = load_heart()
    X, y, site = _heart_cols(X, HEART_FEATURES[HEART_KEEP]), y.to_numpy(), site.to_numpy()
    cols = list(X.columns)
    rows = []
    for s in list(SEEDS)[:5]:
        tr, te = {}, {}
        for k in HEART_SITES:
            idx = np.flatnonzero(site == k)
            tr[k], te[k] = train_test_split(idx, test_size=0.30, random_state=s,
                                            stratify=y[idx])
        all_tr = np.concatenate([tr[k] for k in HEART_SITES])
        prm = combine_summaries([client_summary(X.iloc[tr[k]], cols, [])
                                 for k in HEART_SITES])
        Xt = apply_transform(X, prm)
        parts = [np.flatnonzero(np.isin(all_tr, tr[k])) for k in HEART_SITES]
        fed, _ = federated_deep_elm_exact(parts, Xt[all_tr], y[all_tr], seed=s)
        for k in HEART_SITES:
            own = combine_summaries([client_summary(X.iloc[tr[k]], cols, [])])
            Xo = apply_transform(X, own)
            alone = DeepELM_AE(seed=s).fit(Xo[tr[k]], y[tr[k]])
            t = np.quantile(_score(fed, Xt[tr[k]]), 1 - y[tr[k]].mean())
            base = {"site": k, "seed": s, "train_patients": len(tr[k]),
                    "test_patients": len(te[k])}
            for name, pred in (("alone", alone.predict(Xo[te[k]])),
                               ("federated", fed.predict(Xt[te[k]])),
                               ("federated + site threshold",
                                (_score(fed, Xt[te[k]]) > t).astype(int))):
                rows.append({**base, "model": name, **_rates(y[te[k]], pred)})
    raw = pd.DataFrame(rows)
    save(raw, "e18_heart_federation_raw")
    summ = (raw.groupby(["site", "model"], sort=False)
               .agg(acc=("acc", "mean"), acc_std=("acc", "std"),
                    balanced_acc=("balanced_acc", "mean"),
                    sensitivity=("sensitivity", "mean"),
                    specificity=("specificity", "mean"),
                    test_patients=("test_patients", "first"))
               .round(2).reset_index())
    return save(summ, "e18_heart_federation")


SCREEN3 = ((False, "none"), (True, "E12 leave-one-out"),
           ("secure", "cross-checked, masked"))


def _heart_split(s):
    """Per-site 70/30 split (seed s), federated preprocessing from the training
    sites' sums. Returns (X_train, y_train, site parts, X_test, y_test)."""
    X, y, site = load_heart()
    X, y, site = _heart_cols(X, HEART_FEATURES[HEART_KEEP]), y.to_numpy(), site.to_numpy()
    cols = list(X.columns)
    tr, te = [], []
    for k in HEART_SITES:
        idx = np.flatnonzero(site == k)
        a, b = train_test_split(idx, test_size=0.30, random_state=s, stratify=y[idx])
        tr.append(a)
        te.append(b)
    all_tr, all_te = np.concatenate(tr), np.concatenate(te)
    Xt = apply_transform(X, combine_summaries([client_summary(X.iloc[t], cols, [])
                                               for t in tr]))
    parts = [np.flatnonzero(np.isin(all_tr, t)) for t in tr]
    return Xt[all_tr], y[all_tr], parts, Xt[all_te], y[all_te]


def e19_heart_screening():
    """Screening on 4 real hospitals. First nobody attacks: an honest but very
    different site (Switzerland, 93.5% positive) must not be dropped -- the real
    false-positive risk. Then each site in turn flips its labels. Plain
    leave-one-out (E12, server sees uploads) and cross-checked groups (E16,
    masked; 4 sites = two groups of two, so a drop always withholds the partner).
    Test set: every site's held-out 30%, pooled. 5 seeds.
    """
    print("E19  heart disease: screening on real sites")
    names = list(HEART_SITES)
    rows = []
    for s in list(SEEDS)[:5]:
        Xa, ya, parts, Xb, yb = _heart_split(s)
        for bad in [None] + list(range(4)):
            poison = () if bad is None else (bad,)
            for screen, label in SCREEN3:
                m, _ = federated_deep_elm_exact(parts, Xa, ya, seed=s, poison=poison,
                                                screen=screen, mask_seed=s)
                info = getattr(m, "screen_info", {})
                kept = set(m.kept)
                rows.append({"poisoned": "nobody" if bad is None else names[bad],
                             "screen": label, "seed": s,
                             **_rates(yb, m.predict(Xb)),
                             "attacker_dropped": bad is not None and bad not in kept,
                             "honest_dropped": ", ".join(
                                 names[i] for i in range(4)
                                 if i not in kept and i != bad
                                 and i not in info.get("withheld", [])),
                             "honest_withheld": ", ".join(
                                 names[i] for i in info.get("withheld", []))})
    raw = pd.DataFrame(rows)
    save(raw, "e19_heart_screening_raw")
    summ = (raw.groupby(["poisoned", "screen"], sort=False)
               .agg(acc=("acc", "mean"), balanced_acc=("balanced_acc", "mean"),
                    attacker_dropped=("attacker_dropped", "sum"),
                    honest_dropped=("honest_dropped",
                                    lambda v: "; ".join(x for x in v if x) or "-"),
                    honest_withheld=("honest_withheld",
                                     lambda v: "; ".join(x for x in v if x) or "-"),
                    runs=("seed", "count"))
               .round(2).reset_index())
    return save(summ, "e19_heart_screening")


def e20_network():
    """The federation over real TCP (src/net.py): one OS process per hospital on
    this machine, every upload masked with Diffie-Hellman-agreed pairwise masks.
    Wall time and bytes per round for 2-10 hospitals (heart patients split IID;
    4 = the real sites), and the cost of one hospital dropping out mid-round.
    3 repeats; the summary keeps the median time. Localhost, so this is protocol
    and masking cost, not Wi-Fi latency.
    """
    print("E20  federation over TCP, one process per hospital")
    from .net import run_local
    rows = []
    cases = [(n, "IID split", [f"iid:{i}/{n}" for i in range(n)], None) for n in (2, 6, 10)]
    sites = [f"site:{k}" for k in HEART_SITES]
    cases += [(4, "4 real sites", sites, None),
              (4, "4 real sites, VA drops in layer 2", sites, (3, "layer2"))]
    for n, scenario, specs, drop in cases:
        for rep in range(3):
            out = run_local(specs, drop=drop)
            for r in out["rounds"]:
                rows.append({"hospitals": n, "scenario": scenario, "rep": rep, **r,
                             "train_s": out["train_s"]})
    raw = pd.DataFrame(rows)
    save(raw, "e20_network_raw")
    summ = (raw.groupby(["hospitals", "scenario", "round"], sort=False)
               .agg(seconds=("seconds", "median"), bytes_up=("bytes_up", "median"),
                    senders=("senders", "last"),
                    restarts=("restarts", "max"), train_s=("train_s", "median"))
               .round(3).reset_index())
    return save(summ, "e20_network")


FLIPS = [round(0.1 * k, 1) for k in range(0, 11)]          # 0 = nobody attacks


def _attack_data(dataset, s):
    """(X_train, y_train, parts, X_test, y_test) for E21/E22."""
    if dataset == "Heart, 4 real sites":
        return _heart_split(s)
    Xtr, Xte, ytr, yte, _ = get_split()
    alpha = None if dataset == "CKD, 5 hospitals IID" else 0.5
    return Xtr, ytr, _parts(ytr, alpha, s), Xte, yte


def _attack_run(job):
    dataset, s, bad, mode, frac, screen, label, scale = job
    Xa, ya, parts, Xb, yb = _attack_data(dataset, s)
    m, _ = federated_deep_elm_exact(parts, Xa, ya, seed=s, mask_seed=s,
                                    poison=(bad,) if frac else (), screen=screen,
                                    flip=frac, flip_only=1 if mode == "targeted" else None,
                                    scale=scale)
    withheld = getattr(m, "screen_info", {}).get("withheld", [])
    return {"dataset": dataset, "seed": s, "attacker": bad, "mode": mode,
            "flip": frac, "scale": scale, "screen": label,
            **_rates(yb, m.predict(Xb)),
            "attacker_dropped": bool(frac) and bad not in m.kept,
            "honest_dropped": len(set(range(len(parts))) - set(m.kept) - {bad}
                                  - set(withheld)),
            "honest_withheld": len(set(withheld) - {bad})}


def _parallel(fn, jobs):
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with ProcessPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(fn, jobs, chunksize=4)))


ATTACK_SETS = {"CKD, 5 hospitals IID": [0], "CKD, Dirichlet 0.5": [0],
               "Heart, 4 real sites": [0, 1, 2, 3]}


def e21_partial_flips():
    """Harder attackers (decision.md weeks 7-8). E12 tested whole-site flips only.

    One attacking hospital flips a fraction 0.1-1.0 of its labels, either at
    random (noise) or targeted: only its positives, relabelled healthy -- the
    attack that hides disease. Detection rate per fraction, and the breaking
    point: the smallest fraction caught in >= 80% of runs.

    The rule-aware attacker knows the zero cut-off and can compute its own score
    (under cross-checked screening it is even sent beta_other), so it flips the
    largest fraction that keeps it in. Modelled as an oracle over the grid: per
    seed, the most damage among fractions where it was NOT dropped, against the
    same seed with nobody attacking.
    """
    print("E21  partial and targeted label flips")
    jobs = [(ds, s, bad, mode, frac, scr, lab, 1.0)
            for ds, bads in ATTACK_SETS.items() for bad in bads
            for s in list(SEEDS)[:5] for mode in ("random", "targeted")
            for frac in FLIPS for scr, lab in SCREEN3]
    raw = _parallel(_attack_run, jobs)
    save(raw, "e21_partial_flips_raw")
    att = raw[raw.flip > 0]
    det = (att.groupby(["dataset", "mode", "screen", "flip"], sort=False)
              .agg(detected_pct=("attacker_dropped", lambda v: 100 * v.mean()),
                   acc=("acc", "mean"), sensitivity=("sensitivity", "mean"),
                   honest_dropped=("honest_dropped", "sum"), runs=("seed", "count"))
              .round(2).reset_index())
    save(det, "e21_partial_flips")

    clean = raw[raw.flip == 0].set_index(["dataset", "seed", "attacker", "mode",
                                          "screen"])[["acc", "sensitivity"]]
    rows = []
    for key, g in att.groupby(["dataset", "seed", "attacker", "mode", "screen"],
                              sort=False):
        base = clean.loc[key]
        free = g[~g.attacker_dropped]
        caught = det[(det.dataset == key[0]) & (det["mode"] == key[3])
                     & (det.screen == key[4]) & (det.detected_pct >= 80)]
        best = (free.assign(acc_drop=base.acc - free.acc,
                            sens_drop=base.sensitivity - free.sensitivity)
                    .sort_values("acc_drop" if key[3] == "random" else "sens_drop")
                    .tail(1))
        rows.append({"dataset": key[0], "mode": key[3], "screen": key[4],
                     "breaking_point": caught.flip.min() if len(caught) else np.nan,
                     "max_undetected_flip": free.flip.max() if len(free) else 0.0,
                     "acc_drop": float(best.acc_drop.iloc[0]) if len(best) else 0.0,
                     "sens_drop": float(best.sens_drop.iloc[0]) if len(best) else 0.0})
    aware = (pd.DataFrame(rows).groupby(["dataset", "mode", "screen"], sort=False)
               .agg(breaking_point=("breaking_point", "first"),
                    max_undetected_flip=("max_undetected_flip", "mean"),
                    undetected_acc_drop=("acc_drop", "mean"),
                    undetected_sens_drop=("sens_drop", "mean"))
               .round(2).reset_index())
    return save(aware, "e21_rule_aware")


def e22_scaling():
    """Scaling attack: a hospital multiplies its final-round upload, counts
    included, as if it held `scale` times its patients. Scores are per patient,
    so scaling leaves a hospital's sign unchanged; the sum check binds scores to
    uploads, not uploads to reality. Paired with a flip fraction under the
    breaking point, it amplifies damage that screening lets through.
    """
    print("E22  scaling attack")
    jobs = [(ds, s, bad, "random", frac, scr, lab, c)
            for ds, bads in ATTACK_SETS.items() for bad in bads[:1]
            for s in list(SEEDS)[:5] for frac in (0.0, 0.2, 0.3, 1.0)
            for c in (1.0, 3.0, 10.0) for scr, lab in SCREEN3]
    raw = _parallel(_attack_run, jobs)
    save(raw, "e22_scaling_raw")
    summ = (raw.groupby(["dataset", "screen", "flip", "scale"], sort=False)
               .agg(acc=("acc", "mean"),
                    detected_pct=("attacker_dropped", lambda v: 100 * v.mean()),
                    honest_dropped=("honest_dropped", "sum"), runs=("seed", "count"))
               .round(2).reset_index())
    return save(summ, "e22_scaling")


ALL = [e2_e3_variants, e4_federated, e5_baselines, e6_cross_validation,
       e7_crypto, e8_privacy, e9_heterogeneity, e10_sequential,
       e11_preprocessing, e12_screening, e13_reconstruction, e14_fedprox,
       e15_hardware, e16_secure_screening, e17_heart_sites,
       e18_heart_federation, e19_heart_screening, e20_network,
       e21_partial_flips, e22_scaling]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    todo = ALL if (args.all or not args.only) else [
        f for f in ALL if f.__name__ in args.only]
    t0 = time.perf_counter()
    for fn in todo:
        fn()
    print("\nDone in " + str(round(time.perf_counter() - t0, 1)) + "s -> results/")
