"""Every figure in the deck, generated from results/*.csv -- nothing drawn by hand.

Run after src.experiments:  python -m src.figures
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
PAPER_TRAIN, PAPER_VAL = 98.21, 95.83
OURS, THEIRS = "#1f6f8b", "#b0b7bd"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def _short(name):
    """Slide-length labels; the CSVs keep the long ones."""
    return (name.replace("Ours: ", "").replace(" et al.", "")
                .replace(" (literal reading)", "").replace(" (canonical)", "")
                .replace(" (hyperparam reading)", "")
                .replace("Proposed FFL (paper claim)", "Paper claim")
                .replace("Exact federated", "Exact fed.")
                .replace("(naive weight averaging)", "(naive avg)"))


TICK = {"A1 Random stack 128/64/32 (literal reading)": "A1 random stack",
        "A2 ELM-AE Deep ELM 128/64/32 (canonical)": "A2 ELM-AE deep",
        "A3 Single-layer ELM (1024)": "A3 ELM-1024",
        "B MLP Adam lr.001 b32 100ep (hyperparam reading)": "B MLP (Adam)"}


def _tick(name):
    """Four-model axis labels short enough not to collide."""
    return TICK.get(name, _short(name))


def _save(fig, name):
    p = RESULTS / (name + ".png")
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("  -> results/" + name + ".png")


def fig2_accuracy_comparison():
    """The paper Fig 2, regenerated with our measurements beside it."""
    df = pd.read_csv(RESULTS / "e5_baseline_comparison.csv")
    df = df[~df.method.str.contains("FedProx")]
    df["label"] = df.method.map(_short)
    colors = [THEIRS if "Table 5" in s else OURS for s in df.source]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(df.label, df.accuracy, color=colors)
    for y, v in enumerate(df.accuracy):
        ax.text(v + 0.3, y, format(v, ".2f"), va="center", fontsize=7.5)
    ax.axvline(PAPER_TRAIN, ls="--", lw=1, color="crimson")
    ax.text(PAPER_TRAIN, -0.9, " paper headline 98.21%", color="crimson", fontsize=7)
    ax.set_xlim(80, 103)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Accuracy vs the paper Table 5\n"
                 "grey = as reported in the paper, blue = measured in this work",
                 fontsize=9)
    _save(fig, "fig2_accuracy_comparison")


def fig3_train_vs_validation():
    """The paper Fig 3: training vs validation accuracy per model."""
    df = pd.read_csv(RESULTS / "e2_variants_summary.csv")
    df["label"] = df.model.map(_tick)
    x = range(len(df))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar([i - 0.2 for i in x], df.train_acc, 0.4, label="Training (70%)", color=OURS)
    ax.bar([i + 0.2 for i in x], df.test_acc, 0.4, label="Validation (30%)",
           color="#f08a5d")
    ax.axhline(PAPER_TRAIN, ls="--", lw=1, color="crimson",
               label="paper training " + str(PAPER_TRAIN) + "%")
    ax.axhline(PAPER_VAL, ls=":", lw=1, color="darkgreen",
               label="paper validation " + str(PAPER_VAL) + "%")
    for i, (a, b) in enumerate(zip(df.train_acc, df.test_acc)):
        ax.text(i - 0.2, a + 0.4, format(a, ".1f"), ha="center", fontsize=7)
        ax.text(i + 0.2, b + 0.4, format(b, ".1f"), ha="center", fontsize=7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df.label, fontsize=7.5)
    ax.set_ylim(80, 103)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Training vs validation accuracy, mean of 10 seeds\n"
                 "the paper headline number is a TRAINING score", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, "fig3_train_vs_validation")


def fig_cv_confidence():
    """10 seeds x 5-fold CV: is 95.83% inside anyone confidence interval?"""
    df = pd.read_csv(RESULTS / "e6_cv_summary.csv")
    df["label"] = df.model.map(_tick)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.errorbar(df.label, df["mean"],
                yerr=[df["mean"] - df.ci95_lo, df.ci95_hi - df["mean"]],
                fmt="o", color=OURS, capsize=5, lw=1.5, ms=5)
    ax.axhline(PAPER_VAL, ls=":", lw=1.2, color="darkgreen",
               label="paper validation " + str(PAPER_VAL) + "%")
    for i, r in df.iterrows():
        ax.annotate(format(r["mean"], ".2f") + " +/- "
                    + format(r["ci95_hi"] - r["mean"], ".2f") + " (CI)",
                    (i, r["mean"]), textcoords="offset points",
                    xytext=(8, -3), fontsize=7)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df.label, fontsize=7.5)
    ax.set_ylabel("CV accuracy (%)")
    ax.set_title("50 folds per model, 95% confidence intervals\n"
                 "the paper reports a single split and no interval", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, "fig_cv_confidence")


def fig_federated_scaling():
    """Exact aggregation is flat in client count; weight averaging is not."""
    df = pd.read_csv(RESULTS / "e4_federated_scaling.csv")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8, 3.4))
    ax.plot(df.n_clients, df.deep_exact_test_acc, "o-", color=OURS,
            label="Exact fed. Deep ELM-AE (ours)")
    ax.plot(df.n_clients, df.exact_test_acc, "s-", color="#6a9a3c",
            label="Exact fed. ELM (random stack)")
    ax.plot(df.n_clients, df.fedavg_test_acc, "^--", color="crimson",
            label="Naive FedAvg, 20 rounds")
    ax.axhline(PAPER_VAL, ls=":", lw=1, color="gray")
    ax.set_xlabel("Hospital nodes")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(68, 102)
    ax.set_title("Accuracy vs number of nodes", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower left")

    ax2.plot(df.n_clients, df.deep_exact_bytes / 1024, "o-", color=OURS,
             label="Exact Deep ELM-AE (4 rounds)")
    ax2.plot(df.n_clients, df.exact_bytes / 1024, "s-", color="#6a9a3c",
             label="Exact ELM (1 round)")
    ax2.plot(df.n_clients, df.fedavg_bytes_20r / 1024, "^--", color="crimson",
             label="FedAvg (20 rounds)")
    ax2.set_xlabel("Hospital nodes")
    ax2.set_ylabel("Uploaded (KiB)")
    ax2.set_yscale("log")
    ax2.set_title("Communication cost", fontsize=9)
    ax2.legend(fontsize=6.5)
    _save(fig, "fig_federated_scaling")


def fig_mia_auc():
    """The paper 45% -> under 5% attack success, measured properly."""
    df = pd.read_csv(RESULTS / "e8_privacy_mia.csv")
    fed = df[df.note != "centralised"].copy()
    fed["label"] = (fed.setting
                    .str.replace("Exact federated ELM (plaintext)", "plaintext",
                                 regex=False)
                    .str.replace("+ secure aggregation (masking / Paillier)",
                                 "SecAgg / Paillier", regex=False)
                    .str.replace("+ DP output perturbation (sigma=", "noise s=",
                                 regex=False)
                    .str.replace(")", "", regex=False))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4),
                                  gridspec_kw={"width_ratios": [1.1, 1]})
    cen = df[df.note == "centralised"].groupby("setting").mia_auc.agg(["mean", "std"])
    cen.index = [_tick(i) for i in cen.index]
    ax.bar(range(len(cen)), cen["mean"], yerr=cen["std"], color=OURS, capsize=4)
    ax.axhline(0.5, ls="--", color="crimson", lw=1.2, label="0.5 = no leakage")
    ax.set_xticks(range(len(cen)))
    ax.set_xticklabels(cen.index, fontsize=6.5, rotation=20, ha="right")
    ax.set_ylim(0.3, 0.75)
    ax.set_ylabel("Membership-inference AUC")
    ax.set_title("Leakage per model (5 seeds)", fontsize=9)
    ax.legend(fontsize=7)

    ax2.plot(range(len(fed)), fed.mia_auc, "o-", color=OURS, label="MIA AUC")
    ax2.axhline(0.5, ls="--", color="crimson", lw=1.2)
    ax2.set_xticks(range(len(fed)))
    ax2.set_xticklabels(fed.label, fontsize=6.5, rotation=30, ha="right")
    ax2.set_ylabel("MIA AUC")
    ax2b = ax2.twinx()
    ax2b.plot(range(len(fed)), fed.test_acc, "s:", color="#f08a5d",
              label="Test accuracy")
    ax2b.set_ylabel("Test accuracy (%)", color="#f08a5d")
    ax2b.grid(False)
    ax2.set_title("Gaussian noise on the released model\n(not formal DP: no epsilon)",
                  fontsize=9)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="center left")
    _save(fig, "fig_mia_auc")


def fig_noniid():
    """Dirichlet label skew -- the heterogeneity the paper names but never tests."""
    df = pd.read_csv(RESULTS / "e9_noniid_summary.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.errorbar(df.alpha, df.exact_test_acc_mean, yerr=df.exact_test_acc_std,
                fmt="o-", color=OURS, capsize=4, label="Exact aggregation (ours)")
    ax.errorbar(df.alpha, df.fedavg_test_acc_mean, yerr=df.fedavg_test_acc_std,
                fmt="^--", color="crimson", capsize=4, label="Naive FedAvg")
    ax.set_xscale("log")
    ax.set_xlabel("Dirichlet alpha  (left = extreme label skew)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Non-IID robustness, 5 seeds per setting\n"
                 "exact aggregation is invariant to the partition", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, "fig_noniid")


def fig_poisoning():
    """Label-flip attack vs the four aggregators."""
    df = pd.read_csv(RESULTS / "e9_poisoning.csv")
    piv = df.pivot(index="n_malicious", columns="aggregation", values="test_acc")
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    piv.plot(kind="bar", ax=ax, rot=0, width=0.78,
             color=["crimson", "#6a9a3c", OURS, "#f08a5d"])
    ax.set_xlabel("Malicious nodes out of 5 (label-flipping)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Robust aggregation under model poisoning\n"
                 "the paper claims robustness without testing it", fontsize=9)
    ax.legend(fontsize=7, title=None)
    _save(fig, "fig_poisoning")


def fig_crypto_overhead():
    """Measured encryption cost against the paper unsourced +15%."""
    df = pd.read_csv(RESULTS / "e7_crypto_overhead.csv")
    short = {"beta only": "beta only", "sufficient stats A,B": "A,B stats"}
    df["label"] = (df.payload.str.split(" (", regex=False).str[0].map(short)
                   + "\n" + df.key_bits.astype(str) + "-bit")
    x = range(len(df))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8, 3.4))
    ax.bar(x, df.time_ratio, color=OURS, label="Paillier HE (measured)")
    for i, v in enumerate(df.time_ratio):
        ax.text(i, v * 1.3, format(v, ",.0f") + "x", ha="center", fontsize=7)
    ax.axhline(1.15, ls="--", color="crimson", lw=1.2, label="paper claim: +15% = 1.15x")
    ax.set_yscale("log")
    ax.set_ylim(top=df.time_ratio.max() * 8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df.label, fontsize=6.5)
    ax.set_ylabel("Paillier time / plaintext time")
    ax.set_title("Aggregation time ratio", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")

    ax2.bar(x, df.bandwidth_inflation_x, color=OURS)
    for i, v in enumerate(df.bandwidth_inflation_x):
        ax2.text(i, v + 1, format(v, ".0f") + "x", ha="center", fontsize=7)
    ax2.axhline(1.15, ls="--", color="crimson", lw=1.2, label="+15% would be 1.15x")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(df.label, fontsize=6.5)
    ax2.set_ylim(0, df.bandwidth_inflation_x.max() * 1.35)
    ax2.set_ylabel("Ciphertext / plaintext bytes")
    ax2.set_title("Bandwidth inflation", fontsize=9)
    ax2.legend(fontsize=6.5)
    _save(fig, "fig_crypto_overhead")


def fig_sequential():
    """OS-ELM: the real-time sequential the acronym promises."""
    df = pd.read_csv(RESULTS / "e10_sequential_latency.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(df.chunk_size, df.mean_latency_ms, "o-", color=OURS, label="OS-ELM mean")
    ax.plot(df.chunk_size, df.p95_latency_ms, "s--", color="#6a9a3c", label="OS-ELM p95")
    ax.axhline(df.batch_retrain_ms.iloc[0], ls="--", color="crimson", lw=1.2,
               label="full batch retrain ("
                     + format(df.batch_retrain_ms.iloc[0], ".2f") + " ms)")
    ax.set_xlabel("New records per update")
    ax.set_ylabel("Update latency (ms)")
    ax.set_title("Incremental update cost vs retraining from scratch\n"
                 "final accuracy "
                 + format(df.final_test_acc.iloc[0], ".2f")
                 + "%, identical to batch", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, "fig_sequential")


def fig_preprocessing():
    """Who computes the scaling statistics? Pooled vs federated vs per-hospital."""
    df = pd.read_csv(RESULTS / "e11_preprocessing.csv")
    x = range(len(df))
    bars = [("pooled_median", "Pooled fit (not available\nto a real federation)", THEIRS),
            ("federated_exact", "Federated sums (ours)", OURS),
            ("local_only", "Each hospital alone\n(paper, read literally)", "crimson")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for j, (col, label, color) in enumerate(bars):
        xs = [i + (j - 1) * 0.27 for i in x]
        ax.bar(xs, df[col + "_acc_mean"], 0.27, yerr=df[col + "_acc_std"],
               capsize=3, color=color, label=label)
        for xi, v, sd in zip(xs, df[col + "_acc_mean"], df[col + "_acc_std"]):
            ax.text(xi, v + sd + 0.6, format(v, ".1f"), ha="center", fontsize=6.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df.split)
    ax.set_ylim(70, 104)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Preprocessing statistics, 5 seeds per split\n"
                 "per-hospital scaling breaks under skew; summed statistics do not",
                 fontsize=9)
    ax.legend(fontsize=6.5, loc="lower left")
    _save(fig, "fig_preprocessing")


def fig_screening():
    """Screened exact aggregation vs plain exact under label flipping."""
    df = pd.read_csv(RESULTS / "e12_screening.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2), sharey=True)
    for ax, (split, g) in zip(axes, df.groupby("split", sort=False)):
        x = g.n_malicious.to_numpy()
        ax.bar(x - 0.2, g.exact_acc, 0.4, color=THEIRS, label="Exact, no screening")
        ax.bar(x + 0.2, g.screened_acc, 0.4, color=OURS, label="Exact + screening (ours)")
        for xi, a, b in zip(x, g.exact_acc, g.screened_acc):
            ax.text(xi - 0.2, a + 1.5, format(a, ".0f"), ha="center", fontsize=6.5)
            ax.text(xi + 0.2, b + 1.5, format(b, ".0f"), ha="center", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xlabel("Malicious hospitals of 5")
        ax.set_title(split, fontsize=9)
        ax.set_ylim(0, 108)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Label-flip poisoning, mean of 5 seeds: screening recovers the model "
                 "while honest hospitals hold the majority", fontsize=9)
    _save(fig, "fig_screening")


def fig_reconstruction():
    """What a curious server rebuilds from uploads: one hospital vs the sum."""
    df = pd.read_csv(RESULTS / "e13_reconstruction.csv")
    groups = [("IID", "one hospital, A_k and B_k"), ("IID", "one hospital, A_k only"),
              ("Dirichlet 0.1", "one hospital, A_k and B_k"),
              ("Dirichlet 0.1", "one hospital, A_k only")]
    labels = [sp + "\n" + c.replace("one hospital, ", "") for sp, c in groups]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, (sp, c) in enumerate(groups):
        g = df[(df.split == sp) & (df.case == c)]
        ax.scatter([i] * len(g), g.pct_recovered, color=OURS, zorder=3)
        ax.bar(i, g.pct_recovered.mean(), 0.6, color=OURS, alpha=0.35)
    tot = df[df.hospital == -1].iloc[0]
    ax.bar(len(groups), tot.pct_recovered, 0.6, color="crimson", alpha=0.6)
    ax.scatter([len(groups)], [tot.pct_recovered], color="crimson", zorder=3)
    ax.text(len(groups), tot.pct_recovered + 3,
            format(tot.pct_recovered, ".0f") + "%", ha="center", fontsize=7)
    ax.set_xticks(range(len(groups) + 1))
    ax.set_xticklabels(labels + ["sum of all " + str(tot.n_records) +
                                 "\n(what SecAgg shows)"], fontsize=6.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Records rebuilt within 0.01 (%)")
    ax.set_title("Server rebuilding patient records from first-layer uploads\n"
                 "dots = individual hospitals, best of 3 restarts", fontsize=9)
    _save(fig, "fig_reconstruction")


def fig_secure_screening():
    """E16: screening on masked uploads -- accuracy, liars, and what privacy costs."""
    df = pd.read_csv(RESULTS / "e16_secure_screening.csv")
    E12 = "E12 leave-one-out (server sees uploads)"
    SELF = "Self-scored leave-one-out (masked)"
    CC = "Cross-checked groups (masked)"
    NOWH = "Cross-checked groups, no withholding (masked)"
    five = df[(df.hospitals == 5) & (df.n_malicious > 0)]
    cells = five[["split", "n_malicious"]].drop_duplicates().to_numpy()
    bars = [(E12, False, THEIRS, "E12 (server sees every upload)"),
            (CC, False, OURS, "Cross-checked, masked (ours)"),
            (SELF, True, "crimson", "Self-scored, masked, attacker lies")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6),
                                 gridspec_kw={"width_ratios": [2.2, 1]})
    w = 0.27
    for j, (name, lie, color, label) in enumerate(bars):
        acc = [five[(five.split == s) & (five.n_malicious == k) & (five.screen == name)
                    & (five.attacker_lies == lie)].acc.iloc[0] for s, k in cells]
        x = [i + (j - 1) * w for i in range(len(cells))]
        ax.bar(x, acc, w, color=color, label=label)
        for xi, a in zip(x, acc):
            ax.text(xi, a + 1.5, format(a, ".0f"), ha="center", fontsize=6)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"{s}\n{k} bad" for s, k in cells], fontsize=7)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Test accuracy (%), mean of 5 seeds")
    ax.legend(fontsize=6.5, loc="upper center", ncol=3, frameon=False)
    caught = df[(df.screen == CC) & df.attacker_lies]
    ax.set_title(f"5 hospitals. Lying attackers under cross-checking (5-10 hospitals): "
                 f"caught in {int(caught.cheat_detected.sum())}/"
                 f"{int(caught.runs.sum())} runs", fontsize=8.5)

    att = df[(df.n_malicious > 0) & ~df.attacker_lies]
    ns = sorted(att.hospitals.unique())
    runs = [att[(att.hospitals == n) & (att.screen == CC)].runs.sum() for n in ns]
    exp = [att[(att.hospitals == n) & (att.screen == NOWH)].honest_exposed.sum()
           for n in ns]
    wh = [att[(att.hospitals == n) & (att.screen == CC)].honest_withheld.sum()
          for n in ns]
    x = range(len(ns))
    bx.bar([i - 0.2 for i in x], exp, 0.4, color="crimson",
           label="honest exposed, no withholding")
    bx.bar([i + 0.2 for i in x], wh, 0.4, color=OURS,
           label="honest withheld instead (exposed: 0)")
    for i in x:
        bx.text(i - 0.2, exp[i] + 0.3, str(int(exp[i])), ha="center", fontsize=7)
        bx.text(i + 0.2, wh[i] + 0.3, str(int(wh[i])), ha="center", fontsize=7)
    bx.set_xticks(list(x))
    bx.set_xticklabels([f"{n} hospitals\n({r} runs)" for n, r in zip(ns, runs)],
                       fontsize=7)
    bx.set_ylim(0, max(exp + wh) * 1.4 + 1)
    bx.set_ylabel("Honest hospitals, total over runs")
    bx.legend(fontsize=6.5)
    bx.set_title("What privacy costs, runs with attackers", fontsize=8.5)
    _save(fig, "fig_secure_screening")


def fig_heart():
    """E18 + E19: four real hospitals -- who gains from federating, and screening."""
    fed = pd.read_csv(RESULTS / "e18_heart_federation.csv")
    scr = pd.read_csv(RESULTS / "e19_heart_screening.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6))
    sites = list(dict.fromkeys(fed.site))
    styles = [("alone", THEIRS), ("federated", "#7fb3c8"),
              ("federated + site threshold", OURS)]
    for j, (model, color) in enumerate(styles):
        v = [fed[(fed.site == s) & (fed.model == model)].balanced_acc.iloc[0] for s in sites]
        x = [i + (j - 1) * 0.27 for i in range(len(sites))]
        ax.bar(x, v, 0.27, color=color, label=model)
        for xi, a in zip(x, v):
            ax.text(xi, a + 1.2, format(a, ".0f"), ha="center", fontsize=6.5)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels(sites, fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Balanced accuracy (%), own test patients")
    ax.legend(fontsize=6.5, loc="upper center", ncol=3, frameon=False)
    ax.set_title("Each hospital on its own patients, mean of 5 splits", fontsize=8.5)

    bad = list(dict.fromkeys(scr.poisoned))
    styles = [("none", THEIRS), ("E12 leave-one-out", "#7fb3c8"),
              ("cross-checked, masked", OURS)]
    for j, (sc, color) in enumerate(styles):
        g = [scr[(scr.poisoned == b) & (scr.screen == sc)].iloc[0] for b in bad]
        x = [i + (j - 1) * 0.27 for i in range(len(bad))]
        bx.bar(x, [r.acc for r in g], 0.27, color=color, label=sc)
        for xi, r in zip(x, g):
            bx.text(xi, r.acc + 1.2, format(r.acc, ".0f"), ha="center", fontsize=6.5)
    bx.set_xticks(range(len(bad)))
    bx.set_xticklabels(["nobody" if b == "nobody" else b + "\nflipped" for b in bad],
                       fontsize=7.5)
    bx.set_ylim(0, 112)
    bx.set_yticks(range(0, 101, 20))
    bx.set_ylabel("Accuracy (%), all sites' test patients")
    bx.legend(fontsize=6.5, loc="upper center", ncol=3, frameon=False)
    bx.set_title("Screening when one real hospital flips its labels", fontsize=8.5)
    _save(fig, "fig_heart")


def fig_attacks():
    """E21 + E22: detection against flip fraction, and what scaling does."""
    det = pd.read_csv(RESULTS / "e21_partial_flips.csv")
    sc = pd.read_csv(RESULTS / "e22_scaling.csv")
    sets = list(dict.fromkeys(det.dataset))
    fig, axes = plt.subplots(1, len(sets) + 1, figsize=(12, 3.3))
    lines = [("E12 leave-one-out", "random", OURS, "-"),
             ("E12 leave-one-out", "targeted", OURS, "--"),
             ("cross-checked, masked", "random", "crimson", "-"),
             ("cross-checked, masked", "targeted", "crimson", "--")]
    for ax, ds in zip(axes, sets):
        for scr, mode, color, ls in lines:
            g = det[(det.dataset == ds) & (det.screen == scr) & (det["mode"] == mode)]
            ax.plot(g.flip * 100, g.detected_pct, ls, color=color, marker="o", ms=3,
                    label=f"{scr.split(',')[0]}, {mode}")
        ax.axhline(80, color="grey", lw=0.8, ls=":")
        ax.set_ylim(-5, 105)
        ax.set_xlabel("Labels flipped by the attacker (%)")
        ax.set_title(ds, fontsize=8.5)
    axes[0].set_ylabel("Attacker caught (% of runs)")
    axes[0].legend(fontsize=6, loc="upper left")
    bx = axes[-1]
    g = sc[(sc.dataset == "Heart, 4 real sites") & (sc.screen == "E12 leave-one-out")]
    for flip, color, dy in ((0.3, OURS, -7), (1.0, "crimson", 3)):
        h = g[g.flip == flip]
        bx.plot(h.scale, h.acc, marker="o", color=color, label=f"{flip:.0%} flipped")
        for x, a, d in zip(h.scale, h.acc, h.detected_pct):
            bx.text(x, a + dy, f"caught {d:.0f}%", ha="center", fontsize=6, color=color)
    bx.set_xscale("log")
    bx.set_xlim(0.7, 14)
    bx.set_xticks([1, 3, 10])
    bx.set_xticklabels(["1x", "3x", "10x"])
    bx.set_ylim(0, 100)
    bx.set_xlabel("Upload scaled by")
    bx.set_ylabel("Accuracy (%)")
    bx.legend(fontsize=6.5, loc="lower left")
    bx.set_title("Heart, E12: inflating the upload", fontsize=8.5)
    _save(fig, "fig_attacks")


ALL = [fig2_accuracy_comparison, fig3_train_vs_validation, fig_cv_confidence,
       fig_federated_scaling, fig_mia_auc, fig_noniid, fig_poisoning,
       fig_crypto_overhead, fig_sequential, fig_preprocessing, fig_screening,
       fig_reconstruction, fig_secure_screening, fig_heart, fig_attacks]

if __name__ == "__main__":
    for f in ALL:
        f()
    print(str(len(ALL)) + " figures written to results/")
