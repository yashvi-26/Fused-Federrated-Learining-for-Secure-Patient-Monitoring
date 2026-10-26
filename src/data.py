"""UCI Chronic Kidney Disease (ID 336) loader + federated partitioners.

The raw ARFF is malformed in three distinct ways; see clean_rows() for the
exact anomalies and the rule that fixes all of them.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARFF = ROOT / "data" / "Chronic_Kidney_Disease" / "chronic_kidney_disease.arff"

# 24 features + class, in file order. 'sg','al','su' are declared nominal in the
# ARFF header but are genuinely ordered, so we treat them as numeric.
COLUMNS = ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu",
           "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "htn", "dm",
           "cad", "appet", "pe", "ane", "class"]
NUMERIC = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot",
           "hemo", "pcv", "wbcc", "rbcc"]
CATEGORICAL = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
# Binary categoricals -> 1 encodes the clinically abnormal / present state.
POSITIVE_LEVEL = {"rbc": "abnormal", "pc": "abnormal", "pcc": "present",
                  "ba": "present", "htn": "yes", "dm": "yes", "cad": "yes",
                  "appet": "poor", "pe": "yes", "ane": "yes"}


def clean_rows(path=ARFF):
    """Parse the @data section into 400 rows x 25 fields.

    Three anomalies in the UCI file, all fixed by one rule (drop empty tokens):
      * 15 rows carry embedded TAB characters (e.g. ",\tno," and "\t?")
      * 2 rows end with a trailing comma  -> 26 fields, last one empty
      * 1 row (line 370) has a spurious empty field mid-row ("no,,no")
    Missing values are '?' everywhere, never empty, so an empty token is always
    junk and can be dropped unconditionally.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().lower() == "@data")

    rows = []
    for raw in lines[start + 1:]:
        line = raw.replace("\t", "")
        if not line.strip():
            continue
        tokens = [t.strip() for t in line.split(",")]
        tokens = [t for t in tokens if t != ""]          # the one rule
        if len(tokens) != len(COLUMNS):
            raise ValueError(f"expected {len(COLUMNS)} fields, got {len(tokens)}: {raw!r}")
        rows.append(tokens)
    return rows


def load_ckd(path=ARFF):
    """Return (X, y) as DataFrame/Series. y: 1 = ckd (paper's 'Positive'), 0 = notckd."""
    df = pd.DataFrame(clean_rows(path), columns=COLUMNS).replace("?", np.nan)

    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].str.lower().str.strip()

    y = (df["class"].str.strip().str.lower() == "ckd").astype(int)
    X = df.drop(columns=["class"])
    return X, y


# ------------------------------------------- UCI Heart Disease, 4 real sites
#
# Collected at four real hospitals (Janosi et al., UCI id 45): the sites differ
# in case mix AND in what they record, so a split by site is real
# heterogeneity, not a simulated Dirichlet one. SHA-256 of each file is in
# decision.md (weeks 3-4).

HEART = ROOT / "data" / "heart"
HEART_SITES = {"Cleveland": "processed.cleveland.data",
               "Hungary": "processed.hungarian.data",
               "Switzerland": "processed.switzerland.data",
               "VA Long Beach": "processed.va.data"}
HEART_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                 "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
# Unordered codes, one-hot encoded; a missing code stays missing in every
# indicator, so imputation fills it later instead of reading it as "no".
HEART_ONEHOT = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2], "slope": [1, 2, 3],
                "thal": [3, 6, 7]}


def load_heart():
    """Return (X, y, site): X all-numeric with NaN for missing, y = num > 0.

    chol and trestbps of 0 are missing-value codes, not measurements:
    Switzerland records every cholesterol as 0.
    """
    frames = []
    for site, f in HEART_SITES.items():
        df = pd.read_csv(HEART / f, header=None, names=HEART_COLUMNS, na_values="?")
        df["site"] = site
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df[["chol", "trestbps"]] = df[["chol", "trestbps"]].replace(0, np.nan)
    for c, codes in HEART_ONEHOT.items():
        for v in codes:
            df[f"{c}_{v}"] = np.where(df[c].isna(), np.nan, (df[c] == v).astype(float))
    y = (df["num"] > 0).astype(int)
    X = df.drop(columns=list(HEART_ONEHOT) + ["num", "site"])
    return X, y, df["site"]


def preprocess(X_train, X_test):
    """Impute (median / mode, fitted on TRAIN only), binary-encode, standardise.

    Statistics come from the training split exclusively, so no test information
    leaks into the fitted transform.
    """
    Xtr, Xte = X_train.copy(), X_test.copy()

    for c in NUMERIC:
        fill = Xtr[c].median()
        Xtr[c] = Xtr[c].fillna(fill)
        Xte[c] = Xte[c].fillna(fill)

    for c in CATEGORICAL:
        mode = Xtr[c].mode()
        fill = mode.iloc[0] if len(mode) else POSITIVE_LEVEL[c]
        Xtr[c] = (Xtr[c].fillna(fill) == POSITIVE_LEVEL[c]).astype(float)
        Xte[c] = (Xte[c].fillna(fill) == POSITIVE_LEVEL[c]).astype(float)

    mu, sd = Xtr[NUMERIC].mean(), Xtr[NUMERIC].std().replace(0, 1.0)
    Xtr[NUMERIC] = (Xtr[NUMERIC] - mu) / sd
    Xte[NUMERIC] = (Xte[NUMERIC] - mu) / sd

    cols = NUMERIC + CATEGORICAL
    return Xtr[cols].to_numpy(float), Xte[cols].to_numpy(float), cols


# ------------------------------------------------- federated preprocessing
#
# preprocess() above fits its statistics on the POOLED training set -- which a
# federation does not have. The paper says each node preprocesses on its own,
# but per-node scaling puts every hospital in a different feature space (see
# results/e11_preprocessing.csv). The fix is the same trick as fl.py: every
# statistic preprocessing needs is a per-column sum, so hospitals upload sums
# and the server combines them exactly. Mean imputation replaces the median,
# because a median is not a sum.

def client_summary(df, num=NUMERIC, cat=CATEGORICAL):
    """Hospital-side: per-column counts and sums. No record leaves the node."""
    v = df[num]
    return {"n": len(df), "count": v.notna().sum(), "s1": v.sum(),
            "s2": (v ** 2).sum(),
            "cat": {c: (int((df[c] == POSITIVE_LEVEL[c]).sum()),
                        int(df[c].notna().sum())) for c in cat}}


def combine_summaries(summaries):
    """Server-side: exact global fill values, mean and std from the sums."""
    n = sum(s["n"] for s in summaries)
    count = sum(s["count"] for s in summaries)
    s1 = sum(s["s1"] for s in summaries)
    s2 = sum(s["s2"] for s in summaries)
    fill = s1 / count
    # Moments of the column after imputation: each missing value adds `fill`.
    S1, S2 = s1 + (n - count) * fill, s2 + (n - count) * fill ** 2
    mu = S1 / n
    sd = np.sqrt((S2 - n * mu ** 2) / (n - 1)).replace(0, 1.0)
    cat_fill = {}
    for c in summaries[0]["cat"]:
        pos = sum(s["cat"][c][0] for s in summaries)
        seen = sum(s["cat"][c][1] for s in summaries)
        cat_fill[c] = POSITIVE_LEVEL[c] if 2 * pos > seen else "__other__"
    return fill, mu, sd, cat_fill


def apply_transform(df, params):
    fill, mu, sd, cat_fill = params
    num, cat = list(fill.index), list(cat_fill)
    d = df.copy()
    d[num] = (d[num].fillna(fill) - mu) / sd
    for c in cat:
        d[c] = (d[c].fillna(cat_fill[c]) == POSITIVE_LEVEL[c]).astype(float)
    return d[num + cat].to_numpy(float)


def preprocess_federated(X_train, X_test, parts, num=NUMERIC, cat=CATEGORICAL):
    """Same output as preprocess(), but built from per-hospital sums only.

    num/cat default to the CKD columns; load_heart() data is all-numeric, so it
    passes num=list(X.columns), cat=[].
    """
    params = combine_summaries([client_summary(X_train.iloc[p], num, cat)
                                for p in parts])
    return (apply_transform(X_train, params), apply_transform(X_test, params),
            list(num) + list(cat))


def partition_iid(n, n_clients, seed=42):
    """Even random split of sample indices across clients."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [np.sort(a) for a in np.array_split(idx, n_clients)]


def partition_dirichlet(y, n_clients, alpha, seed=42, min_per_client=4):
    """Label-skewed non-IID split. Small alpha => each client sees few classes.

    Retries until every client holds at least min_per_client samples, because an
    empty client makes federated averaging ill-defined.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    for _ in range(200):
        parts = [[] for _ in range(n_clients)]
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            p = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
            for c, chunk in enumerate(np.split(idx, cuts)):
                parts[c].extend(chunk.tolist())
        if all(len(p) >= min_per_client for p in parts):
            return [np.sort(np.array(p)) for p in parts]
    raise RuntimeError(f"could not build a Dirichlet split with alpha={alpha}")


if __name__ == "__main__":
    X, y = load_ckd()
    assert X.shape == (400, 24), X.shape
    assert int((y == 1).sum()) == 250 and int((y == 0).sum()) == 150, y.value_counts()

    from sklearn.model_selection import train_test_split
    Xtr_df, Xte_df, ytr, yte = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y)
    Xtr, Xte, cols = preprocess(Xtr_df, Xte_df)
    assert Xtr.shape == (280, 24) and Xte.shape == (120, 24)
    assert not np.isnan(Xtr).any() and not np.isnan(Xte).any()

    parts = partition_iid(len(ytr), 5)
    assert sum(len(p) for p in parts) == 280
    assert len(set(np.concatenate(parts))) == 280, "IID partition must not overlap"

    dp = partition_dirichlet(ytr.to_numpy(), 5, alpha=0.1)
    assert sum(len(p) for p in dp) == 280
    assert len(set(np.concatenate(dp))) == 280, "Dirichlet partition must not overlap"

    # Federated preprocessing from per-hospital sums == fitting on the pool.
    pooled = combine_summaries([client_summary(Xtr_df)])
    for split in (parts, dp):
        Fa, Fb, _ = preprocess_federated(Xtr_df, Xte_df, split)
        assert np.allclose(Fa, apply_transform(Xtr_df, pooled), atol=1e-10)
        assert np.allclose(Fb, apply_transform(Xte_df, pooled), atol=1e-10)
    assert not np.isnan(Fa).any()

    # Heart Disease: 920 patients at 4 real sites; site split is federated.
    H, hy, site = load_heart()
    assert H.shape == (920, 22) and int(hy.sum()) == 509, (H.shape, hy.sum())
    assert site.value_counts().to_dict() == {"Cleveland": 303, "Hungary": 294,
                                             "VA Long Beach": 200, "Switzerland": 123}
    assert H.loc[site == "Switzerland", "chol"].isna().all(), "chol 0 = missing"
    sites = [np.flatnonzero(site == s) for s in HEART_SITES]
    cols = list(H.columns)
    Fh, _, _ = preprocess_federated(H, H, sites, cols, [])
    pooled_h = combine_summaries([client_summary(H, cols, [])])
    assert np.allclose(Fh, apply_transform(H, pooled_h), atol=1e-10)
    assert not np.isnan(Fh).any()

    print(f"OK  400 rows, 24 features, class 250 ckd / 150 notckd")
    print(f"OK  heart: 920 patients at 4 sites; per-site federated "
          f"preprocessing == pooled fit")
    print(f"OK  federated preprocessing from per-hospital sums == pooled fit "
          f"(IID and Dirichlet splits)")
    print(f"    train {Xtr.shape} test {Xte.shape}")
    print(f"    missing values imputed; train-only statistics")
    print(f"    IID sizes      {[len(p) for p in parts]}")
    print(f"    Dirichlet a=0.1 sizes {[len(p) for p in dp]}")
