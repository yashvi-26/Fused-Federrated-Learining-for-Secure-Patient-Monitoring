"""Privacy and robustness attacks.

The paper asserts a "95% privacy improvement" and that inference-attack success
falls "from 45% to under 5%", with no attack, threat model or metric definition
given. A percentage improvement is meaningless without a baseline measurement,
so we replace it with the standard quantity from the literature: the AUC of a
membership-inference attack.

  AUC = 0.5  -> the attacker does no better than guessing (no leakage)
  AUC > 0.5  -> the model leaks whether a record was in its training set

Attack implemented: the Yeom et al. (CSF 2018) loss-threshold attack, the
standard shadow-model-free baseline. The attacker scores each record by the
model's confidence in its true label; training members are scored higher
because the model fits them better. Shokri-style shadow models are deliberately
not used -- they assume the attacker can sample the same distribution, which is
not a realistic cross-silo hospital threat model.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def confidence_scores(model, X, y):
    """Model's predicted probability of each record's TRUE label."""
    p = model.predict_proba(X)
    return p[np.arange(len(y)), np.asarray(y, int)]


def membership_inference_auc(model, X_members, y_members, X_nonmembers, y_nonmembers):
    """Yeom loss-threshold attack. Returns AUC; 0.5 means no measurable leakage."""
    s_in = confidence_scores(model, X_members, y_members)
    s_out = confidence_scores(model, X_nonmembers, y_nonmembers)
    scores = np.concatenate([s_in, s_out])
    labels = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_out))])
    return float(roc_auc_score(labels, scores))


def attack_advantage(auc):
    """Yeom's 'advantage' = 2*(AUC - 0.5): 0 = no leakage, 1 = perfect inference."""
    return 2.0 * (auc - 0.5)


def gaussian_mechanism(value, sigma, seed=0):
    """Output perturbation: add calibrated Gaussian noise to an aggregate."""
    rng = np.random.default_rng(seed)
    return np.asarray(value, float) + rng.normal(0, sigma, np.shape(value))


def label_flip(y, fraction=1.0, seed=0, only=None):
    """Flip labels on a fraction of a client's data (data-poisoning attack).
    only=1 flips just that fraction of the positives: sick relabelled healthy,
    the attack that hides disease rather than adding noise."""
    y = np.asarray(y).copy()
    pool = np.arange(len(y)) if only is None else np.flatnonzero(y == only)
    if fraction >= 1.0 and only is None:
        return 1 - y
    rng = np.random.default_rng(seed)
    idx = rng.choice(pool, int(round(fraction * len(pool))), replace=False)
    y[idx] = 1 - y[idx]
    return y


# ------------------------------------------------- reconstruction from uploads
#
# A curious server holds a hospital's first-layer upload A_k = H'H, B_k = H'X
# with H = relu(X W + b), and knows W, b because they come from the shared
# seed. For n_k patients and 24 features that is 24 n_k unknowns against
# 128*129/2 + 128*24 equations, so the records are usually pinned down. We
# solve for them: least squares on the upload, starting from noise. ReLU's
# flat half traps a direct solve, so we start from a smooth softplus and
# sharpen it to ReLU, warm-starting each stage.

SHARPNESS = (3, 10, 30, 100, 300, 1000, None)       # None = exact ReLU


def invert_upload(A, B, W, b, n, seed=0, max_iter=5000):
    """Rebuild n records from an upload. B=None attacks A = H'H alone.

    Returns (X_hat, residual); residual is the relative squared misfit to the
    upload, the only score an attacker without the true records can see.
    Rows of X_hat come back in arbitrary order.
    """
    d = W.shape[0]
    na = np.sum(A * A)
    nb = 1.0 if B is None else np.sum(B * B)

    def loss(x, k):
        X = x.reshape(n, d)
        P = X @ W + b
        if k is None:
            H, dH = np.maximum(P, 0.0), (P > 0).astype(float)
        else:
            H, dH = np.logaddexp(0, k * P) / k, expit(k * P)
        R1 = H.T @ H - A
        f, gH, gX = np.sum(R1 * R1) / na, 4 * H @ R1 / na, 0.0
        if B is not None:
            R2 = H.T @ X - B
            f += np.sum(R2 * R2) / nb
            gH, gX = gH + 2 * X @ R2.T / nb, 2 * H @ R2 / nb
        return f, ((gH * dH) @ W.T + gX).ravel()

    x = np.random.default_rng(seed).normal(size=n * d)
    for k in SHARPNESS:
        x = minimize(loss, x, args=(k,), jac=True, method="L-BFGS-B",
                     options={"maxiter": max_iter, "ftol": 1e-20, "gtol": 1e-14}).x
    return x.reshape(n, d), float(loss(x, None)[0])


def match_records(X_hat, X_true, tol=0.01):
    """Pair reconstructed and true records (Hungarian), then score the pairing.

    Returns (% of records within tol on every feature, median absolute error).
    """
    D = ((X_true[:, None, :] - X_hat[None, :, :]) ** 2).sum(-1)
    i, j = linear_sum_assignment(D)
    err = np.abs(X_true[i] - X_hat[j])
    return 100.0 * float((err.max(1) < tol).mean()), float(np.median(err))


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.model_selection import train_test_split
    from .data import load_ckd, preprocess
    from .rtsdelm import DELM

    X, y = load_ckd()
    a, b, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    Xtr, Xte, _ = preprocess(a, b)
    ytr, yte = ytr.to_numpy(), yte.to_numpy()

    # A heavily over-fitted model must leak more than a regularised one.
    overfit = DELM(hidden=(2048,), C=1e12, seed=0).fit(Xtr, ytr)
    regular = DELM(hidden=(128,), C=1e-1, seed=0).fit(Xtr, ytr)
    auc_o = membership_inference_auc(overfit, Xtr, ytr, Xte, yte)
    auc_r = membership_inference_auc(regular, Xtr, ytr, Xte, yte)
    assert auc_o > auc_r, f"overfit {auc_o:.3f} should leak more than regularised {auc_r:.3f}"

    # A random-guessing attacker sits at AUC 0.5 and advantage 0.
    rng = np.random.default_rng(0)
    assert abs(roc_auc_score(np.r_[np.ones(500), np.zeros(500)],
                             rng.random(1000)) - 0.5) < 0.05
    assert abs(attack_advantage(0.5)) < 1e-12

    # Label flipping inverts labels.
    assert (label_flip(ytr) == 1 - ytr).all()
    assert (label_flip(ytr, 0.5, seed=1) != ytr).sum() == len(ytr) // 2

    print(f"OK  membership inference: over-fitted model AUC {auc_o:.3f} "
          f"(advantage {attack_advantage(auc_o):+.3f})")
    print(f"    regularised model      AUC {auc_r:.3f} "
          f"(advantage {attack_advantage(auc_r):+.3f})")
    print("OK  random-guess attacker sits at AUC 0.5; label flipping verified")

    # The server rebuilds a small hospital's records from its upload
    # (same Glorot-uniform draw as fl.py, scaled down to run in a second).
    rng = np.random.default_rng(0)
    lim = np.sqrt(6.0 / (8 + 64))
    Xs = rng.normal(size=(10, 8))
    Ws, bs = rng.uniform(-lim, lim, (8, 64)), rng.uniform(-lim, lim, 64)
    Hs = np.maximum(Xs @ Ws + bs, 0)
    X_hat, res = invert_upload(Hs.T @ Hs, Hs.T @ Xs, Ws, bs, len(Xs))
    pct, med = match_records(X_hat, Xs)
    assert pct == 100.0, (pct, med, res)
    print(f"OK  upload inversion: 10 of 10 records rebuilt from H'H, H'X "
          f"(median error {med:.1e})")
