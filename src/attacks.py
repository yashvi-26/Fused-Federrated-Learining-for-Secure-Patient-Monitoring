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


def label_flip(y, fraction=1.0, seed=0):
    """Flip labels on a fraction of a client's data (data-poisoning attack)."""
    y = np.asarray(y).copy()
    if fraction >= 1.0:
        return 1 - y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), int(fraction * len(y)), replace=False)
    y[idx] = 1 - y[idx]
    return y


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
