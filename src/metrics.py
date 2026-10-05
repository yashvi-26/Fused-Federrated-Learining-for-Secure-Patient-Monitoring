"""Evaluation metrics, named as the paper names them."""
import numpy as np


def confusion(y_true, y_pred):
    """Return (tn, fp, fn, tp). Positive class = 1 = ckd = paper's 'Positive'."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return tn, fp, fn, tp


def all_metrics(y_true, y_pred):
    """Accuracy, miss rate, sensitivity, specificity, precision, F1 (percentages).

    'Miss rate' in the paper is 1 - accuracy (it is reported as the exact
    complement of accuracy in Table 4: 98.21 / 1.79 and 95.83 / 4.17), NOT the
    false-negative rate that the name usually denotes. We report both so the
    distinction is explicit rather than silently assumed.
    """
    tn, fp, fn, tp = confusion(y_true, y_pred)
    n = tn + fp + fn + tp
    acc = (tp + tn) / n if n else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    return {
        "accuracy": 100 * acc,
        "miss_rate": 100 * (1 - acc),          # paper's definition
        "fnr": 100 * (1 - sens),               # literal false-negative rate
        "sensitivity": 100 * sens,
        "specificity": 100 * spec,
        "precision": 100 * prec,
        "f1": 100 * f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n": n,
    }


if __name__ == "__main__":
    # Paper Table 2 (training): 105/1 negative, 4/170 positive -> 98.21% / 1.79%
    yt = np.array([0] * 106 + [1] * 174)
    yp = np.array([0] * 105 + [1] * 1 + [0] * 4 + [1] * 170)
    m = all_metrics(yt, yp)
    assert round(m["accuracy"], 2) == 98.21, m["accuracy"]
    assert round(m["miss_rate"], 2) == 1.79, m["miss_rate"]

    # Paper Table 3 (validation): 44/0 negative, 5/71 positive -> 95.83% / 4.17%
    yt = np.array([0] * 44 + [1] * 76)
    yp = np.array([0] * 44 + [0] * 5 + [1] * 71)
    m = all_metrics(yt, yp)
    assert round(m["accuracy"], 2) == 95.83, m["accuracy"]
    assert round(m["miss_rate"], 2) == 4.17, m["miss_rate"]
    assert round(m["precision"], 2) == 100.0, m["precision"]

    print("OK  metrics reproduce the paper's Table 2 / Table 3 / Table 4 arithmetic")
    print(f"    Table 3 check -> acc {m['accuracy']:.2f}%  miss {m['miss_rate']:.2f}%"
          f"  sens {m['sensitivity']:.2f}%  spec {m['specificity']:.2f}%")
