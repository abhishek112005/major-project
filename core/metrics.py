"""Metrics and calibration: AUROC, AUPRC, Brier, ECE, Hosmer-Lemeshow, temperature scaling."""
import numpy as np
from scipy.stats import chi2
from scipy.optimize import minimize
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             roc_auc_score)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_id = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bin_id == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def hosmer_lemeshow(y, p, groups=10):
    """Hosmer-Lemeshow chi2 over deciles of predicted risk. Returns (stat, p_value); dof = groups-2."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    stat = 0.0
    for idx in np.array_split(order, groups):
        n = len(idx)
        if n == 0:
            continue
        obs, exp = y[idx].sum(), p[idx].sum()
        pbar = exp / n
        denom = n * pbar * (1 - pbar)
        if denom > 1e-12:
            stat += (obs - exp) ** 2 / denom
    return float(stat), float(chi2.sf(stat, groups - 2))


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1."""
    y, p = np.asarray(y), np.asarray(p)
    best_t, best_j = 0.5, -1.0
    for t in np.unique(p):
        pred = p >= t
        tp, fn = ((pred) & (y == 1)).sum(), ((~pred) & (y == 1)).sum()
        tn, fp = ((~pred) & (y == 0)).sum(), ((pred) & (y == 0)).sum()
        j = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def classification_metrics(y, p, threshold=0.5):
    """Sensitivity, specificity, F1 at a given threshold."""
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= threshold
    tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
    tn, fp = (~pred & (y == 0)).sum(), (pred & (y == 0)).sum()
    return {"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "f1": float(f1_score(y, pred, zero_division=0)), "threshold": float(threshold)}


def all_metrics(y, p, threshold=None):
    """Full per-disease metric dict from probabilities. Threshold defaults to 0.5."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    hl_stat, hl_p = hosmer_lemeshow(y, p)
    out = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "ece": ece(y, p), "hl_stat": hl_stat, "hl_p": hl_p}
    out.update(classification_metrics(y, p, 0.5 if threshold is None else threshold))
    return out


def fit_temperature(y, logits):
    """Fit one scalar T>0 minimising NLL on validation logits (L-BFGS-B on log T)."""
    y, z = np.asarray(y, float), np.asarray(logits, float)

    def nll(logT):
        p = np.clip(sigmoid(z / np.exp(logT)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    res = minimize(lambda v: nll(v[0]), x0=[0.0], method="L-BFGS-B", bounds=[(-3, 3)])
    return float(np.exp(res.x[0]))


def apply_temperature(logits, T):
    return sigmoid(np.asarray(logits, float) / T)


def fit_temperature_bias(y, logits):
    """Platt-style: fit scalars T>0 and b so p = sigmoid(z / T + b) minimises NLL.

    The bias b absorbs the prior shift caused by class-weighted training (scale_pos_weight / omega_k),
    which temperature alone cannot correct. Fit on LABELLED validation samples only (caller filters NaN).
    """
    y, z = np.asarray(y, float), np.asarray(logits, float)

    def nll(v):
        p = np.clip(sigmoid(z / np.exp(v[0]) + v[1]), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    res = minimize(nll, x0=[0.0, 0.0], method="L-BFGS-B", bounds=[(-3, 3), (-10, 10)])
    return float(np.exp(res.x[0])), float(res.x[1])


def apply_temperature_bias(logits, T, b):
    return sigmoid(np.asarray(logits, float) / T + b)


def calibration_variants(y_val, z_val):
    """Three calibration variants from labelled validation logits.

    Returns {name: function(logits) -> probabilities} plus the fitted parameters.
    """
    T = fit_temperature(y_val, z_val)
    Tb, b = fit_temperature_bias(y_val, z_val)
    fns = {"uncalibrated": lambda z: sigmoid(np.asarray(z, float)),
           "temperature": lambda z: apply_temperature(z, T),
           "temperature_bias": lambda z: apply_temperature_bias(z, Tb, b)}
    return fns, {"T": T, "T_platt": Tb, "b_platt": b}


def reliability_curve(y, p, n_bins=10):
    """(mean predicted, observed frequency, count) per non-empty equal-width bin."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_id = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = [(p[bin_id == b].mean(), y[bin_id == b].mean(), int((bin_id == b).sum()))
            for b in range(n_bins) if (bin_id == b).any()]
    return np.array(rows)


def evaluate_variants(y_val, z_val, y_test, z_test):
    """Test metrics for the three calibration variants (uncalibrated, temperature, temperature+bias).

    Calibration and the Youden threshold are fit on LABELLED validation samples only (y_val has no NaN).
    Returns a list of dicts, one per variant, each with the fitted parameters.
    """
    y_val, y_test = np.asarray(y_val).astype(int), np.asarray(y_test).astype(int)
    fns, params = calibration_variants(y_val, z_val)
    rows = []
    for name, fn in fns.items():
        thr = youden_threshold(y_val, fn(z_val))
        rows.append({"calibration": name, **params, **all_metrics(y_test, fn(z_test), thr)})
    return rows
