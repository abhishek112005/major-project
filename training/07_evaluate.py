"""Phase 5 evaluation. Part 1: per-run test metrics from results/preds/*.npz."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.metrics import evaluate_variants, calibration_variants, reliability_curve  # noqa: E402

RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
DISEASES = ["CVD", "DM", "CKD"]  # node order everywhere


def load_run(path):
    pairing, variant, seed = path.stem.split("__")
    d = np.load(path)
    return pairing, variant, int(seed.replace("seed", "")), d


def per_seed_table():
    rows = []
    for path in sorted(PREDS.glob("*.npz")):
        pairing, variant, seed, d = load_run(path)
        for k, disease in enumerate(DISEASES):
            vm = ~np.isnan(d["val_y"][:, k])
            tm = ~np.isnan(d["test_y"][:, k])
            res = evaluate_variants(d["val_y"][vm, k], d["val_logits"][vm, k],
                                    d["test_y"][tm, k], d["test_logits"][tm, k])
            for r in res:
                rows.append({"pairing": pairing, "variant": variant, "seed": seed,
                             "disease": disease, "n_test": int(tm.sum()), **r})
    return pd.DataFrame(rows)



PAIRS = [("V1_mlp", "V0a_clinical_only"), ("V5_gnn_pathway", "V1_mlp"),
         ("V2_gnn_self", "V1_mlp"), ("V5_gnn_pathway", "V2_gnn_self"),
         ("V5_gnn_pathway", "V3_gnn_random"), ("V5_gnn_pathway", "V4_gnn_full")]
SEEDS = [42, 43, 44, 45, 46]
PAIRINGS = ["dm_conditioned", "random"]
N_BOOT = 1000


def fast_auc(y, s):
    r = rankdata(s)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ablation_table(df):
    cols = ["auroc", "auprc", "brier", "ece"]
    out = df.groupby(["pairing", "variant", "disease", "calibration"])[cols].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def load_all():
    runs = {}
    for path in sorted(PREDS.glob("*.npz")):
        pairing, variant, seed, d = load_run(path)
        runs[(pairing, variant, seed)] = (d["test_y"], d["test_logits"])
    ref = {p: runs[(p, "V1_mlp", 42)][0] for p in PAIRINGS}
    for (p, v, s), (yy, _) in runs.items():
        assert np.array_equal(yy, ref[p], equal_nan=True), f"test labels differ: {p} {v} {s}"
    return runs


def comparisons(runs):
    rng = np.random.default_rng(0)
    rows = []
    for pairing in PAIRINGS:
        y_all = runs[(pairing, "V1_mlp", 42)][0]
        for k, disease in enumerate(DISEASES):
            m = ~np.isnan(y_all[:, k])
            y = y_all[m, k].astype(int)
            idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
            for a, b in PAIRS:
                sa = [runs[(pairing, a, s)][1][m, k] for s in SEEDS]
                sb = [runs[(pairing, b, s)][1][m, k] for s in SEEDS]
                point = float(np.mean([fast_auc(y, x) - fast_auc(y, z) for x, z in zip(sa, sb)]))
                boot = np.empty(N_BOOT)
                for i in range(N_BOOT):
                    ii = idx[i]
                    yi = y[ii]
                    boot[i] = np.mean([fast_auc(yi, x[ii]) - fast_auc(yi, z[ii])
                                       for x, z in zip(sa, sb)])
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({"pairing": pairing, "disease": disease, "A": a, "B": b,
                             "auroc_diff_A_minus_B": point, "ci_low": float(lo), "ci_high": float(hi),
                             "ci_excludes_zero": bool(lo > 0 or hi < 0), "n_test": int(m.sum())})
    return pd.DataFrame(rows)




def calibration_plots(pairing="dm_conditioned", variant="V5_gnn_pathway", seed=42):
    d = np.load(PREDS / f"{pairing}__{variant}__seed{seed}.npz")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for k, disease in enumerate(DISEASES):
        vm = ~np.isnan(d["val_y"][:, k])
        tm = ~np.isnan(d["test_y"][:, k])
        fns, _ = calibration_variants(d["val_y"][vm, k].astype(int), d["val_logits"][vm, k])
        ax = axes[k]
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for name in ["uncalibrated", "temperature_bias"]:
            rc = reliability_curve(d["test_y"][tm, k], fns[name](d["test_logits"][tm, k]))
            ax.plot(rc[:, 0], rc[:, 1], "o-", label=name)
        ax.set_title(disease)
        ax.set_xlabel("predicted risk")
        ax.set_ylabel("observed frequency")
        ax.legend(fontsize=8)
    fig.suptitle(f"Test reliability: {variant}, {pairing}, seed {seed}")
    fig.tight_layout()
    out = RESULTS / f"calibration_{pairing}_{variant}_seed{seed}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out.name


def main():
    df = per_seed_table()
    df.to_csv(RESULTS / "eval_per_seed.csv", index=False)
    print("per-seed rows:", len(df))
    ablation_table(df).to_csv(RESULTS / "ablation_table.csv", index=False)
    print("wrote ablation_table.csv")
    comparisons(load_all()).to_csv(RESULTS / "comparisons.csv", index=False)
    print("wrote comparisons.csv")


    for v in ["V5_gnn_pathway", "V1_mlp"]:
        print("wrote", calibration_plots(variant=v))

if __name__ == "__main__":
    main()