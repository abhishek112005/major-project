"""XGBoost helpers shared by the NHANES and Kaggle tabular scripts."""
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold


def make_xgb(n_neg, n_pos, monotone, seed=42, n_estimators=600, early_stopping=True):
    """XGBoost with class weighting and monotone-increasing constraints."""
    return xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / max(n_pos, 1), monotone_constraints=tuple(monotone),
        eval_metric="auc", early_stopping_rounds=30 if early_stopping else None,
        random_state=seed, n_jobs=-1)


def fit_with_early_stopping(Xtr, ytr, Xva, yva, monotone, seed=42):
    m = make_xgb((ytr == 0).sum(), (ytr == 1).sum(), monotone, seed)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def oof_for_all(X_train, y_train, monotone, n_rounds, seed=42, n_splits=5):
    """Out-of-fold margins for ALL train rows (5-fold, stratified).

    X_train: all train rows; y_train: labels with NaN for missing. Labelled rows get the margin from
    the fold model that did not see them. Rows with a missing label were never in any fold, so they
    get the average margin of the 5 fold models. Returns margins (n_train,).
    """
    has = ~np.isnan(y_train)
    out = np.zeros(len(y_train))
    avg_missing = np.zeros(len(y_train))
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    lab_idx = np.where(has)[0]
    for tr, te in skf.split(lab_idx, y_train[lab_idx]):
        tr_i, te_i = lab_idx[tr], lab_idx[te]
        yt = y_train[tr_i]
        m = make_xgb((yt == 0).sum(), (yt == 1).sum(), monotone, seed, n_estimators=n_rounds, early_stopping=False)
        m.fit(X_train[tr_i], yt, verbose=False)
        out[te_i] = m.predict(X_train[te_i], output_margin=True)
        avg_missing += m.predict(X_train, output_margin=True) / n_splits
    out[~has] = avg_missing[~has]
    return out
