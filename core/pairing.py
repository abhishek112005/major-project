"""Simulated pairing of NHANES people with APTOS retinal images (BUILD_PLAN 3.6).

No public dataset has the same patients with clinical labels AND retinal images, so pairing is SIMULATED.
Pairs are formed only WITHIN a split (train people with train images, ...), so nothing leaks across splits.
With `dm_conditioned` pairing, any image benefit for DM is an ARTIFACT of the simulation.
"""
import numpy as np


def _pick(rng, pool):
    return int(rng.choice(pool))


def pair_split(dm, grades, mode, rng, p_pos_abnormal=0.7, p_neg_normal=0.9):
    """Choose one image index (into `grades`) for each person.

    dm: array of DM labels (1/0/NaN) for the people in ONE split.
    grades: DR grades of the images available in the SAME split.
    mode: 'dm_conditioned' or 'random'.
    """
    grades = np.asarray(grades)
    normal, abnormal, anyimg = np.where(grades == 0)[0], np.where(grades >= 1)[0], np.arange(len(grades))
    out = np.empty(len(dm), dtype=int)
    for i, d in enumerate(dm):
        if mode == "random" or d != d:  # random pairing, or DM label missing -> uniform over all images
            out[i] = _pick(rng, anyimg)
        elif d == 1:  # diabetic: abnormal image with p=0.7, else normal
            use_abn = rng.random() < p_pos_abnormal
            out[i] = _pick(rng, abnormal if use_abn else normal)
        else:  # not diabetic: normal image with p=0.9, else abnormal
            use_norm = rng.random() < p_neg_normal
            out[i] = _pick(rng, normal if use_norm else abnormal)
    return out


def build_pairs(people_split, people_dm, img_split, img_grades, mode, seed=42, **kw):
    """Return (n_people,) array of GLOBAL image indices, pairing inside each split."""
    rng = np.random.default_rng(seed)
    people_split, img_split = np.asarray(people_split), np.asarray(img_split)
    out = np.full(len(people_split), -1, dtype=int)
    for s in ("train", "val", "test"):
        pi, ii = np.where(people_split == s)[0], np.where(img_split == s)[0]
        local = pair_split(np.asarray(people_dm)[pi], np.asarray(img_grades)[ii], mode, rng, **kw)
        out[pi] = ii[local]
    return out
