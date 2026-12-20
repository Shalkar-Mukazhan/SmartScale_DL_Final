"""Bootstrap confidence intervals for macro-F1 differences.

Bootstrap idea: the test photos are a sample. We imitate drawing new samples by
resampling the photos WITH replacement many times (default 10,000), recompute
the statistic each time and take the 2.5th and 97.5th percentiles of the
resulting values as a 95 % percentile confidence interval.

What the intervals measure: uncertainty caused by WHICH images happen to be in
the evaluation set (sampling variability of the test/validation images), for
fixed trained models. They do NOT include training randomness beyond the three
seeds that are averaged, and they do not generalise beyond the photographed
objects and conditions (the cluster bootstrap is a partial check of that).

Predictions are given as dicts {seed: array of predicted class ids}, all aligned
to the same image order as y_true.
"""
from __future__ import annotations

import numpy as np

from src.metrics import fast_macro_f1


def percentile_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    alpha = (1 - level) / 2
    return float(np.percentile(values, 100 * alpha)), float(np.percentile(values, 100 * (1 - alpha)))


def _mean_f1_over_seeds(y_true, preds: dict, idx) -> float:
    return float(np.mean([fast_macro_f1(y_true[idx], p[idx]) for p in preds.values()]))


def _summary(observed: float, samples: np.ndarray, level: float, extra: dict) -> dict:
    lo, hi = percentile_ci(samples, level)
    return {"observed": observed, "ci_low": lo, "ci_high": hi, "level": level,
            "n_iterations": len(samples), "bootstrap_mean": float(samples.mean()), **extra}


def paired_bootstrap_difference(y_true, preds_a: dict, preds_b: dict, n_iter: int = 10_000,
                                seed: int = 2026, level: float = 0.95) -> dict:
    """Primary comparison: macro-F1(B) - macro-F1(A) on the SAME images.

    In every iteration one set of resampled image indices is used for both models
    and all seeds; the difference is computed per seed (seed s of B vs seed s of A)
    and then averaged over seeds. Per-seed observed differences are also returned.
    """
    y_true = np.asarray(y_true)
    seeds = sorted(preds_a)
    assert seeds == sorted(preds_b), "both models need predictions for the same seeds"
    a = {s: np.asarray(preds_a[s]) for s in seeds}
    b = {s: np.asarray(preds_b[s]) for s in seeds}
    n = len(y_true)
    full = np.arange(n)

    def diff(idx):
        return np.mean([fast_macro_f1(y_true[idx], b[s][idx]) - fast_macro_f1(y_true[idx], a[s][idx])
                        for s in seeds])

    rng = np.random.default_rng(seed)
    samples = np.array([diff(rng.integers(0, n, n)) for _ in range(n_iter)])
    per_seed = {s: fast_macro_f1(y_true, b[s]) - fast_macro_f1(y_true, a[s]) for s in seeds}
    return _summary(float(diff(full)), samples, level, {"per_seed_observed": per_seed})


def domain_drop_bootstrap(val_true, val_preds: dict, test_true, test_preds: dict,
                          n_iter: int = 10_000, seed: int = 2026, level: float = 0.95) -> dict:
    """Domain drop = macro-F1(validation) - macro-F1(smartphone test), averaged over seeds.

    Validation and test are different image sets, so they are resampled
    INDEPENDENTLY in each iteration (same indices for all seeds within a set).
    """
    val_true, test_true = np.asarray(val_true), np.asarray(test_true)
    val_preds = {s: np.asarray(p) for s, p in val_preds.items()}
    test_preds = {s: np.asarray(p) for s, p in test_preds.items()}
    nv, nt = len(val_true), len(test_true)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_iter)
    for i in range(n_iter):
        iv, it = rng.integers(0, nv, nv), rng.integers(0, nt, nt)
        samples[i] = _mean_f1_over_seeds(val_true, val_preds, iv) - _mean_f1_over_seeds(test_true, test_preds, it)
    observed = (_mean_f1_over_seeds(val_true, val_preds, np.arange(nv))
                - _mean_f1_over_seeds(test_true, test_preds, np.arange(nt)))
    per_seed = {s: fast_macro_f1(val_true, val_preds[s]) - fast_macro_f1(test_true, test_preds[s])
                for s in val_preds}
    return _summary(observed, samples, level, {"per_seed_observed": per_seed})


def cluster_bootstrap_difference(y_true, preds_a: dict, preds_b: dict, clusters,
                                 n_iter: int = 10_000, seed: int = 2026, level: float = 0.95) -> dict:
    """Supplementary: like the paired bootstrap, but resamples physical objects (object_id).

    Photos of the same physical apple are not independent; drawing whole objects
    with replacement (and keeping all their photos) gives a wider, more honest
    interval when there are few objects per class.
    """
    y_true, clusters = np.asarray(y_true), np.asarray(clusters)
    seeds = sorted(preds_a)
    a = {s: np.asarray(preds_a[s]) for s in seeds}
    b = {s: np.asarray(preds_b[s]) for s in seeds}
    unique = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in unique]   # image indices of each object

    def diff(idx):
        return np.mean([fast_macro_f1(y_true[idx], b[s][idx]) - fast_macro_f1(y_true[idx], a[s][idx])
                        for s in seeds])

    rng = np.random.default_rng(seed)
    samples = np.empty(n_iter)
    for i in range(n_iter):
        chosen = rng.integers(0, len(unique), len(unique))
        samples[i] = diff(np.concatenate([members[c] for c in chosen]))
    return _summary(float(diff(np.arange(len(y_true)))), samples, level,
                    {"n_clusters": int(len(unique))})


def condition_difference_bootstrap(frames: dict, condition_b: str, condition_a: str = "A",
                                   n_iter: int = 10_000, seed: int = 2026, level: float = 0.95) -> dict:
    """Supplementary condition comparison, e.g. macro-F1(B) - macro-F1(A), resampling OBJECTS.

    frames: {seed: DataFrame with columns object_id, condition, true_id, predicted_id}
    (same photos for every seed). In each iteration the same physical objects are drawn
    with replacement for all seeds; all photos of a drawn object are kept together, so
    the matched A/B/C/D photos of one apple stay paired. The difference is averaged
    over seeds. Descriptive only - not a causal claim.
    """
    seeds = sorted(frames)
    base = frames[seeds[0]]
    objects = np.array(sorted(base.object_id.unique()))
    # positions of each object's photos in condition a and b (identical row order for all seeds)
    rows_a = {o: np.flatnonzero((base.object_id == o).to_numpy() & (base.condition == condition_a).to_numpy())
              for o in objects}
    rows_b = {o: np.flatnonzero((base.object_id == o).to_numpy() & (base.condition == condition_b).to_numpy())
              for o in objects}
    data = {s: (frames[s].true_id.to_numpy(), frames[s].predicted_id.to_numpy()) for s in seeds}

    def diff(chosen) -> float:
        ia = np.concatenate([rows_a[o] for o in chosen])
        ib = np.concatenate([rows_b[o] for o in chosen])
        return float(np.mean([fast_macro_f1(y[ib], p[ib]) - fast_macro_f1(y[ia], p[ia])
                              for y, p in data.values()]))

    rng = np.random.default_rng(seed)
    samples = np.array([diff(objects[rng.integers(0, len(objects), len(objects))])
                        for _ in range(n_iter)])
    return _summary(diff(objects), samples, level, {"n_objects": int(len(objects)),
                                                    "comparison": f"{condition_b} - {condition_a}"})
