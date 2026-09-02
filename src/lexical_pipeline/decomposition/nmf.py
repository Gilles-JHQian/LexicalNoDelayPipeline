"""NMF factorization math (dataset-agnostic).

Canonical copies of the NMF helpers that had drifted (docstring/comment/source-
whitespace only) into several ``decomposition/*.py`` scripts. Numerical behavior is
identical to every one of those originals.

Two layers live here:

* the classical single-fit helpers (``run_nmf`` and the pre-processing utilities),
  used by the per-phase ``nmf_decomposition*`` drivers, and
* a multi-start / model-selection layer (``run_nmf_multistart``,
  ``nmf_model_selection``) plus component-naming and leave-one-group-out helpers,
  added for the concat-phase pipeline. These return raw numpy plus a diagnostics
  dict and do no I/O; drivers own loading and saving.
"""
import itertools
import logging
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score

logger = logging.getLogger(__name__)


def normalize_channels(V):
    """Z-score normalize each channel across time."""
    ch_mean = np.nanmean(V, axis=1, keepdims=True)
    ch_std = np.nanstd(V, axis=1, keepdims=True)
    ch_std[ch_std < 1e-10] = 1.0
    V_norm = (V - ch_mean) / ch_std
    return V_norm, ch_mean.ravel(), ch_std.ravel()


def truncate_negatives(V, report=True):
    """Truncate negative values to 0 for standard NMF."""
    n_neg = np.sum(V < 0)
    n_total = V.size
    if report:
        logger.info(f"Truncating {n_neg} negative values "
                     f"({n_neg/n_total*100:.2f}% of {n_total} total)")
    return np.clip(V, 0, None), 0.0


def shift_to_nonneg(V, percentile=5, report=True):
    """Shift matrix so that the given percentile becomes 0.

    V_shifted = V - pct_value  (then clip residual negatives to 0)
    """
    clean = V[~np.isnan(V)]
    pct_val = np.percentile(clean, percentile)
    if report:
        logger.info(f"Shift-NMF: {percentile}th percentile = {pct_val:.6f}")
        logger.info(f"  Shifting entire matrix by -{pct_val:.6f}")
    V_shifted = V - pct_val
    n_still_neg = np.sum(V_shifted < 0)
    if report:
        logger.info(f"  Residual negatives after shift: {n_still_neg} "
                     f"({n_still_neg/V.size*100:.2f}%)")
    V_shifted = np.clip(V_shifted, 0, None)
    return V_shifted, pct_val


def split_sign_expand(V, block_slices=None):
    """Split each block into non-negative positive and negative halves.

    ``[..., b, ...] -> [..., clip(b, 0), clip(-b, 0), ...]``, so a mixed-sign
    matrix becomes non-negative WITHOUT discarding anything. Standard NMF then
    runs on the result and a component can describe a below-baseline deflection
    through its ``<block>_neg`` columns.

    The third option beside the other two negative-handling helpers here, and
    the only one that is information-preserving:

    * :func:`truncate_negatives` throws the negative half away.
    * :func:`shift_to_nonneg` adds a matrix-wide constant, which moves every
      row by the same amount regardless of its own baseline and turns "at
      baseline" into a positive quantity components must then explain.
    * this one keeps both halves; the cost is that the feature axis doubles and
      a component has to be read across two column groups per block.

    Because the positive and negative parts partition the entries of ``V``,
    ``||split(V)||_F == ||V||_F`` exactly (row-wise too). So a row-L2
    normalization applied AFTER this sees the row's full signed energy, whereas
    the same normalization after :func:`truncate_negatives` renormalizes
    whatever survived rectification -- which is what inflates a
    suppression-dominant row's residual noise to unit length. Run
    :func:`positive_energy_fraction` on the input to see how many rows that
    distinction matters for.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
        Mixed-sign matrix.
    block_slices : dict[str, slice] | None
        Column blocks of a concatenated design. ``None`` treats the whole matrix
        as one block named ``"all"``.

    Returns
    -------
    V_split : np.ndarray, shape (n_samples, 2 * n_features)
        Non-negative. Each block's two halves stay ADJACENT (``b1_pos, b1_neg,
        b2_pos, b2_neg, ...``) rather than being grouped into one positive and
        one negative super-block, so per-block ``H`` slicing and block-energy
        accounting keep working unchanged.
    split_slices : dict[str, slice]
        ``<name>_pos`` / ``<name>_neg`` per input block, in input block order.
    info : dict
        ``positive_energy_share`` / ``negative_energy_share`` per input block
        (fractions of that block's squared Frobenius norm), plus
        ``n_features_in``, ``n_features_out``, and ``block_order``.

    Notes
    -----
    NaN is passed through to BOTH halves, exactly as :func:`truncate_negatives`
    leaves it in place -- neither helper is a missing-data strategy. A caller
    with NaNs must resolve them first (the drivers ``np.nan_to_num`` before any
    of this), or the same missing cell will be counted twice.
    """
    arr = np.asarray(V, dtype=float)
    n_features = arr.shape[1]
    if block_slices is None:
        block_slices = {"all": slice(0, n_features)}

    order = list(block_slices)
    split_slices = {}
    chunks = []
    shares = {}
    cursor = 0
    for name in order:
        block = arr[:, block_slices[name]]
        width = block.shape[1]
        chunks.append(np.clip(block, 0.0, None))
        split_slices[f"{name}_pos"] = slice(cursor, cursor + width)
        cursor += width
        chunks.append(np.clip(-block, 0.0, None))
        split_slices[f"{name}_neg"] = slice(cursor, cursor + width)
        cursor += width

        total = float(np.nansum(np.square(block)))
        pos = float(np.nansum(np.square(np.clip(block, 0.0, None))))
        share = pos / total if total > np.finfo(float).tiny else np.nan
        shares[name] = share

    V_split = np.concatenate(chunks, axis=1)
    info = {
        "positive_energy_share": shares,
        "negative_energy_share": {k: (1.0 - v if np.isfinite(v) else np.nan)
                                  for k, v in shares.items()},
        "n_features_in": n_features,
        "n_features_out": V_split.shape[1],
        "block_order": order,
    }
    logger.info(
        "split_sign_expand: %d -> %d features over %d block(s); "
        "negative energy share %s",
        n_features, V_split.shape[1], len(order),
        {k: round(1.0 - v, 4) if np.isfinite(v) else None
         for k, v in shares.items()},
    )
    return V_split, split_slices, info


def l2_normalize_rows(V, drop_zero=True):
    """L2-normalize each row so clustering keys on temporal shape, not amplitude.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
    drop_zero : bool
        Drop rows whose norm is <= machine epsilon. Such a row carries no shape
        at all, and dividing it by its own (tiny) norm would inflate residual
        noise to unit length and give it full weight in the NMF objective.

    Returns
    -------
    X : np.ndarray, shape (n_kept, n_features)
    keep : np.ndarray of bool, shape (n_samples,)
        Row mask; apply it to any parallel metadata array.
    """
    arr = np.asarray(V, dtype=float)
    norms = np.linalg.norm(arr, axis=1)
    if drop_zero:
        keep = norms > np.finfo(float).eps
    else:
        keep = np.ones(arr.shape[0], dtype=bool)
        norms = np.where(norms > np.finfo(float).eps, norms, 1.0)
    n_dropped = int((~keep).sum())
    if n_dropped:
        logger.info(f"l2_normalize_rows: dropped {n_dropped} zero-norm rows")
    return arr[keep] / norms[keep, None], keep


def positive_energy_fraction(V):
    """Per-row ``||clip(V, 0)|| / ||V||`` -- how much energy survives rectification.

    A row well below 0.5 is suppression-dominant: rectification shrinks its norm,
    and the subsequent row-L2 then amplifies whatever positive noise remains. Such
    rows are clustered on noise, so report the distribution rather than assuming
    rectification is harmless.
    """
    arr = np.asarray(V, dtype=float)
    total = np.linalg.norm(arr, axis=1)
    positive = np.linalg.norm(np.clip(arr, 0.0, None), axis=1)
    return np.divide(positive, total, out=np.zeros_like(total),
                     where=total > np.finfo(float).eps)


def run_nmf(V, k, max_iter=1000, random_state=42, init='nndsvda', *,
            solver='mu', tol=1e-4):
    """Run NMF on matrix V.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
        Non-negative input matrix.
    k : int
        Number of components.
    solver : {'mu', 'cd'}
        Keyword-only. ``'mu'`` (multiplicative update) is the historical default
        and is what every per-phase driver uses; ``'cd'`` (coordinate descent) is
        used by the concat-phase multi-start path.
    tol : float
        Keyword-only. sklearn's own default is already 1e-4, so the default here
        is a no-op -- it exists so callers can tighten or loosen it explicitly.

    Returns
    -------
    W : np.ndarray, shape (n_samples, k)
    H : np.ndarray, shape (k, n_features)
    model : NMF instance
    """
    model = NMF(
        n_components=k,
        init=init,
        max_iter=max_iter,
        random_state=random_state,
        solver=solver,
        tol=tol,
        beta_loss='frobenius',  # the only loss 'cd' accepts
    )
    W = model.fit_transform(V)
    H = model.components_
    return W, H, model


def normalize_nmf_factors(W, H):
    """Unit-normalize H rows and transfer their scale into W.

    Without this, ``argmax(W)`` is not a meaningful assignment: a component whose
    H row happens to have a large norm attracts the argmax regardless of how much
    of the row it actually explains. ``W @ H`` is unchanged.
    """
    W = np.asarray(W, dtype=float)
    H = np.asarray(H, dtype=float)
    scales = np.linalg.norm(H, axis=1)
    if np.any(scales <= 0):
        raise ValueError("Every NMF component must have non-zero norm")
    return W * scales[None, :], H / scales[:, None]


def run_nmf_multistart(V, k, *, n_init=20, random_state=42, init='nndsvdar',
                       solver='cd', tol=1e-4, max_iter=5000):
    """Fit NMF from ``n_init`` seeds and keep the lowest-reconstruction-error fit.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
        Non-negative input matrix.
    k : int
    n_init : int
        Number of seeds, drawn from ``np.random.default_rng(random_state)``.

    Returns
    -------
    W : np.ndarray, shape (n_samples, k)
        Factor-normalized (see :func:`normalize_nmf_factors`).
    H : np.ndarray, shape (k, n_features)
    info : dict
        ``error`` (best), ``errors`` (all seeds), ``error_spread`` (max - min),
        ``seeds``, ``n_iter``, ``converged_runs``, ``labels_per_seed``.

    Notes
    -----
    ``error_spread`` is a diagnostic worth reading before trusting any
    seed-based stability metric. ``init='nndsvdar'`` is a deterministic SVD
    initialization whose only random part is a small fill of the entries NNDSVD
    sets to zero, and ``solver='cd'`` is deterministic given its initialization.
    If the spread is ~0 the seeds all found the same solution, so
    ``stability_ari`` will read ~1.0 at every k and carries no information about
    whether k is supported by the data.
    """
    rng = np.random.default_rng(random_state)
    seeds = rng.integers(0, np.iinfo(np.int32).max, size=n_init)

    fits = []
    for seed in seeds:
        model = NMF(
            n_components=k,
            init=init,
            solver=solver,
            random_state=int(seed),
            max_iter=max_iter,
            tol=tol,
            beta_loss='frobenius',
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            W_seed = model.fit_transform(V)
        W_norm, H_norm = normalize_nmf_factors(W_seed, model.components_)
        fits.append({
            "W": W_norm,
            "H": H_norm,
            "labels": W_norm.argmax(axis=1),
            "error": float(model.reconstruction_err_),
            "n_iter": int(model.n_iter_),
            "converged": bool(model.n_iter_ < max_iter),
            "model": model,
        })

    best = min(fits, key=lambda fit: fit["error"])
    errors = np.array([fit["error"] for fit in fits], dtype=float)
    info = {
        "error": best["error"],
        "errors": errors,
        "error_spread": float(errors.max() - errors.min()),
        "seeds": np.asarray(seeds),
        "n_iter": best["n_iter"],
        "converged_runs": int(sum(fit["converged"] for fit in fits)),
        "labels_per_seed": [fit["labels"] for fit in fits],
        # Fitted estimator of the winning seed. Its ``components_`` is the
        # *un*-normalized H; ``transform()`` on it projects new rows onto that
        # fixed basis, which is what the leave-one-group-out path needs.
        "model": best["model"],
    }
    return best["W"], best["H"], info


def nmf_bootstrap_stability(V, k, *, n_boot=100, subsample=0.8,
                            random_state=42, **multistart_kwargs):
    """Co-assignment stability of a k-component solution under row resampling.

    Resamples rows (electrodes) without replacement, refits, and measures how
    often pairs of rows that co-occur in two different subsamples land in the
    same component.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
    k : int
    n_boot : int
        Number of subsamples.
    subsample : float
        Fraction of rows kept per subsample.

    Returns
    -------
    dict with ``mean_ari`` (mean pairwise ARI over the overlap of subsample
    pairs), ``consensus`` (n_samples x n_samples co-assignment frequency),
    ``pac`` (proportion of ambiguous clustering: fraction of consensus entries
    strictly between 0.1 and 0.9 -- lower is a cleaner k), and ``n_boot``.

    Notes
    -----
    Prefer this over the seed-based ``stability_ari`` from
    :func:`nmf_model_selection`. With ``init='nndsvdar'`` and ``solver='cd'``
    the fit is essentially deterministic given the data, so varying only the
    seed measures optimizer noise, not whether k is supported. Resampling the
    *data* is what tests the latter.
    """
    V = np.asarray(V, dtype=float)
    n = V.shape[0]
    n_keep = max(k, int(round(subsample * n)))
    rng = np.random.default_rng(random_state)

    co_assign = np.zeros((n, n), dtype=float)
    co_occur = np.zeros((n, n), dtype=float)
    label_sets = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n_keep, replace=False)
        W, _, _ = run_nmf_multistart(V[idx], k, **multistart_kwargs)
        labels = W.argmax(axis=1)
        label_sets.append((idx, labels))
        same = labels[:, None] == labels[None, :]
        co_assign[np.ix_(idx, idx)] += same
        co_occur[np.ix_(idx, idx)] += 1.0

    consensus = np.divide(co_assign, co_occur,
                          out=np.zeros_like(co_assign), where=co_occur > 0)

    aris = []
    for (idx_a, lab_a), (idx_b, lab_b) in itertools.combinations(label_sets, 2):
        shared = np.intersect1d(idx_a, idx_b, assume_unique=True)
        if len(shared) < 2:
            continue
        pos_a = {row: i for i, row in enumerate(idx_a)}
        pos_b = {row: i for i, row in enumerate(idx_b)}
        aris.append(adjusted_rand_score(
            [lab_a[pos_a[r]] for r in shared],
            [lab_b[pos_b[r]] for r in shared],
        ))

    off_diag = ~np.eye(n, dtype=bool)
    scored = consensus[off_diag & (co_occur > 0)]
    pac = float(np.mean((scored > 0.1) & (scored < 0.9))) if scored.size else np.nan

    return {
        "mean_ari": float(np.mean(aris)) if aris else np.nan,
        "consensus": consensus,
        "pac": pac,
        "n_boot": n_boot,
    }


def nmf_model_selection(V, k_values, *, n_boot=0, subsample=0.8,
                        **multistart_kwargs):
    """Sweep k, returning the best fit per k plus per-k selection metrics.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
    k_values : iterable of int
    n_boot : int
        If > 0, also run :func:`nmf_bootstrap_stability` per k (k > 1) and add
        ``bootstrap_ari`` / ``bootstrap_pac``. Costs ``n_boot`` extra multi-start
        fits per k, so it is off by default.
    subsample : float
        Row fraction for the bootstrap.
    **multistart_kwargs
        Forwarded to :func:`run_nmf_multistart`.

    Returns
    -------
    best_by_k : dict[int, dict]
        ``{k: {'W', 'H', 'labels', 'info'}}``.
    metrics : list[dict]
        One row per k: ``k``, ``reconstruction_error``, ``explained_energy``,
        ``silhouette_cosine``, ``stability_ari``, ``min_cluster_n``,
        ``cluster_counts``, ``converged_runs``, ``error_spread``, ``n_init``,
        and when ``n_boot > 0`` also ``bootstrap_ari`` / ``bootstrap_pac``.
        Plain dicts, not a DataFrame -- pandas stays in the drivers.

    Notes
    -----
    ``silhouette_cosine`` is computed on the raw high-dimensional ``V`` with the
    cosine metric, and describes the ``argmax(W)`` *partition*, not the
    factorization. It is NaN for k=1 and whenever a component wins no rows.

    ``stability_ari`` varies only the seed. Measured on synthetic data with the
    default ``init='nndsvdar'`` / ``solver='cd'``, ``error_spread`` is ~1e-9 and
    ``stability_ari`` reads 1.000 on cleanly-planted clusters *and* 0.67 on pure
    random noise -- it barely discriminates. Read ``error_spread`` alongside it,
    and prefer ``bootstrap_ari`` / ``bootstrap_pac`` for actually choosing k.
    """
    V = np.asarray(V, dtype=float)
    total_energy = float(np.square(V).sum())
    best_by_k = {}
    metrics = []

    for k in k_values:
        k = int(k)
        if k > V.shape[0]:
            logger.warning(f"Skipping k={k}: only {V.shape[0]} rows available")
            continue
        W, H, info = run_nmf_multistart(V, k, **multistart_kwargs)
        labels = W.argmax(axis=1)
        counts = np.bincount(labels, minlength=k)
        best_by_k[k] = {"W": W, "H": H, "labels": labels, "info": info}

        if k > 1 and np.all(counts > 0):
            silhouette = float(silhouette_score(V, labels, metric="cosine"))
            stability = float(np.mean([
                adjusted_rand_score(left, right)
                for left, right in itertools.combinations(info["labels_per_seed"], 2)
            ]))
        else:
            silhouette = np.nan
            stability = np.nan

        explained = 1.0 - float(np.square(V - W @ H).sum()) / total_energy
        row = {
            "k": k,
            "reconstruction_error": info["error"],
            "explained_energy": explained,
            "silhouette_cosine": silhouette,
            "stability_ari": stability,
            "min_cluster_n": int(counts.min()),
            "cluster_counts": ";".join(map(str, counts.tolist())),
            "converged_runs": info["converged_runs"],
            "error_spread": info["error_spread"],
            "n_init": len(info["seeds"]),
        }
        if n_boot > 0 and k > 1:
            boot = nmf_bootstrap_stability(
                V, k, n_boot=n_boot, subsample=subsample, **multistart_kwargs)
            row["bootstrap_ari"] = boot["mean_ari"]
            row["bootstrap_pac"] = boot["pac"]
        elif n_boot > 0:
            row["bootstrap_ari"] = np.nan
            row["bootstrap_pac"] = np.nan
        metrics.append(row)

        boot_msg = (f" boot_ari={row['bootstrap_ari']:.3f} "
                    f"pac={row['bootstrap_pac']:.3f}") if n_boot > 0 else ""
        logger.info(
            f"  k={k}: counts={counts.tolist()} explained={explained:.3f} "
            f"sil={silhouette:.3f} stability={stability:.3f} "
            f"err_spread={info['error_spread']:.3e}{boot_msg}"
        )
    return best_by_k, metrics


def compute_reconstruction_error(V, W, H):
    """Frobenius norm of (V - WH) / Frobenius norm of V."""
    residual = np.linalg.norm(V - W @ H, 'fro')
    total = np.linalg.norm(V, 'fro')
    return residual / total if total > 0 else np.inf


def name_components_by_segment_energy(H, block_slices, *,
                                      order=('sensory', 'intermediate', 'motor'),
                                      early_block='Stimulus',
                                      late_block='Response'):
    """Name components by their late-block / early-block energy ratio.

    Parameters
    ----------
    H : np.ndarray, shape (k, n_features)
    block_slices : dict[str, slice]
        Column slice per concatenated block, e.g. ``{'Stimulus': slice(0, 63), ...}``.
    order : tuple of str
        Names in ascending energy-ratio order; must have exactly k entries.

    Returns
    -------
    dict[int, str] mapping component index to name.

    Notes
    -----
    An a-priori rule: a component with relatively more energy in the late
    (response-aligned) block than in the early (stimulus-aligned) block ranks
    later in ``order``. It is defined across blocks, so unlike an early-vs-late
    rule *within* one block it does not depend on where the crop happens to fall.
    Missing blocks raise rather than falling back -- a silent positional fallback
    is exactly the defect this replaces (see
    :func:`name_components_by_early_late`).
    """
    H = np.asarray(H, dtype=float)
    k = H.shape[0]
    if len(order) != k:
        raise ValueError(f"order has {len(order)} names but H has {k} components")
    for block in (early_block, late_block):
        if block not in block_slices:
            raise KeyError(
                f"{block!r} not in block_slices {sorted(block_slices)}; "
                "cross-block naming is undefined without it"
            )

    early = np.square(H[:, block_slices[early_block]]).mean(axis=1)
    late = np.square(H[:, block_slices[late_block]]).mean(axis=1)
    ratio = late / np.maximum(early, np.finfo(float).tiny)
    return {int(idx): order[rank] for rank, idx in enumerate(np.argsort(ratio))}


#: Which concatenated block each component name is defined by. One name owns one
#: block, so naming is a bijection between names and components rather than a
#: ranking.
BLOCK_OWNER = {'sensory': 'Stimulus',
               'intermediate': 'Delay',
               'motor': 'Response'}


def block_energy_shares(H, block_slices, *, blocks=None):
    """Per-component energy share across the concatenated blocks.

    Mean square within each block, then normalised so each component's shares sum
    to 1. The normalisation is what makes this usable as a *naming* statistic:
    NMF fixes only the product ``W @ H``, so a component's absolute H scale is
    arbitrary and any rule reading un-normalised energy would be reading the
    scale split, not the temporal profile.

    Returns
    -------
    shares : (k, n_blocks) float
    blocks : list of str -- the column order of ``shares``
    """
    blocks = list(blocks if blocks is not None else block_slices)
    missing = [b for b in blocks if b not in block_slices]
    if missing:
        raise KeyError(f"blocks {missing} not in block_slices "
                       f"{sorted(block_slices)}")
    H = np.asarray(H, dtype=float)
    energy = np.array([[np.square(H[c, block_slices[b]]).mean() for b in blocks]
                       for c in range(H.shape[0])])
    total = energy.sum(axis=1, keepdims=True)
    return energy / np.maximum(total, np.finfo(float).tiny), blocks


def name_components_by_block_profile(H, block_slices, *, owns=None):
    """Name components by which block each one's energy actually lives in.

    Every name owns one block -- ``sensory`` the stimulus-aligned block,
    ``intermediate`` the offset-aligned one, ``motor`` the response-aligned one
    -- and the names are assigned to components by the Hungarian algorithm on the
    (component x name) matrix of block energy shares, i.e. as the **bijection**
    that maximises total ownership. Same solver as
    :func:`..matching.match_components`, applied to a component's own temporal
    profile instead of to its similarity with a template.

    Why this and not :func:`name_components_by_segment_energy`
    ---------------------------------------------------------
    That rule ranks components by a single late/early energy ratio and hands out
    names in order. It therefore reads only two blocks, and the middle name is
    defined *residually* -- whatever ranks second gets called ``intermediate``,
    with nothing requiring it to be active in the block between the two. This one
    uses every block and defines each name positively, so ``intermediate`` means
    "its energy is in the delay block", not "it came second".

    It is also **independent of any group template**, which is the property that
    matters for per-subject refits: a per-subject component named by matching to a
    pooled template cannot then be used to test whether that pooled template
    transfers.

    Notes
    -----
    A component name here describes *where the energy is*, not everything the
    component does. On this cohort the ``sensory`` component carries only
    0.6-2.1 % of its energy in the response block across four independent group
    fits (two tasks x two re-referencing schemes), so a rule that *required*
    sensory to also be active during the subject's own speech -- the auditory
    feedback it presumably receives -- would reject the very components every
    published label calls sensory. The feedback expectation is descriptive; the
    stimulus block is what identifies the component.

    ``margin`` is the total-score gap to the runner-up permutation. It is the
    honest confidence: near zero means the profile does not determine the names
    and the caller should say so rather than quoting a label.

    Returns
    -------
    names : dict[int, str] -- component index -> name
    margin : float -- best assignment's total share minus the runner-up's
    shares : (k, n_blocks) float
    blocks : list of str
    """
    owns = dict(owns if owns is not None else BLOCK_OWNER)
    names = list(owns)
    k = np.asarray(H).shape[0]
    if len(names) != k:
        raise ValueError(f"owns has {len(names)} names but H has {k} components")
    for name, block in owns.items():
        if block not in block_slices:
            raise KeyError(
                f"block {block!r} (owned by {name!r}) not in block_slices "
                f"{sorted(block_slices)}; block-profile naming is undefined "
                f"without it")

    shares, blocks = block_energy_shares(H, block_slices)
    col = {b: i for i, b in enumerate(blocks)}
    score = np.array([[shares[c, col[owns[n]]] for n in names]
                      for c in range(k)])
    rows, cols = linear_sum_assignment(-score)
    best = score[rows, cols].sum()
    runner_up = max(
        (sum(score[i, perm[i]] for i in range(k))
         for perm in itertools.permutations(range(k))
         if list(perm) != list(cols)),
        default=float('nan'))
    return ({int(rows[i]): names[cols[i]] for i in range(k)},
            float(best - runner_up), shares, blocks)


def name_components_by_early_late(H, times, *,
                                  order=('sensory', 'intermediate', 'motor')):
    """Faithful port of the reference pipeline's naming rule. Prefer the
    cross-block rule in :func:`name_components_by_segment_energy`.

    Scores each component by ``mean(H[early]) - mean(H[late])`` within a single
    block and sorts ascending against ``order``.

    Notes
    -----
    Reproduced verbatim including two defects, so that a faithful comparison run
    is possible:

    1. The reference's ``late`` mask is ``0.50 <= t <= 0.90``, but its crop keeps
       only ``t < 0.5``, so the mask is always empty and the rule silently falls
       back to positional thirds of the block. That fallback is reproduced here.
    2. The sign convention then labels the component with more *early* energy as
       the last name in ``order``. On a stimulus-aligned block the early-heavy
       component is the auditory onset transient, so the ordering is likely
       inverted relative to what the names claim.
    """
    H = np.asarray(H, dtype=float)
    times = np.asarray(times, dtype=float)
    k = H.shape[0]
    if len(order) != k:
        raise ValueError(f"order has {len(order)} names but H has {k} components")

    early = (times >= 0.0) & (times <= 0.30)
    late = (times >= 0.50) & (times <= 0.90)
    if not (early.any() and late.any()):
        n = len(times)
        early = np.zeros(n, dtype=bool)
        late = np.zeros(n, dtype=bool)
        early[: max(1, n // 3)] = True
        late[2 * n // 3:] = True

    score = H[:, early].mean(axis=1) - H[:, late].mean(axis=1)
    return {int(idx): order[rank] for rank, idx in enumerate(np.argsort(score))}


def assign_leave_one_group_out(V, groups, k, **multistart_kwargs):
    """Assign each row to a component using a model that never saw its group.

    For each unique group: refit on the other groups, then project the held-out
    rows onto that fold's fixed H via ``NMF.transform`` and take ``argmax``.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
    groups : array-like, shape (n_samples,)
        Group id per row (e.g. subject).
    k : int
    **multistart_kwargs
        Forwarded to :func:`run_nmf_multistart`.

    Returns
    -------
    labels : np.ndarray, shape (n_samples,)
    W_heldout : np.ndarray, shape (n_samples, k)
        Each row's loading under its own held-out fold. Component indices are
        fold-local, so compare partitions (e.g. via ARI), not raw indices.
    fold_info : list[dict]
        Per fold: ``group``, ``n_train``, ``n_test``, ``error``, ``H``.

    Notes
    -----
    This removes the clustering circularity, not the selection circularity: the
    held-out group's channels were still chosen using that group's own data.
    """
    V = np.asarray(V, dtype=float)
    groups = np.asarray(groups)
    if len(groups) != V.shape[0]:
        raise ValueError(f"groups has {len(groups)} entries but V has {V.shape[0]} rows")

    labels = np.full(V.shape[0], -1, dtype=int)
    W_heldout = np.zeros((V.shape[0], k), dtype=float)
    fold_info = []

    for group in np.unique(groups):
        test = groups == group
        train = ~test
        if train.sum() < k:
            raise ValueError(
                f"Fold {group!r} leaves only {int(train.sum())} training rows for k={k}"
            )
        _, H, info = run_nmf_multistart(V[train], k, **multistart_kwargs)

        # transform() solves for W with the fitted model's H held fixed -- that
        # is exactly "project new rows onto this fold's basis". Normalizing the
        # returned (W, components_) pair reproduces the same scaling the
        # in-sample path applies, so argmax is comparable across folds.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            W_raw = info["model"].transform(V[test])
        W_test, _ = normalize_nmf_factors(W_raw, info["model"].components_)

        W_heldout[test] = W_test
        labels[test] = W_test.argmax(axis=1)
        fold_info.append({
            "group": group,
            "n_train": int(train.sum()),
            "n_test": int(test.sum()),
            "error": info["error"],
            "H": H,
        })

    if np.any(labels < 0):
        raise RuntimeError("Some rows were never assigned a held-out label")
    return labels, W_heldout, fold_info
