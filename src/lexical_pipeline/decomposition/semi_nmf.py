"""Semi-NMF factorization math (dataset-agnostic).

Semi-NMF (Ding, Li & Jordan, 2010): V ~= W H with W >= 0 and H real-valued, so H
can represent below-baseline deflections without the negative-handling step that
classical NMF needs. ``run_semi_nmf`` was moved verbatim from
``semi_nmf_decomposition_concat_all.py``.

A second layer mirrors the multi-start / model-selection layer of ``nmf.py``
one-for-one (``run_semi_nmf_multistart``, ``semi_nmf_bootstrap_stability``,
``semi_nmf_model_selection``), so a driver can swap the two factorizations
without touching its k sweep or its ``/model_selection`` writer. Same shape as
everything else in this package: raw numpy in, raw numpy plus a diagnostics dict
out, no I/O.

**Seed stability means something here, unlike in NMF.** ``nmf.py`` warns not to
select k with ``stability_ari`` because ``init='nndsvdar'`` is a deterministic
SVD initialization -- varying the seed there measures optimizer noise, not
support for k. Semi-NMF initializes W by k-means (:func:`_init_W_kmeans`), so a
different seed is a genuinely different starting point and ``error_spread`` /
``stability_ari`` carry real information. That inversion is deliberate; do not
"fix" it to match the NMF docstring.
"""
import itertools
import logging

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Re-exports: the original driver defined its own (identical-behavior) copy of
# the first. ``normalize_nmf_factors`` divides each H row by its own (strictly
# positive) L2 norm and multiplies that scale into the matching W column, so it
# is correct for Semi-NMF as-is: W stays >= 0 and every sign in H survives.
# Re-exported rather than reimplemented so the two factorizations cannot drift.
from .nmf import compute_reconstruction_error, normalize_nmf_factors  # noqa: F401

logger = logging.getLogger(__name__)


def _split_pos_neg(M):
    """Return (M_pos, M_neg) with M = M_pos - M_neg, both element-wise >= 0."""
    M_pos = np.maximum(M, 0.0)
    M_neg = np.maximum(-M, 0.0)
    return M_pos, M_neg


def _init_W_kmeans(V, k, random_state=42, eps=0.2):
    """K-means initialization of the non-negative factor W.

    Following Ding et al. (2010): cluster the rows of V (electrodes) into
    k groups, then set W[i, j] = 1 if electrode i is in cluster j else 0.
    Add a small constant to keep entries strictly positive (the
    multiplicative update divides by W and would otherwise lock zeros).
    """
    n, _ = V.shape
    V_clean = np.nan_to_num(V, nan=0.0)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(V_clean)
    W = np.zeros((n, k), dtype=np.float64)
    W[np.arange(n), labels] = 1.0
    W += eps
    return W


def _solve_H(V, W, ridge=1e-8):
    """Closed-form least-squares solve for H given W (mixed sign allowed).

    H = (Wᵀ W + ridge I)⁻¹ Wᵀ V   (small ridge for numerical safety).
    """
    k = W.shape[1]
    WtW = W.T @ W + ridge * np.eye(k, dtype=W.dtype)
    return np.linalg.solve(WtW, W.T @ V)


def run_semi_nmf(V, k, max_iter=500, tol=1e-5, random_state=42, eps=1e-12,
                 verbose=True):
    """Semi-NMF: V ≈ W H with W ≥ 0 and H real-valued.

    Parameters
    ----------
    V : np.ndarray, shape (n, m)
        Mixed-sign data matrix. NaNs are replaced with 0.
    k : int
        Number of components.
    max_iter : int
        Maximum number of alternating-update iterations.
    tol : float
        Relative change in Frobenius reconstruction error below which
        iteration stops.
    random_state : int
        Seed for the k-means initialization.
    eps : float
        Numerical floor used in divisions and square roots.

    Returns
    -------
    W : np.ndarray, shape (n, k)         non-negative
    H : np.ndarray, shape (k, m)         mixed sign
    info : dict   with keys ``n_iter``, ``errors``, ``converged``.
    """
    V = np.nan_to_num(V, nan=0.0).astype(np.float64, copy=False)
    n, m = V.shape

    W = _init_W_kmeans(V, k, random_state=random_state)
    H = _solve_H(V, W)

    V_norm = np.linalg.norm(V, 'fro')
    prev_err = np.linalg.norm(V - W @ H, 'fro') / max(V_norm, eps)
    errors = [prev_err]
    converged = False

    for it in range(1, max_iter + 1):
        # --- H update: closed-form least squares (unconstrained) ---
        H = _solve_H(V, W)

        # --- W update: multiplicative, keeps W >= 0 ---
        VHt = V @ H.T            # (n, k)
        HHt = H @ H.T            # (k, k)
        VHt_pos, VHt_neg = _split_pos_neg(VHt)
        HHt_pos, HHt_neg = _split_pos_neg(HHt)

        numer = VHt_pos + W @ HHt_neg
        denom = VHt_neg + W @ HHt_pos
        W = W * np.sqrt((numer + eps) / (denom + eps))

        # Guard: drop any NaNs/Infs that could arise from degenerate cols.
        if not np.all(np.isfinite(W)):
            W = np.nan_to_num(W, nan=eps, posinf=eps, neginf=eps)

        err = np.linalg.norm(V - W @ H, 'fro') / max(V_norm, eps)
        errors.append(err)

        if verbose and (it % 50 == 0 or it == 1):
            logger.info(f"  semi-NMF iter {it:4d}: rel err = {err:.6f}")

        if abs(prev_err - err) / max(prev_err, eps) < tol:
            converged = True
            if verbose:
                logger.info(
                    f"  Converged at iter {it} (rel err = {err:.6f})"
                )
            break
        prev_err = err

    # Final H solve so H is consistent with the final W.
    H = _solve_H(V, W)
    final_err = np.linalg.norm(V - W @ H, 'fro') / max(V_norm, eps)
    errors.append(final_err)

    return W, H, {
        "n_iter": len(errors) - 1,
        "errors": np.asarray(errors, dtype=np.float64),
        "converged": converged,
    }


def run_semi_nmf_multistart(V, k, *, n_init=20, random_state=42, **semi_kwargs):
    """Fit Semi-NMF from ``n_init`` seeds and keep the lowest-error fit.

    The Semi-NMF counterpart of :func:`nmf.run_nmf_multistart`, returning the
    same ``(W, H, info)`` triple with the same ``info`` keys so a driver's k
    sweep does not have to branch on which factorization it is running.

    Parameters
    ----------
    V : np.ndarray, shape (n_samples, n_features)
        Mixed-sign input. Unlike NMF's, this matrix is NOT rectified or shifted.
    k : int
    n_init : int
        Number of seeds, drawn from ``np.random.default_rng(random_state)`` and
        handed to :func:`run_semi_nmf` as its k-means ``random_state``.
    **semi_kwargs
        Forwarded to :func:`run_semi_nmf` (``max_iter``, ``tol``, ``eps``).
        ``verbose`` defaults to False here -- the single-fit default of True
        would emit ``n_init`` x ``max_iter/50`` lines per k.

    Returns
    -------
    W : np.ndarray, shape (n_samples, k)      non-negative, factor-normalized.
    H : np.ndarray, shape (k, n_features)     mixed sign, unit-L2 rows.
    info : dict
        ``error`` (best), ``errors`` (all seeds), ``error_spread``, ``seeds``,
        ``n_iter``, ``converged_runs``, ``labels_per_seed``, plus the two keys
        NMF has no analogue for: ``degenerate_runs`` and ``error_relative``.

    Notes
    -----
    ``error`` is the ABSOLUTE Frobenius residual ``||V - WH||_F``, matching what
    :func:`nmf.run_nmf_multistart` reads off sklearn's ``reconstruction_err_``,
    so the two arms' ``reconstruction_error`` mean the same thing. This is a
    deliberate rescaling of what :func:`run_semi_nmf` natively returns (a
    residual relative to ``||V||_F``); that native quantity is kept as
    ``error_relative``.

    A seed whose fit leaves a component with an all-zero H row is DEGENERATE:
    :func:`normalize_nmf_factors` cannot scale it, and its ``argmax(W)``
    partition is not comparable to the others. Such seeds are counted in
    ``degenerate_runs`` and excluded from the best-fit choice and from
    ``labels_per_seed`` rather than silently repaired -- a k that produces them
    is telling you something. If EVERY seed is degenerate this raises, because
    there is no fit to return.
    """
    V = np.asarray(V, dtype=float)
    rng = np.random.default_rng(random_state)
    seeds = rng.integers(0, np.iinfo(np.int32).max, size=n_init)
    semi_kwargs.setdefault("verbose", False)

    v_norm = np.linalg.norm(np.nan_to_num(V, nan=0.0), "fro")
    fits = []
    n_degenerate = 0
    for seed in seeds:
        W_seed, H_seed, run_info = run_semi_nmf(
            V, k, random_state=int(seed), **semi_kwargs)
        if np.any(np.linalg.norm(H_seed, axis=1) <= 0):
            n_degenerate += 1
            continue
        W_norm, H_norm = normalize_nmf_factors(W_seed, H_seed)
        rel = float(run_info["errors"][-1])
        fits.append({
            "W": W_norm,
            "H": H_norm,
            "labels": W_norm.argmax(axis=1),
            "error": rel * v_norm,
            "error_relative": rel,
            "n_iter": int(run_info["n_iter"]),
            "converged": bool(run_info["converged"]),
            "seed": int(seed),
        })

    if not fits:
        raise ValueError(
            f"All {n_init} Semi-NMF seeds at k={k} produced a zero-norm "
            "component; there is no usable fit at this rank."
        )
    if n_degenerate:
        logger.warning(
            f"  k={k}: {n_degenerate}/{n_init} Semi-NMF seeds degenerate "
            "(a component with an all-zero H row)"
        )

    best = min(fits, key=lambda fit: fit["error"])
    errors = np.array([fit["error"] for fit in fits], dtype=float)
    info = {
        "error": best["error"],
        "error_relative": best["error_relative"],
        "errors": errors,
        "error_spread": float(errors.max() - errors.min()),
        "seeds": np.asarray([fit["seed"] for fit in fits]),
        "n_iter": best["n_iter"],
        "converged_runs": int(sum(fit["converged"] for fit in fits)),
        "degenerate_runs": n_degenerate,
        "labels_per_seed": [fit["labels"] for fit in fits],
    }
    return best["W"], best["H"], info


def semi_nmf_bootstrap_stability(V, k, *, n_boot=100, subsample=0.8,
                                 random_state=42, **multistart_kwargs):
    """Co-assignment stability of a k-component Semi-NMF under row resampling.

    Byte-for-byte the procedure of :func:`nmf.nmf_bootstrap_stability` with
    :func:`run_semi_nmf_multistart` in place of the NMF fit, and the same
    returned keys (``mean_ari``, ``consensus``, ``pac``, ``n_boot``).

    Unlike in the NMF case this is not the ONLY trustworthy stability metric --
    ``stability_ari`` from the seed sweep is informative here too (see the module
    docstring) -- but it is still the one that asks whether the DATA support k,
    rather than whether the optimizer is reproducible.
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
        W, _, _ = run_semi_nmf_multistart(V[idx], k, **multistart_kwargs)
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


def semi_nmf_model_selection(V, k_values, *, n_boot=0, subsample=0.8,
                             **multistart_kwargs):
    """Sweep k for Semi-NMF, returning the best fit per k plus selection metrics.

    Mirrors :func:`nmf.nmf_model_selection` -- same arguments, same
    ``(best_by_k, metrics)`` return, same metric KEY NAMES -- so one driver
    branch can write ``/model_selection`` for either factorization. Two keys are
    added that NMF has no analogue for: ``degenerate_runs`` and
    ``reconstruction_error_relative``.

    Returns
    -------
    best_by_k : dict[int, dict]     ``{k: {'W', 'H', 'labels', 'info'}}``.
    metrics : list[dict]            one plain dict per k (pandas stays in the
        drivers): ``k``, ``reconstruction_error``,
        ``reconstruction_error_relative``, ``explained_energy``,
        ``silhouette_cosine``, ``stability_ari``, ``min_cluster_n``,
        ``cluster_counts``, ``converged_runs``, ``degenerate_runs``,
        ``error_spread``, ``n_init``, and when ``n_boot > 0`` also
        ``bootstrap_ari`` / ``bootstrap_pac``.

    Notes
    -----
    ``explained_energy`` climbs monotonically with k and cannot select it -- the
    same caveat as the NMF sweep. ``silhouette_cosine`` is computed on the raw
    mixed-sign ``V``, describes the ``argmax(W)`` partition rather than the
    factorization, and is NaN at k=1 or whenever a component wins no rows.
    """
    V = np.asarray(V, dtype=float)
    total_energy = float(np.square(np.nan_to_num(V, nan=0.0)).sum())
    best_by_k = {}
    metrics = []

    for k in k_values:
        k = int(k)
        if k > V.shape[0]:
            logger.warning(f"Skipping k={k}: only {V.shape[0]} rows available")
            continue
        W, H, info = run_semi_nmf_multistart(V, k, **multistart_kwargs)
        labels = W.argmax(axis=1)
        counts = np.bincount(labels, minlength=k)
        best_by_k[k] = {"W": W, "H": H, "labels": labels, "info": info}

        if k > 1 and np.all(counts > 0):
            silhouette = float(silhouette_score(
                np.nan_to_num(V, nan=0.0), labels, metric="cosine"))
            stability = float(np.mean([
                adjusted_rand_score(left, right)
                for left, right in itertools.combinations(info["labels_per_seed"], 2)
            ])) if len(info["labels_per_seed"]) > 1 else np.nan
        else:
            silhouette = np.nan
            stability = np.nan

        residual = float(np.square(np.nan_to_num(V, nan=0.0) - W @ H).sum())
        explained = 1.0 - residual / total_energy
        row = {
            "k": k,
            "reconstruction_error": info["error"],
            "reconstruction_error_relative": info["error_relative"],
            "explained_energy": explained,
            "silhouette_cosine": silhouette,
            "stability_ari": stability,
            "min_cluster_n": int(counts.min()),
            "cluster_counts": ";".join(map(str, counts.tolist())),
            "converged_runs": info["converged_runs"],
            "degenerate_runs": info["degenerate_runs"],
            "error_spread": info["error_spread"],
            "n_init": len(info["seeds"]),
        }
        if n_boot > 0 and k > 1:
            boot = semi_nmf_bootstrap_stability(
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
