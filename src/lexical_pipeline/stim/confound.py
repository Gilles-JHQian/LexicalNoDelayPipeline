"""Is a stimulus contrast confounded by its own phonetics?

The question this module answers, and the one it does not
--------------------------------------------------------
"Lexicality is decodable from the phoneme string" is a vacuous claim. A word *is*
a word because of its phoneme string; lexicality is a deterministic function of
that string, so any classifier expressive enough to memorise the lexicon reaches
AUC 1.0. That is not a confound -- that is lexical decision. The same holds for
neighborhood density, which is *computed from* the phoneme string by definition.

The claim with content is different: would a purely **sublexical** encoder -- a
population that represents phonetic features with no lexical lookup -- already
show a class difference? It would, if and only if the two classes' **positional
marginal** phonetic distributions differ. So the null being tested here is:

    Word and Nonword positional-marginal phonetic distributions are exchangeable.

Token-level label permutation tests exactly that. Three restrictions turn the
vacuous claim into this falsifiable one, and none of them is arbitrary:

* **Positional / additive, never conjunctive.** Lexical lookup *requires* the
  conjunction of all phonemes. A model restricted to per-position additive
  features is structurally incapable of it. If it succeeds anyway, the
  information is in the marginals -- which is what a sublexical encoder has.
* **Linear.** The simplest readout a downstream population could implement.
* **Cross-validated on held-out tokens.** In-sample success is memorisation, i.e.
  the lexicon. Generalisation to unseen tokens is what shows a *distributional*
  difference.

There is also a generative argument. Nonwords are built by experimenters altering
real words. Had they resampled phonemes from the words' positional distribution,
the marginals would match by construction. Any marginal difference is therefore
an artefact of the stimulus construction procedure, not a property of wordness --
so testing marginals *is* auditing the stimulus design.

Reading a null result
---------------------
A null here is only interesting with a demonstrated ability to detect a real
effect at the same n. Always run a positive control (:func:`prefix_decoding` on a
contrast known to be marginally encoded -- neighborhood density works, since it
is a phonotactic statistic by construction) and report the permutation null's
95th percentile as the minimum detectable AUC. Without those, "AUC = 0.50" is
indistinguishable from an underpowered test.

Dataset-agnostic: nothing assumes a phoneme count. Tokens of unequal length are
padded, so a design with a fixed 5-phoneme length and one with 7-8 both work.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..lexicon import arpabet_features as af

logger = logging.getLogger(__name__)

PAD = "<PAD>"   #: position beyond a token's length, or a phoneme not yet heard


# ----------------------------------------------------------------- encodings --
def pad_phonemes(phoneme_lists, max_len=None):
    """``list[list[str]]`` -> ``(n, max_len)`` object array, short tokens padded."""
    if max_len is None:
        max_len = max(len(p) for p in phoneme_lists)
    out = np.full((len(phoneme_lists), max_len), PAD, dtype=object)
    for i, ph in enumerate(phoneme_lists):
        for j, p in enumerate(ph[:max_len]):
            out[i, j] = p
    return out


def identity_design(P):
    """Positional phone identity ``(n, n_pos)`` -> one-hot pipeline input.

    Returned as-is; the estimator pipeline one-hot encodes it. Additive across
    positions by construction -- no interaction terms, hence no lexicon lookup.
    """
    return P


def feature_design(P, include_stress=False):
    """Positional articulatory features: ``(n, n_pos)`` -> ``(n, n_pos*n_feat)``.

    ``PAD`` positions encode as all-zero (nothing heard / nothing there).
    """
    n_feat = len(af.feature_names(include_stress))
    n, n_pos = P.shape
    X = np.zeros((n, n_pos * n_feat), dtype=float)
    for i in range(n):
        for j in range(n_pos):
            if P[i, j] == PAD:
                continue
            X[i, j * n_feat:(j + 1) * n_feat] = af.feature_vector(
                P[i, j], include_stress=include_stress)
    return X


def _estimator(code):
    if code == "identity":
        return make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                             LogisticRegression(max_iter=2000))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def _cv_auc(X, y, code, n_splits, n_repeats, random_state):
    cv = (StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
          if n_repeats <= 1 else
          RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                  random_state=random_state))
    return float(cross_val_score(_estimator(code), X, y, cv=cv,
                                 scoring="roc_auc").mean())


# --------------------------------------------------------- prefix decoding ----
def prefix_decoding(phoneme_lists, y, code="identity", max_len=None, n_perm=1000,
                    n_splits=5, n_repeats=10, random_state=0, n_jobs=-1,
                    include_stress=False):
    """Class decodability from the first *k* phonemes, for every *k*.

    Answers "how early is the contrast available to a sublexical encoder?" on the
    phoneme index axis. Map the result onto time with the forced-alignment onsets
    (see :func:`time_resolved_auc`) to compare it against a neural time course.

    Multiple comparisons across the nested prefixes are handled by a **max-AUC
    across prefix** null drawn from one permutation loop: for each permutation the
    largest AUC over all prefixes is recorded, and each observed prefix AUC is
    tested against that distribution. One null, exact family-wise error, no
    dependence assumption -- Holm/Bonferroni would be conservative here because
    nested prefixes are strongly dependent.

    Returns a DataFrame: ``prefix, auc, p_uncorrected, p_maxstat, null_p95``
    (``null_p95`` = minimum detectable AUC at that prefix).
    """
    y = np.asarray(y)
    P = pad_phonemes(phoneme_lists, max_len)
    n_pos = P.shape[1]

    def design(k):
        Pk = P[:, :k]
        return identity_design(Pk) if code == "identity" else feature_design(
            Pk, include_stress)

    designs = [design(k) for k in range(1, n_pos + 1)]
    obs = np.array([_cv_auc(X, y, code, n_splits, n_repeats, random_state)
                    for X in designs])

    rng = np.random.RandomState(random_state)
    perms = [rng.permutation(y) for _ in range(n_perm)]

    def _one(yp):
        return [_cv_auc(X, yp, code, n_splits, n_repeats, random_state)
                for X in designs]

    null = np.asarray(Parallel(n_jobs=n_jobs)(delayed(_one)(yp) for yp in perms))
    null_max = null.max(axis=1)

    rows = []
    for i, k in enumerate(range(1, n_pos + 1)):
        rows.append({
            "prefix": k,
            "auc": obs[i],
            "p_uncorrected": (np.sum(null[:, i] >= obs[i]) + 1) / (n_perm + 1),
            "p_maxstat": (np.sum(null_max >= obs[i]) + 1) / (n_perm + 1),
            "null_p95": float(np.percentile(null[:, i], 95)),
        })
    return pd.DataFrame(rows)


# -------------------------------------------------- per-position chi-square ---
def positional_chi2(phoneme_lists, y, max_len=None, n_perm=1000,
                    random_state=0, n_jobs=-1):
    """Monte-Carlo chi-square per phoneme position, family-corrected across positions.

    The asymptotic chi-square null is invalid here: with ~84 tokens over ~15
    phones per position most cells hold fewer than 5 tokens. The statistic still
    measures association fine, so it is referred to a permutation null instead of
    a chi-square distribution.

    The family correction is a max statistic over **standardised** chi-square, not
    raw. Raw would be valid FWER but useless: chi-square scales with a position's
    phone-type count, so the max is dominated by whichever position has the most
    types. On the NoDelay presented-84 (types 17/13/16/9/13) the raw max comes
    from position 1 in 43% of permutations and from position 4 in 0.2% -- so
    position 4, the one with a real effect, would have to more than triple its
    null mean before it could ever be called significant. Standardising each
    position by its own null mean/sd puts them on a common scale first, which is
    the same idea as Westfall-Young min-P.
    """
    y = np.asarray(y)
    P = pad_phonemes(phoneme_lists, max_len)
    n_pos = P.shape[1]

    def stat(labels):
        return np.array([_chi2_stat(P[:, j], labels) for j in range(n_pos)])

    obs = stat(y)
    rng = np.random.RandomState(random_state)
    perms = [rng.permutation(y) for _ in range(n_perm)]
    null = np.asarray(Parallel(n_jobs=n_jobs)(delayed(stat)(yp) for yp in perms))

    mu, sd = null.mean(0), null.std(0, ddof=1)
    sd = np.where(sd > 0, sd, np.inf)
    z_obs = (obs - mu) / sd
    z_null_max = ((null - mu) / sd).max(axis=1)

    return pd.DataFrame([{
        "position": j + 1,
        "n_types": len(np.unique(P[:, j])),
        "chi2": obs[j],
        "z": z_obs[j],
        "p_uncorrected": (np.sum(null[:, j] >= obs[j]) + 1) / (n_perm + 1),
        "p_maxstat": (np.sum(z_null_max >= z_obs[j]) + 1) / (n_perm + 1),
    } for j in range(n_pos)])


def _chi2_stat(col, labels):
    tab = pd.crosstab(pd.Series(col), pd.Series(labels)).to_numpy(dtype=float)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(exp > 0, (tab - exp) ** 2 / exp, 0.0)
    return float(c.sum())


# ------------------------------------------------------ time-resolved axis ----
def heard_mask(onsets, grid, max_len):
    """``(n_tokens, max_len, T)`` bool: has phoneme *j* begun by time *t*?

    ``onsets`` is ``list[list[float]]`` of per-phoneme onset times (s).

    Convention: a phoneme's features become available at its ONSET, not its
    offset. That is deliberately the most generous assumption possible -- a
    listener has not heard all of a phoneme the instant it starts, and the median
    first phoneme lasts ~108 ms, so this can run up to one phoneme duration ahead
    of true availability.

    Generous in a specific direction: it can only make phonetic information look
    AVAILABLE EARLIER than it is. So it is conservative with respect to a
    conclusion of the form "phonetic information arrives too late to explain an
    early effect" -- the real phonetic curve is no earlier than this one. It
    would be anti-conservative for the opposite claim. State the convention
    wherever an onset latency from this mask is quoted.
    """
    n, T = len(onsets), len(grid)
    M = np.zeros((n, max_len, T), dtype=bool)
    for i, on in enumerate(onsets):
        for j, t0 in enumerate(on[:max_len]):
            M[i, j, :] = grid >= t0
    return M


def time_resolved_auc(phoneme_lists, onsets, y, grid, code="articulatory",
                      max_len=None, n_perm=1000, n_splits=5, n_repeats=1,
                      random_state=0, n_jobs=-1, include_stress=False):
    """Class decodability from *what has been heard by time t*.

    Prefixes must be defined by **time**, not by phoneme index: onsets jitter
    across tokens, so at t=300 ms some tokens have delivered three phonemes and
    others four. Masking per token per frame is literally "what a sublexical
    encoder has heard so far", and it is what puts phonetics on the same axis as
    the acoustic and neural time courses.

    Returns ``(auc[T], null[n_perm, T])``.

    Pair this with :func:`count_only_auc`. Masking not-yet-heard phonemes to zero
    leaks one thing that is not phonetic: *how many* phonemes have been heard by
    t. If the count alone is decodable, this curve is measuring speech rate, not
    phonetic content.
    """
    y = np.asarray(y)
    # phoneme_lists and onsets come from different files (a stimulus CSV and a
    # forced-alignment export) and are joined here by POSITION alone. If they
    # disagree in length -- one stray sil/spn row in an alignment, a token whose
    # CSV transcription was updated -- every position silently refers to a
    # different phoneme in each source, and the result is a plausible curve
    # rather than an error. Checked rather than assumed.
    bad = [(i, len(p), len(o)) for i, (p, o) in enumerate(zip(phoneme_lists, onsets))
           if len(p) != len(o)]
    if bad:
        raise ValueError(
            f"{len(bad)} token(s) have a different number of phonemes in the "
            f"stimulus CSV than in the forced alignment, so the two cannot be "
            f"joined by position. (index, n_csv, n_mfa): {bad[:5]}"
        )
    P = pad_phonemes(phoneme_lists, max_len)
    n_pos = P.shape[1]
    M = heard_mask(onsets, grid, n_pos)
    T = len(grid)

    if code == "identity":
        # Not-yet-heard is its own category, so the design stays one-hot-able.
        stacks = []
        for t in range(T):
            Pt = np.where(M[:, :, t], P, PAD)
            stacks.append(Pt)
    else:
        base = feature_design(P, include_stress)
        n_feat = len(af.feature_names(include_stress))
        stacks = []
        for t in range(T):
            w = np.repeat(M[:, :, t], n_feat, axis=1).astype(float)
            stacks.append(base * w)

    obs = np.asarray(Parallel(n_jobs=n_jobs)(
        delayed(_cv_auc)(stacks[t], y, code, n_splits, n_repeats, random_state)
        for t in range(T)))

    rng = np.random.RandomState(random_state)
    perms = [rng.permutation(y) for _ in range(n_perm)]

    def _one(yp):
        return [_cv_auc(stacks[t], yp, code, n_splits, n_repeats, random_state)
                for t in range(T)]

    null = np.asarray(Parallel(n_jobs=n_jobs)(delayed(_one)(yp) for yp in perms))
    return obs, null


def count_only_auc(onsets, y, grid, n_perm=200, n_splits=5, random_state=0,
                   n_jobs=-1, max_len=None):
    """Control: decodability from the *number* of phonemes heard by t, alone.

    Must be at chance for :func:`time_resolved_auc` to be interpretable as a
    phonetic result. Returns ``(auc[T], null[n_perm, T])``.
    """
    y = np.asarray(y)
    if max_len is None:
        max_len = max(len(o) for o in onsets)
    M = heard_mask(onsets, grid, max_len)
    counts = M.sum(axis=1).astype(float)          # (n_tokens, T)
    stack = counts[:, None, :]                    # single feature
    from .acoustics import auc_over_time_perm
    return auc_over_time_perm(stack, y, n_perm=n_perm, cv_splits=n_splits,
                              random_state=random_state, n_jobs=n_jobs)


# ------------------------------------------------------------ onset arm -------
def onset_decoding(features, y, n_perm=1000, n_splits=5, n_repeats=10,
                   random_state=0, n_jobs=-1):
    """Class decodability from onset-timing scalars alone (no spectral content).

    ``features`` is ``(n_tokens, n_measures)`` -- e.g. speech onset and leading
    digital silence. A high AUC here means the classes are separable by a
    property of the audio *files* that carries no linguistic information at all.

    NaN (no detectable onset) is imputed to the column median, not to 0. Zero is
    a valid and *extreme* value for these measures -- "onset at sample 0" is the
    hard-trimmed end of the very asymmetry being measured -- so a NaN mapped to 0
    would silently become the earliest-onset token and inflate the AUC this
    function reports.
    """
    y = np.asarray(y)
    X = np.array(features, dtype=float, copy=True)
    for j in range(X.shape[1]):
        col = X[:, j]
        bad = ~np.isfinite(col)
        if bad.any():
            med = np.nanmedian(col[~bad]) if (~bad).any() else 0.0
            logger.warning("onset_decoding: %d/%d non-finite value(s) in measure %d "
                           "imputed to the column median (%.4g).",
                           int(bad.sum()), len(col), j, med)
            col[bad] = med
    obs = _cv_auc(X, y, "articulatory", n_splits, n_repeats, random_state)
    rng = np.random.RandomState(random_state)
    perms = [rng.permutation(y) for _ in range(n_perm)]
    null = np.asarray(Parallel(n_jobs=n_jobs)(
        delayed(_cv_auc)(X, yp, "articulatory", n_splits, n_repeats, random_state)
        for yp in perms))
    return {
        "auc": obs,
        "p": (np.sum(null >= obs) + 1) / (n_perm + 1),
        "null_p95": float(np.percentile(null, 95)),
    }


# ---------------------------------------------------- prefix-1 matched arm ----
def prefix_matched_pairs(phoneme_lists, tokens, y, k=1):
    """Greedy 1:1 pairs of opposite-class tokens sharing their first ``k`` phones.

    A phonetics-matched control set: within a pair the classes are identical up
    to phoneme ``k``, so any early class difference cannot be positional-phonetic.
    Deterministic (pairs consumed in sorted order).

    Feasibility collapses fast -- on the NoDelay presented-84, k=1 yields 32 pairs,
    k=3 yields 2 and k=4 yields 0. Check ``len()`` before drawing conclusions.
    """
    y = np.asarray(y)
    pref = ["-".join(p[:k]) for p in phoneme_lists]
    pos = {}
    for i, (pr, lab) in enumerate(zip(pref, y)):
        pos.setdefault((pr, int(lab)), []).append(i)
    pairs = []
    for pr in sorted({p for p, _ in pos}):
        a, b = pos.get((pr, 1), []), pos.get((pr, 0), [])
        for i, j in zip(sorted(a), sorted(b)):
            pairs.append((tokens[i], tokens[j]))
    return pairs
