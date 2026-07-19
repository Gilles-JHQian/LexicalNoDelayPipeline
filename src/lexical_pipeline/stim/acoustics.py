"""Acoustic features of stimulus audio, on the neural analysis time grid.

Extracts per-token log-mel spectrograms and amplitude envelopes resampled onto
the same frame rate as the high-gamma analysis, so an acoustic time course can be
overlaid on a neural one without any resampling at comparison time.

Alignment
---------
``align='file'`` keeps t=0 at the start of the wav file. ``align='speech'``
re-zeros each token to its detected speech onset. These are not interchangeable:
in the NoDelay stimuli the Words carry systematically more leading silence than
the Nonwords (speech onset 2.06 vs 0.09 ms, d=1.18), enough that lexicality is
decodable from onset timing alone at AUC 0.83 -- higher than from the whole
phoneme string. That is a stimulus-preparation artefact with no linguistic
content (all 42 presented Nonwords carry signal from sample 0; the Words do not),
so any file-aligned acoustic result needs the speech-aligned version beside it
before it can be attributed to the stimuli's spectral content.

The asymmetry is sub-frame at 128 Hz (3.4 ms = 0.44 frames), so it cannot shift a
frame; it changes the energy *within* the first frame or two.

Onset detection
---------------
:func:`speech_onset` is aligner-independent by design. Forced alignment is the
obvious source for a speech onset, but it is a model's estimate of where speech
begins, fitted per dataset with its own tolerances; the waveform is not. Reading
onset off the audio gives one definition that means the same thing in every
dataset, which is what makes a cross-dataset onset comparison possible at all.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

SR = 16000          #: resample target for mel features (Hz)
N_MELS = 32         #: mel bands
N_FFT = 512         #: 32 ms window at SR
FMAX = 8000         #: mel upper edge (Hz)
ONSET_THRESH_DB = -40.0   #: speech onset threshold, dB re token peak

#: Value for grid frames past the end of a token's audio.
#:
#: A GLOBAL constant, deliberately. Filling with each token's own mel floor
#: (``logS.min()``) writes that token's noise floor into every post-audio frame,
#: and the noise floor is a recording-provenance fingerprint that differs by
#: class here (Word -82.8 dB vs Nonword -79.3 dB, d=-1.03). Since every token is
#: shorter than a 0.9 s grid -- the longest is 0.758 s -- a per-token fill makes
#: the tail of the grid decodable at AUC 0.77 in a region where NO token has any
#: audio at all. That is a fabricated result, and exactly the class of artefact
#: this module exists to detect. One constant for all tokens leaks nothing.
FILL_DB = -80.0


def time_grid(fs=128, t_max=0.9):
    """Frame times (s) shared by the acoustic and neural analyses."""
    return np.arange(0, t_max, 1.0 / fs)


def _read_mono(path):
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y.astype(float), sr


def speech_onset(path, thresh_db=ONSET_THRESH_DB):
    """Time (s) of the first sample exceeding ``thresh_db`` relative to the peak.

    Relative to the token's own peak, so it does not depend on absolute
    recording level. Returns NaN for an all-zero file.
    """
    y, sr = _read_mono(path)
    a = np.abs(y)
    peak = a.max()
    if peak <= 0:
        return float("nan")
    idx = np.flatnonzero(20 * np.log10(a / peak + 1e-12) > thresh_db)
    return float(idx[0] / sr) if idx.size else float("nan")


def leading_zero_samples(path):
    """Time (s) of the first non-zero sample: exact digital silence at file head.

    Distinct from :func:`speech_onset` -- this catches hard trimming (a file that
    starts mid-waveform at sample 0), which is a provenance signature rather than
    an acoustic property.
    """
    y, sr = _read_mono(path)
    nz = np.flatnonzero(y)
    return float(nz[0] / sr) if nz.size else float("nan")


def token_features(path, grid, align="file", landmark=None, sr_target=SR,
                   n_mels=N_MELS, n_fft=N_FFT, fmax=FMAX,
                   thresh_db=ONSET_THRESH_DB, fill_db=FILL_DB):
    """Log-mel, RMS envelope and audio coverage for one token on ``grid``.

    Returns ``(mel[n_mels, T], env[T], covered[T])``. ``covered`` is False wherever
    ``grid`` falls outside this token's audio -- before the file start or after
    its end -- and there ``mel`` is fill (``logS[:,0]`` before, ``fill_db`` after),
    carrying no information. Callers must not quote a statistic from uncovered
    frames (see :data:`FILL_DB`).

    Alignment (sets what t=0 means):
      ``'file'``     -- start of the wav file.
      ``'speech'``   -- detected speech onset.
      ``'landmark'`` -- an explicit per-token time ``landmark`` (seconds re file
                        start), e.g. the uniqueness point. ``grid`` is then re
                        that landmark and typically spans negative (pre-landmark)
                        to positive (post-landmark) values. Use this to match a
                        neural analysis that cut its epochs on the same landmark.

    The mel is dB against a *fixed* reference: ``ref=1.0`` AND ``top_db=None``.
    Both are required. librosa's ``top_db`` defaults to 80, which clips output at
    ``max - 80`` and thereby makes the scale per-token peak-relative no matter
    what ``ref`` says -- silently normalising away the between-class amplitude
    differences this function exists to measure.
    """
    import librosa  # deferred: heavy, and only the acoustic arm needs it

    if align not in ("file", "speech", "landmark"):
        raise ValueError(f"align must be 'file'/'speech'/'landmark', got {align!r}")

    y, sr = _read_mono(path)
    y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)

    t0 = 0.0
    if align == "speech":
        t0 = speech_onset(path, thresh_db)
        if not np.isfinite(t0):
            t0 = 0.0
    elif align == "landmark":
        if landmark is None or not np.isfinite(landmark):
            raise ValueError("align='landmark' needs a finite `landmark` time (s).")
        t0 = float(landmark)

    hop = max(1, int(round(sr_target * (grid[1] - grid[0]))))  # samples per frame
    S = librosa.feature.melspectrogram(y=y, sr=sr_target, n_fft=n_fft,
                                       hop_length=hop, n_mels=n_mels, fmax=fmax)
    logS = librosa.power_to_db(S, ref=1.0, top_db=None)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    ft = librosa.frames_to_time(np.arange(logS.shape[1]), sr=sr_target,
                                hop_length=hop) - t0

    mel = np.vstack([np.interp(grid, ft, logS[b], left=logS[b, 0], right=fill_db)
                     for b in range(n_mels)])
    env = np.interp(grid, ft, rms, left=rms[0], right=0.0)
    covered = (grid >= ft[0]) & (grid <= ft[-1])
    return mel, env, covered


def load_token_stack(tokens, wav_dir, grid, align="file", landmarks=None,
                     n_jobs=1, **kw):
    """Feature stacks for many tokens: ``(mel[n,n_mels,T], env[n,T], covered[n,T])``.

    For ``align='landmark'`` pass ``landmarks`` -- one time (s re file start) per
    token, e.g. each token's uniqueness-point offset. Ignored for other aligns.
    """
    paths = [os.path.join(wav_dir, f"{t}.wav") for t in tokens]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} wav file(s) not found under {wav_dir}, e.g. "
            f"{[os.path.basename(p) for p in missing[:5]]}"
        )
    if align == "landmark":
        if landmarks is None or len(landmarks) != len(tokens):
            raise ValueError("align='landmark' needs one landmark per token.")
        lms = list(landmarks)
    else:
        lms = [None] * len(tokens)
    out = Parallel(n_jobs=n_jobs)(
        delayed(token_features)(p, grid, align=align, landmark=lm, **kw)
        for p, lm in zip(paths, lms))
    return (np.stack([m for m, _, _ in out]),
            np.stack([e for _, e, _ in out]),
            np.stack([c for _, _, c in out]))


def coverage_fraction(covered):
    """Fraction of tokens whose audio still reaches each frame: ``(T,)``.

    Report this beside any AUC(t). Where it is < 1 the curve is partly reading
    fill; where it is 0 the curve is entirely fill and means nothing.
    """
    return np.asarray(covered, dtype=float).mean(axis=0)


def _auc_at(X, y, cv_splits, random_state):
    cv = StratifiedKFold(cv_splits, shuffle=True, random_state=random_state)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return float(cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean())


def auc_over_time(stack, y, cv_splits=5, random_state=0, n_jobs=1):
    """Per-frame cross-validated ROC-AUC from ``stack`` ``(n_tokens, n_feat, T)``.

    The unit of analysis is the token, not the trial: these are stimulus
    properties, and the same token repeats across trials and subjects.
    """
    y = np.asarray(y)
    T = stack.shape[2]
    aucs = Parallel(n_jobs=n_jobs)(
        delayed(_auc_at)(stack[:, :, i], y, cv_splits, random_state)
        for i in range(T))
    return np.asarray(aucs)


def auc_over_time_perm(stack, y, n_perm=1000, cv_splits=5, random_state=0,
                       n_jobs=-1):
    """Observed AUC(t) plus a token-level label-permutation null.

    Returns ``(auc[T], null[n_perm, T])``. Each permutation reshuffles the labels
    once and recomputes the whole time course, so the null preserves the temporal
    autocorrelation of the features -- which is what makes it valid input to a
    cluster-mass test across time.
    """
    y = np.asarray(y)
    auc = auc_over_time(stack, y, cv_splits, random_state, n_jobs)
    rng = np.random.RandomState(random_state)
    perms = [rng.permutation(y) for _ in range(n_perm)]

    def _one(yp):
        return [_auc_at(stack[:, :, i], yp, cv_splits, random_state)
                for i in range(stack.shape[2])]

    null = Parallel(n_jobs=n_jobs)(delayed(_one)(yp) for yp in perms)
    return auc, np.asarray(null)
