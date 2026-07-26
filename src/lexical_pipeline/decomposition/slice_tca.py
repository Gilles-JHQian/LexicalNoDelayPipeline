"""sliceTCA (slice tensor component analysis) factorization math (dataset-agnostic).

Thin wrapper over Aaronearlerichardson/slicetca -- a FORK of arthur-pe/slicetca
(github.com/Aaronearlerichardson/slicetca; Pellegrino, Stein & Cayco-Gajic,
*Nature Neuroscience* 2024). For a 3-way tensor ``X`` of shape ``(n_trial,
n_elec, n_time)`` sliceTCA fits the sum of three families of terms::

    X[t,n,k] ~= sum_r a_r[t] * A_r[n,k]     (trial-slicing,     rank R0)
              + sum_r b_r[n] * B_r[t,k]     (electrode-slicing, rank R1)
              + sum_r c_r[k] * C_r[t,n]     (time-slicing,      rank R2)

Component ``r`` of family ``i`` is the outer product of a LOADING VECTOR living
on axis ``i`` with a full SLICE spanning the two remaining axes. CP/PARAFAC
(:mod:`lexical_pipeline.decomposition.tca`) is the special case in which every
slice is itself rank-1; ``ranks=(0, R, 0)`` is exactly a rank-R factorization of
the electrode-major unfolding, i.e. the trial-resolved generalization of the
(electrode x time) matrix factorizations in
:mod:`~lexical_pipeline.decomposition.nmf` / :mod:`~lexical_pipeline.decomposition.sca`.

Signed input is accepted natively when ``positive=False``. ``positive=True``
wraps every factor in ``torch.abs`` (the NMF-comparable regime), which makes the
reconstruction non-negative -- below-baseline deflections then CANNOT be
represented at all, so the caller should check the sign distribution of its data
before choosing. Unlike classical NMF there is no shift-to-nonneg or pos/neg
split step.

Dependencies: ``torch`` + ``lightning`` + ``numba`` + the ``slicetca`` package
are NOT declared in pyproject (installs are ``--no-deps``); they live only in the
dedicated ``slicetca_test`` conda env. They are imported lazily inside the
``run_*`` functions -- the dpca.py precedent -- because a bare ``import slicetca``
transitively drags in lightning AND matplotlib AND numba (its ``run/__init__.py``
lists ``'dtw'`` in ``__all__`` without importing it, so ``from .run import *``
force-imports ``slicetca.run.dtw`` -> ``from numba import cuda``). The lazy
import here is REQUIRED, not stylistic.
"""
import logging

import numpy as np

# Re-export for API symmetry with the nmf/semi_nmf/sca drivers. NOTE: this metric
# is ``||X - WH|| / ||X||`` over the WHOLE array and knows nothing about the
# validity mask -- on a NaN-padded pseudo-population it is meaningless. Use the
# masked ``info['r2']`` / ``info['r2_uncentered']`` returned below instead.
from .nmf import compute_reconstruction_error  # noqa: F401

logger = logging.getLogger(__name__)

# Kwargs accepted by EVERY function slicetca.invariance() may dispatch to. It
# forwards ONE **kwargs to both the L2 and the L3 routine, and one of the L2
# branches (within_invariance, taken when only a single rank is nonzero) has no
# **kwargs catch-all -- so anything outside this set is a TypeError waiting to
# happen. See slicetca/invariance/invariance.py:24-46.
_INVARIANCE_SAFE_KWARGS = frozenset(
    {'learning_rate', 'max_iter', 'min_std', 'iter_std', 'verbose',
     'progress_bar', 'transformation'}
)

# L2 objectives that divide by the norm of each per-family reconstruction.
# ``construct_per_type`` emits an ALL-ZERO tensor for a zero-rank family (the
# component list is a truthy 2-element list, but the rank loop never runs), so
# these divide 0/0 and produce NaN on the FIRST optimizer step -- which later
# surfaces as an opaque LinAlgError inside svd_basis. Verified on real data:
# ranks=(2,2,0) is NaN after one iteration, ranks=(2,2,1) is fine.
_INVARIANCE_L2_NEEDS_ALL_RANKS_NONZERO = frozenset(
    {'orthogonality', 'orthogonality_along_dim', 'l2_orthogonality_along_dim'}
)

# Passed to lightning.pytorch.Trainer explicitly by upstream's _build_trainer
# (slicetca/run/decompose.py:190-211), so a caller-supplied duplicate is a
# TypeError. Rejected up front in run_slice_tca.
_TRAINER_RESERVED = frozenset(
    {'max_epochs', 'min_epochs', 'accelerator', 'strategy',
     'limit_train_batches', 'limit_val_batches', 'enable_progress_bar',
     'enable_model_summary', 'enable_checkpointing', 'callbacks', 'profiler',
     'detect_anomaly', 'deterministic'}
)


def run_slice_tca(data, ranks, positive=True, initialization=None,
                  learning_rate=5e-3, max_iter=10000, min_iter=200,
                  n_folds=10, blocklength=10, weight_decay=None,
                  batch_prop=1.0, min_std=None,
                  invariance_L2=None, invariance_L3=None,
                  invariance_max_iter=1000, invariance_lr=1e-2,
                  device='cpu', deterministic=False, trainer_kwargs=None,
                  random_state=42, mask=None, verbose=True):
    """Fit sliceTCA and return the loading vectors, slices, and diagnostics.

    Parameters
    ----------
    data : np.ndarray, shape (d0, d1, ..., dn)
        The tensor to decompose. Axis order is pure convention -- upstream's
        ``plot`` labels them ``('trial', 'neuron', 'time')``, and the iEEG driver
        passes ``(n_trial, n_elec, n_time)``. Cast to **float32** internally:
        upstream inherits ``data.dtype`` (decompose.py:63) and its model default
        is ``torch.float64`` (decompositions.py:139), while an INTEGER dtype
        silently switches the loss to a Poisson likelihood that then falls
        through to the DTW aggregator (decompose.py:234-238 +
        decompositions.py:84-86). Non-finite entries are zeroed and force-excluded
        from ``mask``.
    ranks : Sequence[int], len == data.ndim
        ``ranks[i]`` = number of components whose LEADING VECTOR lives on axis
        ``i`` (and whose SLICE spans every other axis). A bare ``int`` or a
        length-1 sequence makes upstream dispatch to plain CP/TCA instead of
        sliceTCA (decompose.py:144-147) -- both are rejected here. Zero entries
        are allowed and yield shape-``(0, ...)`` factor arrays.
    positive : bool
        ``True`` (default) wraps every factor in ``torch.abs``, giving a
        non-negative reconstruction comparable to ``run_nmf`` / ``run_sca``
        loadings. On signed data (e.g. z-scored HG power) this is a real
        constraint and caps the achievable R^2 -- check the sign distribution of
        your data before relying on it. ``False`` is the paper's canonical
        unconstrained fit and REQUIRES an invariance step (see below) before the
        individual components can be interpreted.
    initialization : str or None
        ``None`` -> ``'uniform-positive'`` when ``positive`` else ``'uniform'``.
        Upstream's init-scale auto-derivation branches on this name
        (decompositions.py:163-191), and the ``'uniform-positive'`` branch is the
        one designed for the abs-constrained regime. Other values:
        ``'normal'``, ``'orthogonal'``.
    learning_rate : float
        AdamW learning rate (upstream default 5e-3). BEWARE: the UNCONSTRAINED
        (``positive=False``) objective is scale-degenerate and can diverge on
        z-scored iEEG high-gamma. Measured on a real (120, 60, 60) block with
        ``ranks=(0,R,0)``: 3e-2 drives the validation loss to a minimum and then
        away to r2 = -38, and 5e-3 ends ~7.7% above its own best; 1e-3 was
        stable. The ``positive=True`` fit was well behaved at 5e-3 on the full
        (332, 795, 161) tensor (loss monotone decreasing). Always check
        ``info['losses']`` for a rising tail before trusting an unconstrained fit
        -- a diverged one is also rejected before the invariance step, which
        would otherwise fail obscurely inside ``torch.linalg.svd``.
    max_iter, min_iter : int
        ``Trainer(max_epochs=max_iter, min_epochs=min_iter)``. With
        ``batch_dim=None`` one epoch is exactly one full-batch gradient step.
        ``min_iter`` does DOUBLE DUTY: when ``min_std is None`` it is also the
        ``EarlyStopping`` patience (decompose.py:174-180), so upstream's default
        of 10 stops on the first 10-epoch plateau of a barely-started Adam run.
        Raised to 200 here. Do NOT set ``min_iter == max_iter`` to "train the
        full budget": that sets the patience to the whole run, disabling early
        stopping entirely, and a diverging fit will then run to completion.
        NOTE: upstream sets ``enable_checkpointing=False`` and Lightning's
        ``EarlyStopping`` does not restore best weights, so the returned model is
        the LAST iterate, not the best one -- ``info['losses'].argmin()`` is
        generally < ``n_epochs``. Keep ``min_iter`` small relative to the
        divergence timescale so the last iterate stays close to the best.
    n_folds : int
        Denominator of the internal block cross-validation split. Upstream's
        ``MaskedData.setup`` (data.py:107-130) carves validation blocks out of
        the training mask with ``fraction_test = 1/n_folds`` and excludes a
        ``(2*blocklength+1)`` buffer around each seed, so the retained training
        fraction is roughly ``exp(-(1/n_folds) * ((2*bl+1)/(bl+1))**ndim)`` --
        about 25% at upstream's ``n_folds=5`` and 50% at 10. Default raised to 10.
    blocklength : int
        Half-width of the internal CV blocks along every axis.
    weight_decay : float or None
        AdamW weight decay. ``None`` -> plain ``AdamW(params, lr, eps=1e-9)``.
    batch_prop : float
        Fraction of entries kept per gradient step (stochastic entry dropout).
        Keep at 1.0 unless you know you want it.
    min_std : float or None
        ``None`` (default) keeps the plain patience-based early stopping. A float
        switches upstream to a ``ReduceLROnPlateau`` schedule AND to an
        ``EarlyStopping`` with lightning's default patience of 3 -- much twitchier.
    invariance_L2, invariance_L3 : str or None
        Post-fit identifiability step, ``slicetca.invariance``. sliceTCA has a
        continuous group of reparameterizations that leave the reconstruction
        bit-identical, so with ``positive=False`` the individual components are
        NOT identifiable until this runs. ``L2`` fixes the between-/within-family
        degeneracy (``'orthogonality'``, ``'L2'``, ``'peaks'``, ``'skewness'``,
        ``'orthogonality_along_dim'``, ``'l2_orthogonality_along_dim'``); ``L3``
        fixes the within-family ``GL(R)`` degeneracy analytically (``'svd'``,
        ``'svd_per_component'``, ``'orthogonality'``). Both ``None`` (default)
        skips it. **Rejected outright under ``positive=True``** -- the invariance
        transformations are linear and do not commute with the ``torch.abs``
        positivity map, so they would change the reconstruction instead of
        preserving it (upstream's own notebook says to skip steps 2 and 3 for
        non-negative fits).
    invariance_max_iter, invariance_lr : int, float
        Passed to the L2 optimizer. Only kwargs in the intersection of every
        dispatch target are forwarded (see ``_INVARIANCE_SAFE_KWARGS``).
        COST WARNING: ``sgd_invariance`` deep-copies the components and builds a
        full autograd graph over one reconstructed tensor PER non-zero family on
        every iteration (iterative_invariance.py:52-55), so ONE invariance
        iteration costs roughly a forward+backward over the whole tensor -- the
        same order as one fitting epoch, times the number of non-zero families.
        Budget for it accordingly on large tensors. It does stop early once the
        last 100 losses have std < ``min_std``, and lowering this parameter is
        the first knob to reach for if the step dominates your wall clock.
    device : str
        ``'cpu'`` hard default -- upstream auto-detects CUDA/XPU, but no GPU
        partition is used anywhere in the driver repos and the env ships a
        CPU-only torch build.
    deterministic : bool
        ``False`` (default) seeds via ``lightning.pytorch.seed_everything`` here
        and passes ``seed=None`` downstream, so the run is reproducible WITHOUT
        ``Trainer(deterministic=True)``, which upstream would otherwise force
        (``deterministic=(seed is not None)``, decompose.py:210) and which raises
        on any op lacking a deterministic implementation. ``True`` opts back in.
    trainer_kwargs : dict or None
        Escape hatch forwarded verbatim to ``lightning.pytorch.Trainer``. We
        always merge in ``logger=False``: upstream never sets it, and its
        ``log_dict(..., logger=True)`` calls would otherwise write a
        ``lightning_logs/`` tree into the CWD (= the BIDS root under sbatch
        ``--chdir``). Do NOT pass ``deterministic``, ``max_epochs``,
        ``min_epochs``, ``callbacks``, ``accelerator``, ``strategy``,
        ``limit_*_batches``, ``enable_*`` , ``profiler`` or ``detect_anomaly``
        -- upstream already passes those and a duplicate is a ``TypeError``.
    random_state : int
        Seed for ``seed_everything`` / the upstream ``seed`` argument. Note the
        kernel convention is 42 while upstream's default is 7.
    mask : array-like of bool, broadcastable to data.shape, or None
        ``True`` = observed. ``None`` does NOT mean "no mask" downstream, so we
        always synthesize one: ``model.set_loss(mask)`` (decompose.py:225 ->
        decompositions.py:370) only tests ``mask is not None``, and the ``None``
        branch resolves to ``loss_fn_no_mask`` (decompositions.py:116-117), which
        IGNORES its mask argument entirely. The block-CV train/val masks that
        ``MaskedData`` builds are then silently discarded, ``val_loss`` becomes
        ``train_loss``, and early stopping monitors a quantity that is not held
        out. An explicit tensor (``np.isfinite(data)`` at minimum) is always passed.
    verbose : bool
        Log a one-line fit summary.

    Returns
    -------
    vectors : list of np.ndarray
        ``vectors[i]`` has shape ``(ranks[i], data.shape[i])`` -- the leading
        loading vectors of the family whose vector lives on axis ``i``.
    slices : list of np.ndarray
        ``slices[i]`` has shape ``(ranks[i], *[d for j, d in enumerate(shape)
        if j != i])`` -- the matching full slices, axes in increasing order.
        Reconstruction is ``sum_i sum_r outer(vectors[i][r], slices[i][r])``
        broadcast back into the original axis order; there is no bias term.
    info : dict
        ``'ranks'``; masked ``'r2'`` (centered) and ``'r2_uncentered'`` (the
        SVD-comparable one, since the model has no intercept); ``'mse_masked'``,
        ``'ss_res'``, ``'ss_tot'``, ``'ss_tot_uncentered'``;
        ``'r2_per_partition'`` (ndim,) -- NOT additive, the families overlap;
        ``'component_partition'`` / ``'component_index'`` /
        ``'component_r2_drop'`` (leave-one-out unique R^2 contribution per
        component); ``'losses'`` (one entry per validation epoch), ``'n_epochs'``,
        ``'converged'``, ``'early_stopped'``; ``'mask_fraction'``,
        ``'n_observed'``, ``'n_free_parameters'``; every EFFECTIVE hyperparameter;
        ``'components_preinvariance'`` (``None`` unless an invariance step ran);
        ``'slicetca_version'``; and ``'model'`` (the fitted module, on CPU).
    """
    # Validate BEFORE the heavy import so shape/rank mistakes are diagnosable in
    # any env, not only where torch+lightning+slicetca are installed.
    data = np.asarray(data)
    ndim = data.ndim
    ranks, shape = _validate(data, ranks, ndim)
    mask_np, n_obs, n_params = _prepare_mask(data, ranks, shape, ndim, mask)

    if positive and (invariance_L2 is not None or invariance_L3 is not None):
        raise ValueError(
            "run_slice_tca: invariance_L2/invariance_L3 require positive=False. "
            "The between- and within-family invariance transformations are "
            "LINEAR and do not commute with the torch.abs positivity map, so "
            "they would change the reconstruction instead of preserving it. "
            "Either pass positive=False, or leave both invariance_* as None."
        )

    if (invariance_L2 in _INVARIANCE_L2_NEEDS_ALL_RANKS_NONZERO
            and any(r == 0 for r in ranks)):
        raise ValueError(
            f"run_slice_tca: invariance_L2={invariance_L2!r} cannot be used with "
            f"ranks={tuple(ranks)} because a family has rank 0. That objective "
            "normalizes each family's reconstruction by its own norm, and "
            "upstream's construct_per_type emits an ALL-ZERO tensor for a "
            "zero-rank family, so it divides 0/0 and every parameter is NaN "
            "after ONE step -- which then dies inside torch.linalg.svd during "
            "the L3 step with a misleading 'non-finite values' error. Use "
            "invariance_L2='L2' (no normalization; verified to preserve the "
            "reconstruction to ~1e-6 here), or give every family a non-zero rank."
        )

    # Upstream's _build_trainer passes these to pl.Trainer explicitly
    # (decompose.py:190-211); a duplicate would be an opaque TypeError raised
    # deep inside Lightning, so reject it here with an actionable message.
    clash = sorted(set(trainer_kwargs or ()) & _TRAINER_RESERVED)
    if clash:
        raise ValueError(
            f"run_slice_tca: trainer_kwargs may not contain {clash} -- upstream "
            "already passes those to lightning.pytorch.Trainer "
            "(slicetca/run/decompose.py:190-211) and a duplicate keyword is a "
            "TypeError. Use the dedicated max_iter / min_iter / device / "
            "deterministic parameters of this function instead."
        )

    try:
        import torch
        import lightning.pytorch as pl
        import slicetca
        from slicetca.run import decompose
        from slicetca.invariance import invariance
    except ImportError as e:  # numba/matplotlib are pulled in transitively
        raise ImportError(
            "sliceTCA requires torch + lightning + numba + the slicetca package "
            "(the Aaronearlerichardson fork), which are installed ONLY in the "
            "dedicated 'slicetca_test' conda env (they are intentionally not "
            "lexical_pipeline dependencies). Run `conda activate slicetca_test` "
            "before invoking run_slice_tca. "
            f"Original import error: {e}"
        ) from e

    # float32 explicitly (see the `data` docstring entry).
    X = np.nan_to_num(np.asarray(data, dtype=np.float32),
                      nan=0.0, posinf=0.0, neginf=0.0)
    data_t = torch.from_numpy(np.ascontiguousarray(X))
    mask_t = torch.from_numpy(np.ascontiguousarray(mask_np))

    init = initialization or ('uniform-positive' if positive else 'uniform')

    # logger=False: upstream never sets it, so Lightning would create
    # lightning_logs/ in the CWD (the BIDS root, under sbatch --chdir).
    tk = {'logger': False}
    tk.update(trainer_kwargs or {})

    if deterministic:
        seed_arg = int(random_state)          # -> Trainer(deterministic=True)
    else:
        pl.seed_everything(int(random_state), workers=True)
        seed_arg = None                       # -> Trainer(deterministic=False)

    _, model = decompose(
        data_t, ranks,
        positive=bool(positive),
        initialization=init,
        learning_rate=float(learning_rate),
        max_iter=int(max_iter),
        min_iter=int(min_iter),
        min_std=min_std,
        mask=mask_t,                          # NEVER None -- see the `mask` docstring entry
        batch_dim=None,                       # -> MaskedData (block CV), not BatchedData
        batch_prop=float(batch_prop),
        weight_decay=weight_decay,
        n_folds=int(n_folds),
        blocklength=int(blocklength),
        seed=seed_arg,
        device=device,
        dtype=torch.float32,
        progress_bar=False,
        verbose=0,
        testing=False,
        # loss_function deliberately NOT passed: upstream builds a FRESH
        # nn.MSELoss(reduction='sum') per call, and set_loss() mutates
        # loss_fn.reduction to 'mean' IN PLACE when there is no mask
        # (decompositions.py:77) -- a shared object would be corrupted.
        **tk,
    )

    components_pre = None
    if invariance_L2 is not None or invariance_L3 is not None:
        # (positive=True was already rejected above, before the import.)
        # invariance() mutates the model in place -- snapshot first, and COPY:
        # get_components(numpy=True) ends in Tensor.numpy(), which SHARES storage
        # with the parameter, so without .copy() this "snapshot" is a live view
        # that mutates along with the model and always compares equal afterwards.
        components_pre = [[np.array(a, copy=True) for a in part]
                          for part in model.get_components(numpy=True)]
        # A diverged fit (too high a learning_rate) leaves non-finite factors.
        # svd_basis would then die inside torch.linalg.svd with an opaque
        # "input matrix contained non-finite values" LinAlgError, pointing at
        # the invariance step rather than at the real cause.
        if not all(np.isfinite(a).all() for part in components_pre for a in part):
            raise ValueError(
                "run_slice_tca: the fit produced non-finite factors, so the "
                "invariance step cannot run (it would fail inside "
                "torch.linalg.svd with a misleading error). The optimizer "
                f"diverged -- lower learning_rate (currently {learning_rate:g}; "
                "5e-3 is the upstream default and 1e-3 is a safe fallback), or "
                "check that the input tensor is reasonably scaled."
            )
        inv_kwargs = {'max_iter': int(invariance_max_iter),
                      'learning_rate': float(invariance_lr),
                      # min_std=0 disables upstream's early-convergence break.
                      # That break calls iterator.set_description(...) WITHOUT
                      # guarding on progress_bar (iterative_invariance.py:69 and
                      # :137), and with progress_bar=False `iterator` is a plain
                      # range -> AttributeError. Since std >= 0 always, a
                      # threshold of 0 means the branch can never be taken. Cost:
                      # the loop always runs the full invariance_max_iter.
                      'min_std': 0.0,
                      'verbose': False, 'progress_bar': False}
        assert set(inv_kwargs) <= _INVARIANCE_SAFE_KWARGS  # see the module constant
        invariance(model, L2=invariance_L2, L3=invariance_L3, **inv_kwargs)
        model.to('cpu')
        post = model.get_components(numpy=True)
        if not all(np.isfinite(a).all() for part in post for a in part):
            raise ValueError(
                "run_slice_tca: the invariance step produced non-finite "
                f"components (invariance_L2={invariance_L2!r}, "
                f"invariance_L3={invariance_L3!r}, ranks={tuple(ranks)}). The "
                "reconstruction from the raw fit was finite, so this is the "
                "invariance optimizer, not the fit. Try invariance_L2='L2', or "
                "lower invariance_lr."
            )

    # get_components(detach=...) has INVERTED semantics vs the parameter name
    # (decompositions.py:434-440), so always use numpy=True. It also applies the
    # positive_function, so the returned arrays reconstruct by plain outer
    # products with no further abs().
    # np.array(..., copy=True): Tensor.numpy() shares storage with the parameter,
    # so without this the returned arrays are live views into info['model'] and
    # would silently change if the caller touched the model afterwards.
    components = model.get_components(numpy=True)
    vectors = [np.array(components[i][0], copy=True) for i in range(ndim)]
    slices = [np.array(components[i][1], copy=True) for i in range(ndim)]

    info = _metrics(model, X, mask_np, ranks, ndim, n_obs, n_params, _to_numpy)
    # `losses` holds one entry per validation epoch, so a short curve means
    # EarlyStopping fired before max_iter.
    info['early_stopped'] = bool(info['n_epochs'] < int(max_iter))
    info['converged'] = bool(info['converged'] or info['early_stopped'])
    info.update({
        'positive': bool(positive), 'initialization': str(init),
        'learning_rate': float(learning_rate), 'max_iter': int(max_iter),
        'min_iter': int(min_iter), 'min_std': min_std,
        'n_folds': int(n_folds), 'blocklength': int(blocklength),
        'weight_decay': weight_decay, 'batch_prop': float(batch_prop),
        'device': str(device), 'deterministic': bool(deterministic),
        'dtype': 'float32', 'random_state': int(random_state),
        'invariance_L2': invariance_L2, 'invariance_L3': invariance_L3,
        'slicetca_version': str(getattr(slicetca, '__version__', '')),
        'components_preinvariance': components_pre,
        'model': model,
    })

    if verbose:
        logger.info(
            f"  sliceTCA ranks={tuple(ranks)} positive={bool(positive)}: "
            f"r2={info['r2']:.4f} (uncentered {info['r2_uncentered']:.4f}), "
            f"mse={info['mse_masked']:.4g}, epochs={info['n_epochs']}/{max_iter}, "
            f"converged~{info['converged']}, "
            f"mask={info['mask_fraction']:.1%} of entries"
        )

    return vectors, slices, info


def run_slice_tca_grid_search(data, max_ranks, min_ranks=None, sample_size=1,
                              fraction_test=0.1, train_blocklength=10,
                              test_blocklength=5, processes_grid=1,
                              checkpoint=None, device='cpu', random_state=42,
                              mask=None, verbose=True, **decompose_kwargs):
    """Sweep sliceTCA ranks against a block-held-out loss.

    Parameters
    ----------
    data : np.ndarray
        Same contract as :func:`run_slice_tca`.
    max_ranks : Sequence[int], len == data.ndim
        **INCLUSIVE** upper bound -- upstream does ``max_ranks = [i+1 for i in
        max_ranks]`` (grid_search.py:54), so ``max_ranks=(4, 4, 0)`` fits ranks
        0..4 on axes 0 and 1. That semantics is preserved rather than silently
        normalized, so this function's grid matches upstream's exactly.
    min_ranks : Sequence[int] or None
        Inclusive lower bound, default all zeros -- but an ALL-ZERO ``min_ranks``
        is rejected: upstream skips fitting at the all-zero grid point and then
        dereferences the never-bound ``model`` (grid_search.py:165-183), raising
        ``UnboundLocalError``. The all-zero point has R^2 == 0 by construction
        and does not need fitting, so set at least one entry to >= 1.
    sample_size : int
        Random restarts per grid point; the loss grid keeps them all on the last
        axis.
    fraction_test, train_blocklength, test_blocklength : float, int, int
        Passed to ``slicetca.block_mask`` to build the OUTER held-out split.
        Blocks are ``2*blocklength+1`` wide; ``train_blocklength`` must be >=
        ``test_blocklength``.
    processes_grid : int
        Grid points evaluated in parallel via ``ProcessPoolExecutor``. Each
        worker clones the full tensor AND gets its own torch thread pool, so
        oversubscription usually makes this slower -- prefer 1 plus a
        ``checkpoint``. (Upstream's ``processes_sample`` is deliberately not
        exposed: that code path is a serial ``map()``, grid_search.py:153.)
    checkpoint : str or None
        Path for upstream's resumable ``{ranks+seed: loss}`` pickle. It also
        writes a matplotlib ``.png`` alongside, so set ``MPLBACKEND=Agg`` on
        headless nodes.
    device, random_state, mask, verbose
        As in :func:`run_slice_tca`. Note that upstream passes an explicit
        per-point ``seed`` to ``decompose``, so EVERY grid point runs under
        ``Trainer(deterministic=True)`` -- the ``deterministic=False`` escape in
        :func:`run_slice_tca` is unavailable here.
    **decompose_kwargs
        Forwarded to each per-point ``decompose`` call (``positive``,
        ``learning_rate``, ``max_iter``, ``min_iter``, ``n_folds``, ...).
        ``initialization=None`` is resolved to ``'uniform-positive'`` /
        ``'uniform'`` by ``positive``, matching :func:`run_slice_tca` -- upstream
        has no None branch and raises ``Exception('Undefined initialization')``.

    Returns
    -------
    loss_grid : np.ndarray, shape rank_span + (sample_size,)
        Held-out loss, where ``rank_span[i] = max_ranks[i] + 1 - min_ranks[i]``
        and index ``j`` on axis ``i`` means rank ``min_ranks[i] + j``.
    seed_grid : np.ndarray, same shape, int
        The seed used at each point.
    info : dict
        ``'min_ranks'``, ``'max_ranks_inclusive'``, ``'rank_span'``,
        ``'best_ranks'`` (argmin of the sample-mean loss), ``'best_loss'``,
        ``'fraction_test'``, ``'train_blocklength'``, ``'test_blocklength'``,
        ``'mask_train_fraction'``, ``'mask_test_fraction'``, ``'sample_size'``,
        ``'initialization'`` (as resolved).
    """
    try:
        import torch
        import slicetca
        from slicetca.run import grid_search, block_mask
    except ImportError as e:
        raise ImportError(
            "sliceTCA requires torch + lightning + numba + the slicetca package "
            "(the Aaronearlerichardson fork), which are installed ONLY in the "
            "dedicated 'slicetca_test' conda env. Run "
            "`conda activate slicetca_test` before invoking "
            f"run_slice_tca_grid_search. Original import error: {e}"
        ) from e

    data = np.asarray(data)
    ndim = data.ndim
    if len(max_ranks) != ndim:
        raise ValueError(
            f"run_slice_tca_grid_search: len(max_ranks) must equal data.ndim "
            f"({ndim}), got {list(max_ranks)!r}."
        )
    if min_ranks is None:
        min_ranks = [0] * ndim
    if len(min_ranks) != ndim:
        raise ValueError(
            f"run_slice_tca_grid_search: len(min_ranks) must equal data.ndim "
            f"({ndim}), got {list(min_ranks)!r}."
        )
    if all(int(r) == 0 for r in min_ranks):
        raise ValueError(
            "run_slice_tca_grid_search: min_ranks is all zeros, which places the "
            "all-zero rank point in the grid. Upstream then never binds `model` "
            "and dereferences it (slicetca/run/grid_search.py:165-183) -> "
            "UnboundLocalError. Set at least one entry of min_ranks to >= 1, "
            "e.g. min_ranks=(1, 0, 0). The all-zero point has r2 == 0 by "
            "construction and does not need to be fitted."
        )
    if any(int(mx) < int(mn) for mx, mn in zip(max_ranks, min_ranks)):
        raise ValueError(
            f"run_slice_tca_grid_search: max_ranks {list(max_ranks)} is below "
            f"min_ranks {list(min_ranks)} on some axis. Note max_ranks is "
            "INCLUSIVE."
        )

    mask_np, _, _ = _prepare_mask(data, [0] * ndim, data.shape, ndim, mask)
    X = np.nan_to_num(np.asarray(data, dtype=np.float32),
                      nan=0.0, posinf=0.0, neginf=0.0)
    data_t = torch.from_numpy(np.ascontiguousarray(X))
    mask_t = torch.from_numpy(np.ascontiguousarray(mask_np))

    # Build the OUTER split ourselves so mask_train is never None: with
    # mask_train=None upstream's scoring call resolves to loss_fn_no_mask, which
    # IGNORES mask_test -- every grid point would then be scored on its own
    # TRAINING loss and the grid would be monotone in rank, i.e. useless.
    train_mask, test_mask = block_mask(
        dimensions=tuple(X.shape),
        train_blocks_dimensions=(int(train_blocklength),) * ndim,
        test_blocks_dimensions=(int(test_blocklength),) * ndim,
        fraction_test=float(fraction_test), exact=True, device='cpu')
    mask_train = train_mask & mask_t
    mask_test = test_mask & mask_t
    if int(mask_train.sum()) == 0 or int(mask_test.sum()) == 0:
        raise ValueError(
            "run_slice_tca_grid_search: the block split left an empty train or "
            "test mask. Lower `fraction_test`, lower `train_blocklength`/"
            "`test_blocklength`, or check that `mask` is not excluding almost "
            "everything."
        )

    # NOTE: do NOT put mask / seed / loss_function / testing / verbose /
    # progress_bar in here. Upstream's decompose_mp already passes every one of
    # them positionally-by-keyword to decompose (grid_search.py:169-172), so a
    # duplicate raises "TypeError: decompose() got multiple values for keyword
    # argument ...". Only `loss_function` is safe (decompose_mp pops it first).
    gs_kwargs = {'batch_dim': None, 'dtype': torch.float32, 'device': device,
                 'logger': False}
    gs_kwargs.update(decompose_kwargs)

    # Resolve initialization=None the same way run_slice_tca does. Upstream's
    # decompose has no None branch -- it compares the string against three
    # literals and raises 'Undefined initialization' on anything else
    # (core/decompositions.py:166), so forwarding a bare None kills every grid
    # point. Callers that mirror run_slice_tca's signature (which documents None
    # as "pick by `positive`") would otherwise hit this on the default.
    if gs_kwargs.get('initialization') is None:
        gs_kwargs['initialization'] = (
            'uniform-positive' if gs_kwargs.get('positive', True) else 'uniform')
    for bad in ('mask', 'seed', 'testing', 'verbose', 'progress_bar'):
        if bad in gs_kwargs:
            raise ValueError(
                f"run_slice_tca_grid_search: '{bad}' cannot be forwarded -- "
                "upstream's decompose_mp already supplies it to decompose "
                "(slicetca/run/grid_search.py:169-172) and a duplicate keyword "
                "is a TypeError. Use the dedicated `mask` / `random_state` / "
                "`verbose` parameters of this function instead."
            )

    loss_grid, seed_grid = grid_search(
        data_t,
        max_ranks=[int(r) for r in max_ranks],
        mask_train=mask_train, mask_test=mask_test,
        min_ranks=[int(r) for r in min_ranks],
        sample_size=int(sample_size),
        processes_sample=1,          # grid_search.py:153 is a serial map()
        processes_grid=int(processes_grid),
        seed=int(random_state), verbose=0, checkpoint=checkpoint,
        **gs_kwargs)

    loss_grid = np.asarray(loss_grid, dtype=np.float64)
    seed_grid = np.asarray(seed_grid)
    mean_loss = np.nanmean(loss_grid, axis=-1)
    flat = int(np.nanargmin(mean_loss))
    idx = np.unravel_index(flat, mean_loss.shape)
    best_ranks = tuple(int(min_ranks[i]) + int(idx[i]) for i in range(ndim))

    info = {
        'min_ranks': tuple(int(r) for r in min_ranks),
        'max_ranks_inclusive': tuple(int(r) for r in max_ranks),
        'rank_span': tuple(int(mean_loss.shape[i]) for i in range(ndim)),
        'best_ranks': best_ranks,
        'best_loss': float(mean_loss[idx]),
        'fraction_test': float(fraction_test),
        'train_blocklength': int(train_blocklength),
        'test_blocklength': int(test_blocklength),
        'mask_train_fraction': float(mask_train.float().mean()),
        'mask_test_fraction': float(mask_test.float().mean()),
        'sample_size': int(sample_size),
        'initialization': str(gs_kwargs['initialization']),
        'slicetca_version': str(getattr(slicetca, '__version__', '')),
    }

    if verbose:
        logger.info(
            f"  sliceTCA grid {info['rank_span']} x {int(sample_size)} samples: "
            f"best_ranks={best_ranks}, best_loss={info['best_loss']:.6g}, "
            f"train={info['mask_train_fraction']:.1%} "
            f"test={info['mask_test_fraction']:.1%} of entries"
        )

    return loss_grid, seed_grid, info


def _validate(data, ranks, ndim):
    """Shape/rank guards. Returns (ranks as a list of int, shape tuple)."""
    shape = tuple(data.shape)
    if ndim < 2:
        raise ValueError(
            f"run_slice_tca: data must have >= 2 axes, got shape {shape}. "
            "sliceTCA partitions each axis against the remaining ones; with one "
            "axis there is nothing to partition."
        )
    if np.isscalar(ranks) or isinstance(ranks, (int, np.integer)):
        raise ValueError(
            f"run_slice_tca: ranks must be a sequence of length data.ndim "
            f"({ndim}), got the scalar {ranks!r}. An int makes upstream dispatch "
            "to plain CP/TCA instead of sliceTCA "
            "(slicetca/run/decompose.py:144-147); use "
            "lexical_pipeline.decomposition.tca.run_tca for that. Pass one rank "
            "per axis, e.g. ranks=(3, 3, 0) for (trial, elec, time)."
        )
    ranks = [int(r) for r in ranks]
    if len(ranks) != ndim:
        raise ValueError(
            f"run_slice_tca: len(ranks) must equal data.ndim ({ndim}), got "
            f"{ranks!r}. A length-1 sequence also dispatches to plain CP/TCA "
            "upstream (slicetca/run/decompose.py:144-147)."
        )
    if any(r < 0 for r in ranks):
        raise ValueError(f"run_slice_tca: ranks must be non-negative, got {ranks}.")
    if all(r == 0 for r in ranks):
        raise ValueError(
            "run_slice_tca: all ranks are 0, so there is nothing to fit and the "
            "reconstruction is identically zero. Set at least one rank >= 1."
        )
    if any(d == 1 for d in shape):
        raise ValueError(
            f"run_slice_tca: data has a size-1 axis (shape {shape}). Upstream's "
            "_batch_loss calls X.squeeze() and mask.squeeze() "
            "(slicetca/core/decompositions.py:464), which drops that axis and "
            "then shape-mismatches against model.construct(). Drop the singleton "
            "axis (np.squeeze) and pass a correspondingly shorter `ranks`."
        )
    return ranks, shape


def _prepare_mask(data, ranks, shape, ndim, mask):
    """Build the boolean validity mask. Returns (mask, n_observed, n_params)."""
    finite = np.isfinite(data)
    if mask is None:
        mask_np = finite
    else:
        mask_np = np.broadcast_to(np.asarray(mask, dtype=bool), shape) & finite
    mask_np = np.ascontiguousarray(mask_np)

    n_obs = int(mask_np.sum())
    if n_obs == 0:
        raise ValueError(
            "run_slice_tca: the mask excludes every entry (data may be entirely "
            "non-finite). Check the caller's NaN handling and channel selection."
        )

    n_params = 0
    for i in range(ndim):
        if ranks[i]:
            slice_size = int(np.prod([d for j, d in enumerate(shape) if j != i]))
            n_params += ranks[i] * (shape[i] + slice_size)
    if n_params and n_obs < 10 * n_params:
        logger.warning(
            "  sliceTCA: only %d observed entries for %d free parameters "
            "(<10x) -- the fit is likely underdetermined.", n_obs, n_params)
    return mask_np, n_obs, n_params


def _metrics(model, X, mask_np, ranks, ndim, n_obs, n_params, to_numpy):
    """Masked R^2 and per-partition / per-component diagnostics.

    ``model.explained_variance`` is NOT used: it is misnamed (it returns the
    UNEXPLAINED fraction) and applies an ``out[out>1] = 1/out[out>1]`` clamp
    (decompositions.py:30-43) that silently folds catastrophic misfits back into
    [0, 1].
    """
    m = mask_np
    Xd = X.astype(np.float64)
    X_hat = to_numpy(model.construct()).astype(np.float64)

    ss_res = float((np.where(m, Xd - X_hat, 0.0) ** 2).sum())
    mu_obs = float(Xd[m].mean())
    ss_tot = float((np.where(m, Xd - mu_obs, 0.0) ** 2).sum())
    ss_tot_unc = float((np.where(m, Xd, 0.0) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    # Uncentered is the SVD-comparable quantity: sliceTCA has no intercept term.
    r2_unc = 1.0 - ss_res / ss_tot_unc if ss_tot_unc > 0 else np.nan

    # Per-partition R^2. NOT additive -- the families overlap in what they
    # explain, so these do not sum to r2.
    r2_partition = np.full(ndim, np.nan)
    for i in range(ndim):
        if ranks[i]:
            part = to_numpy(model.construct_single_partition(i)).astype(np.float64)
            r2_partition[i] = 1.0 - float(
                (np.where(m, Xd - part, 0.0) ** 2).sum()) / ss_tot
            del part

    # Leave-one-out unique contribution per component.
    comp_part, comp_idx, comp_drop = [], [], []
    for i in range(ndim):
        for k in range(ranks[i]):
            ck = to_numpy(model.construct_single_component(i, k)).astype(np.float64)
            ss_loo = float((np.where(m, Xd - (X_hat - ck), 0.0) ** 2).sum())
            comp_part.append(i)
            comp_idx.append(k)
            comp_drop.append((ss_loo - ss_res) / ss_tot)
            del ck

    losses = np.asarray(model.losses, dtype=np.float64)  # one per validation epoch
    n_epochs = int(losses.size)
    plateau = bool(losses.size >= 2 and losses[-2] != 0.0
                   and abs(losses[-1] - losses[-2]) / abs(losses[-2]) < 1e-4)

    return {
        'ranks': tuple(ranks),
        'r2': r2, 'r2_uncentered': r2_unc,
        'mse_masked': ss_res / n_obs,
        'ss_res': ss_res, 'ss_tot': ss_tot, 'ss_tot_uncentered': ss_tot_unc,
        'r2_per_partition': r2_partition,
        'component_partition': np.asarray(comp_part, dtype=int),
        'component_index': np.asarray(comp_idx, dtype=int),
        'component_r2_drop': np.asarray(comp_drop, dtype=float),
        'losses': losses,
        'n_epochs': n_epochs,
        'converged': bool(plateau),
        'early_stopped': False,  # refined by run_slice_tca, which knows max_iter
        'mask_fraction': n_obs / float(mask_np.size),
        'n_observed': int(n_obs),
        'n_free_parameters': int(n_params),
    }


def _to_numpy(x):
    """Detach a torch tensor (or pass an array-like) to a numpy array."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)
