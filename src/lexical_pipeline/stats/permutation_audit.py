"""Optional, non-mutating audit of the installed ieeg temporal cluster test.

Keep the upstream computation intact, but retain every maximum-cluster null
draw and summaries of the permutation statistic before upstream discards it.
This adapter deliberately supports only trials x channels x time, axis=0,
ignore_adjacency=1. It never patches the installed scipy/ieeg modules.
"""
from types import FunctionType, SimpleNamespace
from threading import local

import numpy as np
from scipy import ndimage
from ieeg.calc import stats


def time_perm_cluster_audited(sig1, sig2, *, audit_callback, **kwargs):
    """Return the unchanged upstream result; callback(channel, record) per channel.

    Callbacks run in worker threads and must be thread safe. Records contain
    the exact upstream maximum-cluster draws (samples), observed statistic,
    permutation-statistic mean/SD/standardized mean, and pointwise p-values.
    The full statistic null is summarized, not retained. Channel-wise temporal
    correction does not correct across channels, tasks or phases.
    """
    if (sig1.ndim != 3 or kwargs.get('axis', 0) != 0
            or kwargs.get('ignore_adjacency') != 1):
        raise ValueError('Audit requires trials x channels x time, axis=0, '
                         'ignore_adjacency=1')
    upstream = stats.time_perm_cluster
    state = local()
    channels = {sig1[:, i, :].__array_interface__['data'][0]: i
                for i in range(sig1.shape[1])}
    if len(channels) != sig1.shape[1]:
        raise ValueError('Audit requires distinct channel memory views')

    def permutation_test(data, *args, **kw):
        result = stats.st.permutation_test(data, *args, **kw)
        channel = channels[data[0].__array_interface__['data'][0]]
        null = result.null_distribution
        mean = np.mean(null, axis=0)
        sd = np.std(null, axis=0, ddof=1)
        sem = sd / np.sqrt(len(null))
        standardized = np.divide(mean, sem, out=np.full_like(mean, np.nan),
                                 where=sem > 0)
        state.record = dict(channel=channel, observed_statistic=result.statistic,
                            pointwise_pvalues=result.pvalue,
                            statistic_null_mean=mean, statistic_null_sd=sd,
                            statistic_null_mean_over_sem=standardized,
                            n_permutations=len(null))
        return result

    def time_cluster(act, perm, p_val=None, tails=1, ignore=None):
        # Match the installed ieeg convention exactly, including its background
        # label handling. A separate regression checks this against the output.
        footprint = stats.make_structure(act.ndim, ignore)
        perm_footprint = np.stack((np.zeros_like(footprint), footprint,
                                   np.zeros_like(footprint)))
        labels = ndimage.label(perm, perm_footprint)[0]
        _, first, counts = np.unique(labels, return_index=True, return_counts=True)
        rows = np.unravel_index(first, labels.shape)[0]
        maximum = np.zeros(len(perm), dtype=np.int64)
        for row in np.unique(rows):
            maximum[row] = np.max(counts[rows == row])
        record = state.record
        record['cluster_null_max_size'] = maximum
        channel = record.pop('channel')
        audit_callback(channel, record)
        return stats.time_cluster(act, perm, p_val, tails, ignore)

    # Clone the function with private globals to observe the exact upstream
    # calls. RNG, baseline reshaping, channel scheduling and inference stay
    # inside upstream, avoiding an independent statistical implementation.
    namespace = dict(upstream.__globals__)
    namespace['st'] = SimpleNamespace(permutation_test=permutation_test)
    namespace['time_cluster'] = time_cluster
    audited = FunctionType(upstream.__code__, namespace, upstream.__name__,
                           upstream.__defaults__, upstream.__closure__)
    audited.__kwdefaults__ = upstream.__kwdefaults__
    return audited(sig1, sig2, **kwargs)
