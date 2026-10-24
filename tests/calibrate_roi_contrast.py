"""Reproducible model-conditional calibration; writes JSON outside the repository."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from lexical_pipeline.stats.roi_contrast import token_label_plan, directional_ranks, combine_roi
from lexical_pipeline.stats.window_mean import assigned_welch


def run(repetitions=200, permutations=499, seed=227):
    rng = np.random.default_rng(seed)
    labels = np.array([0]*40+[1]*40, dtype=bool)
    subjects = np.repeat(np.arange(5), 4)
    scenarios = ['null', 'opposite', 'sparse_positive', 'diffuse_positive', 'mixed']
    counts = {s: {m: {d: 0 for d in ['NwWd', 'WdNw']} for m in ['method1', 'method3']} for s in scenarios}
    invalid = 0
    for i in range(repetitions):
        plan = token_label_plan(labels, n_perm=permutations, seed=seed+i)
        # Shared items, subject correlation and a label-independent fixed mask.
        noise = (rng.normal(size=(80, 1))*.6 +
                 np.repeat(rng.normal(size=(80, 5))*.5, 4, axis=1) + rng.normal(size=(80, 20)))
        missing = rng.random((80, 20)) < .12
        noise[missing] = np.nan
        effects = {'null': np.zeros(20), 'opposite': np.full(20, -1.),
                   'sparse_positive': np.r_[np.full(3, 2.), np.zeros(17)],
                   'diffuse_positive': np.full(20, .45), 'mixed': np.tile([1., -1.], 10)}
        for scenario in scenarios:
            t = assigned_welch(noise+labels[:, None]*effects[scenario], plan)['statistic']
            for direction, p in directional_ranks(t).items():
                for method, result in combine_roi(p, subjects).items():
                    if result['status'] != 'ok': invalid += 1
                    counts[scenario][method][direction] += int(result['p_raw'] <= .05)
    report = {}
    for scenario, methods in counts.items():
        report[scenario] = {}
        for method, directions in methods.items():
            report[scenario][method] = {}
            for direction, count in directions.items():
                ci = binomtest(count, repetitions).proportion_ci()
                report[scenario][method][direction] = dict(rejections=count, rate=count/repetitions,
                                                          binomial_95_ci=[ci.low, ci.high])
    # Calibration is a bounded diagnostic, not a proof of arbitrary composite-null validity.
    passed = invalid == 0 and all(report['null'][m][d]['binomial_95_ci'][0] <= .05
                                 for m in counts['null'] for d in counts['null'][m])
    passed &= all(report['opposite'][m]['NwWd']['rejections'] == 0 for m in counts['null'])
    return dict(status='PASS' if passed else 'FAIL', seed=seed, repetitions=repetitions,
                permutations=permutations, invalid=invalid, scenarios=report,
                limitation='Independent-of-label missingness under the all-null exchangeable model only; no validation of actual behavioral selection, lexical confounds or arbitrary directional composite null.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    report = run()
    Path(args.out).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    if report['status'] != 'PASS': raise SystemExit(1)
