import numpy as np

from lexical_pipeline.rerp.group import sign_flip_cluster


def test_saved_null_reproduces_cluster_p_without_changing_result():
    rng = np.random.default_rng(73)
    data = rng.normal(size=(12, 40))
    data[:, 12:20] += 1.4
    times = np.arange(40) / 128
    plain = sign_flip_cluster(data, times, n_perm=101)
    audit = sign_flip_cluster(data, times, n_perm=101, return_null=True)
    assert "null_max" not in plain
    np.testing.assert_array_equal(plain["sig_mask"], audit["sig_mask"])
    np.testing.assert_array_equal(plain["t_obs"], audit["t_obs"])
    assert plain["clusters"] == audit["clusters"]
    assert audit["null_max"].shape == (101,)
    assert audit["clusters"]
    for _, _, mass, p in audit["clusters"]:
        assert p == np.mean(audit["null_max"] >= mass)
