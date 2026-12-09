import numpy as np

from src.data.normalize import fit_channel_stats, apply_channel_stats


def test_fit_and_apply_gives_zero_mean_unit_std_on_the_fitted_data():
    rng = np.random.default_rng(0)
    raw = rng.normal(loc=[1, 2, 3, 4, 5, 6, 7, 8, 9], scale=2.0, size=(50, 128, 9))

    mean, std = fit_channel_stats(raw)
    normalized = apply_channel_stats(raw, mean, std)

    assert mean.shape == (9,)
    assert std.shape == (9,)
    np.testing.assert_allclose(normalized.mean(axis=(0, 1)), 0.0, atol=1e-8)
    np.testing.assert_allclose(normalized.std(axis=(0, 1)), 1.0, atol=1e-8)


def test_apply_uses_the_given_stats_not_the_input_s_own():
    # applying train stats to a different (e.g. test/val) array must not
    # re-fit - this is what prevents leakage.
    train_raw = np.ones((10, 128, 9)) * 5.0
    other_raw = np.ones((4, 128, 9)) * 100.0

    mean, std = fit_channel_stats(train_raw)  # mean=5, std=0 -> guarded to 1
    normalized_other = apply_channel_stats(other_raw, mean, std)

    np.testing.assert_allclose(normalized_other, 95.0)
