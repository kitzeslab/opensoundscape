"""Tests for MSRP localization functions (updated API)

These tests verify the updated API surface for MSRP functions:
- SearchMap class creation and time-interval computation
- compute_msrp(signals, search_map, freq_low, freq_high, cc_filter, aggregation_fn)
  returns a pd.Series indexed by grid-point tuples
- localize(signals, search_map, ...) returns a dict with 'location' and 'max_power'
  and includes 'power_map' and 'search_map' when keep_maps=True

The tests use small synthetic signals so they run quickly and focus on API correctness
and basic integration rather than high-precision localization.
"""

import numpy as np
import pandas as pd
import pytest

from opensoundscape.localization import msrp


@pytest.fixture()
def simple_receiver_positions_df():
    """Return a small DataFrame of 4 receiver positions (2D) with receiver IDs as index."""
    coords = pd.DataFrame(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
        columns=["x", "y"],
        index=["r0", "r1", "r2", "r3"],
    )
    return coords


@pytest.fixture()
def tiny_signals():
    """Create tiny synchronized signals for 4 receivers (dict of numpy arrays)

    Signals are short (256 samples) random noise; these tests only check API
    behavior not accurate localization.
    """
    rng = np.random.RandomState(0)
    sig_len = 256
    signals = {f"r{i}": rng.normal(0, 1, sig_len) for i in range(4)}
    return signals, 8000


@pytest.fixture()
def synthetic_3d():
    """Create 3D receiver positions, synthetic signals, and true source for tests."""
    rec_pos = pd.DataFrame(
        {
            "x": [0.0, 8.0, 15.0, -5.0],
            "y": [0.0, -2.0, 10.0, 12.0],
            "z": [0.0, 1.0, 2.0, 3.0],
        },
        index=["r0", "r1", "r2", "r3"],
    )

    source = np.array([3.5, 7.2, 1.1])
    speed_of_sound = 343.0
    sample_rate = 16000
    duration = 0.2
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    freq = 2000.0
    rng = np.random.RandomState(0)
    signals = {}
    for rid, row in rec_pos.iterrows():
        dist = np.linalg.norm(row.values - source)
        delay = dist / speed_of_sound
        center = delay + 0.05
        pulse = np.exp(-((t - center) ** 2) / (2 * (0.0015**2))) * np.sin(
            2 * np.pi * freq * (t - center)
        )
        pulse += rng.normal(0, 0.001, size=pulse.shape)
        signals[rid] = pulse

    return signals, rec_pos, source, sample_rate


@pytest.fixture()
def synthetic_2d():
    """Create 2D receiver positions (x,y), synthetic signals, and true source for tests."""
    rec_pos = pd.DataFrame(
        [[0.0, 0.0], [12.0, -3.0], [18.0, 9.0], [-6.0, 14.0]],
        columns=["x", "y"],
        index=["r0", "r1", "r2", "r3"],
    )

    source = np.array([4.3, 5.7])
    speed_of_sound = 343.0
    sample_rate = 16000
    duration = 0.2
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    freq = 1600.0
    rng = np.random.RandomState(1)
    signals = {}
    for rid, row in rec_pos.iterrows():
        dist = np.linalg.norm(row.values - source)
        delay = dist / speed_of_sound
        center = delay + 0.05
        pulse = np.exp(-((t - center) ** 2) / (2 * (0.0015**2))) * np.sin(
            2 * np.pi * freq * (t - center)
        )
        pulse += rng.normal(0, 0.001, size=pulse.shape)
        signals[rid] = pulse

    return signals, rec_pos, source, sample_rate


def test_searchmap_and_time_intervals(simple_receiver_positions_df):
    """Test SearchMap creation and time-interval precomputation (no errors)."""
    receiver_positions = simple_receiver_positions_df
    sample_rate = 8000

    # create a SearchMap with 1m resolution and margin 0
    smap = msrp.SearchMap(
        receiver_positions=receiver_positions,
        sample_rate=sample_rate,
        resolution=5.0,
        margin=0,
        speed_of_sound=343,
        compute_time_intervals=True,
    )

    # SearchMap should have search_points DataFrame and time_delay_min/max DataFrames
    assert hasattr(smap, "search_points")
    assert hasattr(smap, "time_delay_min") and hasattr(smap, "time_delay_max")

    # time_delay DataFrames use coordinate tuples as the index; verify they
    # correspond to the search_points coordinates
    search_point_tuples = [tuple(row) for row in smap.search_points.values]
    assert list(smap.time_delay_min.index) == search_point_tuples
    assert list(smap.time_delay_max.index) == search_point_tuples


def test_compute_msrp_returns_series(simple_receiver_positions_df, tiny_signals):
    """Test compute_msrp signature and return type."""
    receiver_positions = simple_receiver_positions_df
    signals, sr = tiny_signals

    smap = msrp.SearchMap(
        receiver_positions=receiver_positions,
        sample_rate=sr,
        resolution=5.0,
        margin=0,
        compute_time_intervals=True,
    )

    # compute SRP (we don't expect a specific localization here)
    power_map = msrp.compute_msrp(
        signals=signals,
        search_map=smap,
        freq_low=None,
        freq_high=None,
        cc_filter="phat",
        aggregation_fn=np.sum,
    )

    # Should return a pandas Series indexed by grid-point coordinate tuples
    assert isinstance(power_map, pd.Series)
    assert all(isinstance(idx, tuple) for idx in power_map.index)
    assert power_map.size == len(smap.search_points)


def test_localize_api_and_keep_maps(simple_receiver_positions_df, tiny_signals):
    """Test localize() returns expected dict keys and attaches maps when requested."""
    receiver_positions = simple_receiver_positions_df
    signals, sr = tiny_signals

    smap = msrp.SearchMap(
        receiver_positions=receiver_positions,
        sample_rate=sr,
        resolution=5.0,
        margin=0,
        compute_time_intervals=True,
    )

    out = msrp.localize(
        signals=signals,
        search_map=smap,
        freq_low=None,
        freq_high=None,
        keep_maps=True,
        cc_filter="phat",
        aggregation_fn=np.sum,
        convex_hull_margin=0,
        detrend=True,
    )

    # Basic contract: must contain 'location' and 'max_power'
    assert isinstance(out, dict)
    assert "location" in out and "max_power" in out

    # When keep_maps=True we also expect 'power_map' and 'search_map'
    assert "power_map" in out and "search_map" in out

    # location should be one of the search point coordinate tuples
    assert out["location"] in list(smap.time_delay_min.index)


def test_localize_invalid_inputs_raises(simple_receiver_positions_df, tiny_signals):
    """Test that localize validates required input types (basic checks)."""
    receiver_positions = simple_receiver_positions_df
    signals, sr = tiny_signals

    smap = msrp.SearchMap(
        receiver_positions=receiver_positions,
        sample_rate=sr,
        resolution=5.0,
        margin=0,
        compute_time_intervals=True,
    )

    # signals must be a dict
    with pytest.raises(Exception):
        msrp.localize(
            signals=[1, 2, 3],
            search_map=smap,
            freq_low=None,
            freq_high=None,
        )

    # search_map must be a SearchMap-like object
    with pytest.raises(Exception):
        msrp.localize(
            signals=signals,
            search_map=object(),
            freq_low=None,
            freq_high=None,
        )


def test_localize_synthetic_recovers_position():
    """Synthetic 3D test: non-square grid and non-equal source coords

    Create four receivers on an irregular (non-square) layout with z values,
    synthesize short time-delayed pulses at each receiver for a source at a
    non-equal (x,y,z) location, run `msrp.localize` and assert the estimated
    location is within a small radius of the true source.
    """
    # receiver positions (non-square, 3D)
    rec_pos = pd.DataFrame(
        {
            "x": [0.0, 8.0, 15.0, -5.0],
            "y": [0.0, -2.0, 10.0, 12.0],
            "z": [0.0, 1.0, 2.0, 3.0],
        },
        index=["r0", "r1", "r2", "r3"],
    )

    # true source (non-equal coordinates)
    source = np.array([3.5, 7.2, 1.1])

    speed_of_sound = 343.0
    sample_rate = 16000
    duration = 0.2
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    # synthesize a Gaussian-modulated tone arriving at appropriate delays
    freq = 2000.0
    signals = {}
    for rid, row in rec_pos.iterrows():
        dist = np.linalg.norm(row.values - source)
        delay = dist / speed_of_sound
        # center the pulse at delay + 0.05s to avoid 0 index
        center = delay + 0.05
        pulse = np.exp(-((t - center) ** 2) / (2 * (0.0015**2))) * np.sin(
            2 * np.pi * freq * (t - center)
        )
        # small noise
        pulse += np.random.RandomState(0).normal(0, 0.001, size=pulse.shape)
        signals[rid] = pulse

    # create search map with moderate resolution (non-square extent will be implicit)
    smap = msrp.SearchMap(
        receiver_positions=rec_pos,
        sample_rate=sample_rate,
        resolution=0.5,
        margin=5.0,
        compute_time_intervals=True,
    )

    out = msrp.localize(
        signals=signals,
        search_map=smap,
        freq_low=500,
        freq_high=4000,
        keep_maps=True,
        cc_filter="phat",
        aggregation_fn=np.sum,
        convex_hull_margin=0,
        detrend=True,
    )

    estimated = np.array(out["location"])

    # Allow a tolerance that accounts for grid discretization (1m resolution)
    tol = 1.6
    error = np.linalg.norm(estimated - source)
    assert error <= tol, f"Localization error {error:.2f}m exceeds tolerance {tol}m"


def test_localize_synthetic_2d_recovers_position(synthetic_2d):
    """Test 2D localization recovers XY location within tolerance."""
    signals, rec_pos, source, sample_rate = synthetic_2d

    smap = msrp.SearchMap(
        receiver_positions=rec_pos,
        sample_rate=sample_rate,
        resolution=0.5,
        margin=5.0,
        compute_time_intervals=True,
    )

    out = msrp.localize(
        signals=signals,
        search_map=smap,
        freq_low=400,
        freq_high=3000,
        keep_maps=True,
        cc_filter="phat",
        aggregation_fn=np.sum,
        convex_hull_margin=0,
        detrend=True,
    )

    estimated = np.array(out["location"])

    # only compare x,y for 2D
    est_xy = estimated[:2]
    error = np.linalg.norm(est_xy - source)
    tol = 1.6
    assert error <= tol, f"2D localization error {error:.2f}m exceeds tolerance {tol}m"


# ---------- vectorized implementation, pair normalization, peak extraction ----------


def _scalar_time_delay_intervals(rec, grid, sr, c, resolution):
    """Straightforward per-cell, per-pair reference implementation of the
    gradient-based accumulation limits (eqs 9, 12-14) used to check the
    vectorized compute_time_delay_intervals"""
    import itertools

    ids = list(rec.index)
    out_min, out_max = {}, {}
    for a, b in itertools.permutations(ids, 2):
        lo, hi = [], []
        for g in grid.values:
            ra, rb = rec.loc[a].values, rec.loc[b].values
            da, db = np.linalg.norm(g - ra) + 1e-6, np.linalg.norm(g - rb) + 1e-6
            grad = ((g - rb) / db - (g - ra) / da) / c
            mag = np.linalg.norm(grad)
            theta = np.pi / 2 if len(g) < 3 else np.arccos(grad[2] / mag)
            phi = np.arctan2(grad[1], grad[0])
            eps = 1e-12
            d = (
                0.5
                * resolution
                * min(
                    1 / abs(np.cos(phi) * np.sin(theta) + eps),
                    1 / abs(np.sin(phi) * np.sin(theta) + eps),
                    1 / abs(np.cos(theta) + eps),
                )
            )
            center = (db - da) / c
            lo.append(np.round((center - mag * d) * sr))
            hi.append(np.round((center + mag * d) * sr))
        out_min[(a, b)], out_max[(a, b)] = lo, hi
    return pd.DataFrame(out_min), pd.DataFrame(out_max)


@pytest.mark.parametrize("fixture_name", ["synthetic_2d", "synthetic_3d"])
def test_vectorized_intervals_match_scalar_reference(fixture_name, request):
    _, rec_pos, _, sr = request.getfixturevalue(fixture_name)
    smap = msrp.SearchMap(
        rec_pos, sr, resolution=2.0, margin=2.0, compute_time_intervals=True
    )
    assert len(smap.search_points) > 20
    ref_min, ref_max = _scalar_time_delay_intervals(
        rec_pos, smap.search_points, sr, 343.0, 2.0
    )
    np.testing.assert_array_equal(smap.time_delay_min.to_numpy(), ref_min.to_numpy())
    np.testing.assert_array_equal(smap.time_delay_max.to_numpy(), ref_max.to_numpy())


@pytest.mark.parametrize("normalize_pairs", [False, True])
@pytest.mark.parametrize(
    "agg,callable_equiv",
    [
        ("sum", lambda v: float(np.sum(v))),
        ("mean", lambda v: float(np.mean(v))),
    ],
)
def test_fast_aggregation_matches_python_loop(
    synthetic_2d, agg, callable_equiv, normalize_pairs
):
    """cumulative-sum fast path == generic callable (python loop) path"""
    signals, rec_pos, _, sr = synthetic_2d
    smap = msrp.SearchMap(rec_pos, sr, resolution=3.0, margin=0)
    kw = dict(freq_low=400, freq_high=3000, normalize_pairs=normalize_pairs)
    fast = msrp.compute_msrp(signals, smap, aggregation_fn=agg, **kw)
    slow = msrp.compute_msrp(signals, smap, aggregation_fn=callable_equiv, **kw)
    np.testing.assert_allclose(fast.values, slow.values, rtol=1e-6, atol=1e-6)


def test_pair_max_matches_python_loop(synthetic_2d):
    signals, rec_pos, _, sr = synthetic_2d
    smap = msrp.SearchMap(rec_pos, sr, resolution=3.0, margin=0)
    kw = dict(freq_low=400, freq_high=3000)
    fast = msrp.compute_msrp(signals, smap, aggregation_fn="pair_max", **kw)

    # reference: mean over pairs of max envelope within each window
    import itertools
    from scipy.signal import hilbert
    from opensoundscape.signal_processing import gcc

    n = len(next(iter(signals.values())))
    pairs = list(itertools.combinations(signals.keys(), 2))
    env = {
        p: np.abs(hilbert(gcc(signals[p[1]], signals[p[0]], "phat", (400, 3000), sr)))
        for p in pairs
    }
    expected = []
    for g in range(len(smap.search_points)):
        vals = []
        for p in pairs:
            lo = int(smap.time_delay_min[p].iloc[g]) + n - 1
            hi = int(smap.time_delay_max[p].iloc[g]) + n - 1
            if hi >= lo and hi >= 0 and lo <= len(env[p]) - 1:
                vals.append(env[p][max(lo, 0) : min(hi, len(env[p]) - 1) + 1].max())
        expected.append(np.mean(vals) if vals else 0.0)
    np.testing.assert_allclose(fast.values, expected, rtol=1e-5, atol=1e-6)


def test_normalize_envelopes_robust_zscore():
    rng = np.random.default_rng(0)
    env = np.abs(rng.normal(size=(3, 5000))) * np.array([[1.0], [10.0], [0.1]])
    env[1, 100] = 1e6  # a huge outlier must not change the scale of that row
    z = msrp.normalize_envelopes(env)
    np.testing.assert_allclose(np.median(z, axis=1), 0, atol=1e-9)
    mad = 1.4826 * np.median(np.abs(z - np.median(z, axis=1, keepdims=True)), axis=1)
    np.testing.assert_allclose(mad, 1, rtol=1e-6)


def test_pair_normalization_equalizes_pair_scale(synthetic_2d):
    """with the unfiltered 'cc' filter pair scale follows signal amplitude; z-scoring removes it"""
    signals, rec_pos, source, sr = synthetic_2d
    scaled = dict(signals)
    scaled["r0"] = scaled["r0"] * 1000  # one receiver is much louder
    smap = msrp.SearchMap(rec_pos, sr, resolution=1.0, margin=0)
    kw = dict(freq_low=400, freq_high=3000, cc_filter="cc", aggregation_fn="sum")
    raw = msrp.compute_msrp(scaled, smap, normalize_pairs=False, **kw)
    norm = msrp.compute_msrp(scaled, smap, normalize_pairs=True, **kw)
    err_norm = np.linalg.norm(np.array(norm.idxmax()) - source)
    err_raw = np.linalg.norm(np.array(raw.idxmax()) - source)
    assert err_norm <= 1.6
    assert err_norm <= err_raw


def test_find_peaks_separated_and_ordered():
    xs, ys = np.meshgrid(np.arange(0, 60.0), np.arange(0, 60.0))
    pts = np.c_[xs.ravel(), ys.ravel()]
    power = (
        np.exp(-((pts - [15, 15]) ** 2).sum(1) / 8) * 1.0
        + np.exp(-((pts - [40, 45]) ** 2).sum(1) / 8) * 0.6
        + np.random.default_rng(0).normal(0, 0.01, len(pts))
    )
    pm = pd.Series(power, index=pd.MultiIndex.from_arrays([pts[:, 0], pts[:, 1]]))
    peaks = msrp.find_peaks(pm, n_peaks=2, min_separation=10)
    assert len(peaks) == 2
    assert peaks["power"].is_monotonic_decreasing
    np.testing.assert_allclose(peaks["location"].iloc[0], (15, 15), atol=1)
    np.testing.assert_allclose(peaks["location"].iloc[1], (40, 45), atol=1)
    # min_zscore drops weak/noise peaks
    assert len(msrp.find_peaks(pm, n_peaks=10, min_separation=10, min_zscore=20)) == 2
    # every returned pair of peaks is at least min_separation apart
    locs = np.array(list(msrp.find_peaks(pm, n_peaks=6, min_separation=10)["location"]))
    d = np.linalg.norm(locs[:, None] - locs[None], axis=2) + np.eye(len(locs)) * 1e9
    assert d.min() > 10


def test_localize_returns_peaks_and_null_pvalue(synthetic_2d):
    signals, rec_pos, source, sr = synthetic_2d
    smap = msrp.SearchMap(rec_pos, sr, resolution=1.0, margin=5.0)
    out = msrp.localize(
        signals,
        smap,
        freq_low=400,
        freq_high=3000,
        n_peaks=3,
        n_null=20,
        random_state=0,
    )
    peaks = out["peaks"]
    assert {"location", "power", "zscore", "p_value"} <= set(peaks.columns)
    assert peaks["location"].iloc[0] == out["location"]
    assert peaks["p_value"].iloc[0] <= 0.1  # real source: peak beats decohered null

    # noise-only signals: the peak should not be significant
    rng = np.random.default_rng(5)
    noise = {k: rng.normal(size=len(v)) for k, v in signals.items()}
    out_n = msrp.localize(
        noise, smap, freq_low=400, freq_high=3000, n_null=40, random_state=0
    )
    assert out_n["peaks"]["p_value"].iloc[0] > 0.05


def test_subset_does_not_modify_parent_tables(synthetic_2d):
    _, rec_pos, _, sr = synthetic_2d
    smap = msrp.SearchMap(rec_pos, sr, resolution=2.0, margin=2.0)
    n_cells, shape = len(smap.search_points), smap.time_delay_min.shape
    sub = smap.subset(["r0", "r1", "r2"], margin=0)
    assert len(smap.search_points) == n_cells and smap.time_delay_min.shape == shape
    assert len(sub.search_points) <= n_cells
    assert sub.time_delay_min.shape == (len(sub.search_points), 3)
    assert list(sub.time_delay_min.index) == [
        tuple(r) for r in sub.search_points.values
    ]


if __name__ == "__main__":
    pytest.main([__file__])
