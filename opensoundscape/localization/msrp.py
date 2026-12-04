"""MSRP (Modified Steered Response Power) localization algorithm

This module contains Python translations of the MSRP localization functions
originally implemented in Matlab by Tim Huang, then in R by Richard Hedley (locaR package)

#TODO: refactor to use list of (x,y,z) positions instead of requiring cubic grid

Potential future addition: MSRP + TDOA least-squares refinement ("hybrid")
    MSRP is robust to noise and can return multiple sources, but its accuracy is limited
    by the grid resolution. TDOA least squares (`localization_algorithms.least_squares_localize`)
    can be accurate to well below the grid resolution, but needs a reasonable starting point
    and correct delay picks; one wrong GCC peak can pull the solution far off. A hybrid
    would combine them for each peak returned by `localize()` (`out["peaks"]`):

    1. Take the MSRP peak location as the starting point x0.
    2. For each receiver pair (reference receiver = e.g. the nearest/loudest one), predict
       the TDOA at x0 and pick the GCC maximum only within a narrow window around that
       prediction (about the delay uncertainty of the grid cell, e.g. a few ms), rather
       than over all physically possible delays.
    3. Run least squares from x0 on those constrained TDOAs (optionally a robust loss), and
       report the refined location along with its residuals as a quality measure.
    4. Fall back to the MSRP location if the refined solution is far from x0 or residuals
       are large.

    Constraining the picks to the MSRP-predicted window is essential: refining against
    unconstrained TDOA picks just reproduces the TDOA-only solution, including its failures.
    The hybrid is not implemented yet; it should be validated against recordings with known
    source positions before being added.
"""

import itertools
import numpy as np
import pandas as pd
import torch
from scipy import signal as scipy_signal
from opensoundscape.signal_processing import gcc
from scipy.spatial import ConvexHull


class SearchMap:
    """
    Class for creating a grid of points for localizing sound events with methods that use a grid search approach.
    """

    def __init__(
        self,
        receiver_positions,  # refactor to df {receiver_id|position}
        sample_rate,
        resolution,
        margin=0,
        speed_of_sound=343,
        compute_time_intervals=True,
    ):
        """
        Initialize a SearchMap object with a cubic grid of points for localizing sound events.
        Args:
            recorder_positions: DataFrame with columns [x,y,(z)] for each receiver's position in meters
            sample_rate: sample rate of the audio in Hz.
            resolution: resolution of the grid in meters. Default is 1.
            margin: margin around the convex hull of the grid in meters. Will only attempt to localize events that are inside the grid + margin.
                    A negative margin will shrink the grid. Default is 0.
            speed_of_sound: speed of sound in meters per second. Default is 343 m/s.
            compute_time_intervals: whether to pre-compute time-delay intervals for each point in the grid. Default is True.
        """
        self.receiver_positions = receiver_positions
        self.sample_rate = sample_rate
        self.resolution = resolution
        self.margin = margin
        self.dimensions = self.receiver_positions.shape[1]  # 2d or 3d spatial grid
        self.speed_of_sound = speed_of_sound
        self._make_grid()  # creates self.search_points list of coordinates

        if compute_time_intervals:
            self._make_time_intervals()
        else:
            self.time_delay_min = None
            self.time_delay_max = None

    def _make_grid(self, filter_to_convex_hull=True):
        """
        Create a grid of points for localizing sound events
        Returns:
            grid: a list of [x,y] or [x,y,z] positions of each point in the grid
        """

        # make a grid of all the points between the min and max possible coordinates of the recorder positions
        x = np.arange(
            np.floor(np.min(self.receiver_positions.iloc[:, 0])) - self.margin,
            np.ceil(np.max(self.receiver_positions.iloc[:, 0])) + self.margin,
            self.resolution,
        )
        y = np.arange(
            np.floor(np.min(self.receiver_positions.iloc[:, 1])) - self.margin,
            np.ceil(np.max(self.receiver_positions.iloc[:, 1])) + self.margin,
            self.resolution,
        )

        if self.dimensions == 2:
            search_points = np.array(np.meshgrid(x, y)).T.reshape(-1, 2)
        else:
            z = np.arange(
                np.floor(np.min(self.receiver_positions.iloc[:, 2])) - self.margin,
                np.ceil(np.max(self.receiver_positions.iloc[:, 2])) + self.margin,
                self.resolution,
            )

            search_points = np.array(np.meshgrid(x, y, z)).T.reshape(-1, 3)

        if filter_to_convex_hull:
            search_points = filter_points_to_convex_hull(
                search_points, self.receiver_positions, self.margin
            )

        self.search_points = pd.DataFrame(
            search_points, columns=self.receiver_positions.columns
        )

    def subset(self, receivers, margin=0):
        """
        Create a copy of the SpatialGrid, filtering search grid to the convex hull of a subset of receivers.

        Args:
            receivers: list of receiver ids to retain
        Returns:
            subset: SpatialGrid object for the reduced search grid
        """
        import copy

        # shallow copy: the (large) full-array time-delay tables are not duplicated;
        # the subset's own search points and tables are assigned below
        subset_grid = copy.copy(self)

        # what do we do when there are pairs in the opposite order?

        # find indices of receiver pairs in the original grid
        # and create list of indices for [pairs of receiver indices]
        rec_pairs = list(itertools.combinations(receivers, 2))

        receiver_positions = self.receiver_positions.loc[receivers].values

        if self.dimensions == 2:
            hull = ConvexHull(receiver_positions[:, :2])
        else:
            hull = ConvexHull(receiver_positions)

        # only keep the points that are inside the convex hull of the recorder positions
        # hull.equations is the equation of the hyperplane of each face of the convex hull
        # apply the equation of each face to the grid points to check if they are inside the convex hull
        eps = 1e-6
        # add a small epsilon to the margin to ensure that points on the edge of the convex hull are included
        point_mask = np.all(
            hull.equations[:, :-1].dot(self.search_points.values.T)
            + hull.equations[:, -1][:, None]
            <= margin + eps,
            axis=0,
        )
        subset_grid.search_points = self.search_points[point_mask]

        # subset pairwise time intervals by receiver pairs (columns) first, which is
        # much smaller than the full table, then by included points (rows)
        if self.time_delay_max is not None:
            subset_grid.time_delay_max = self.time_delay_max[rec_pairs][point_mask]
        if self.time_delay_min is not None:
            subset_grid.time_delay_min = self.time_delay_min[rec_pairs][point_mask]

        return subset_grid

    def _make_time_intervals(self):  # TODO refactor for explicit receiver lookup
        """
        Pre-compute time-delay intervals for each point in the grid
        """
        self.time_delay_min, self.time_delay_max = compute_time_delay_intervals(
            receiver_positions=self.receiver_positions,
            grid_positions=self.search_points,
            sample_rate=self.sample_rate,
            speed_of_sound=self.speed_of_sound,
            resolution=self.resolution,
        )


def filter_points_to_convex_hull(points, boundary_points, margin=0):
    hull = ConvexHull(boundary_points)
    # only keep the points that are inside the convex hull of the boundary points + margin
    # hull.equations is the equation of the hyperplane of each face of the convex hull
    # apply the equation of each face to the grid points to check if they are inside the convex hull
    eps = 1e-6
    # add a small epsilon to the margin to ensure that points on the edge of the convex hull are included
    mask = np.all(
        hull.equations[:, :-1].dot(points.T) + hull.equations[:, -1][:, None]
        <= margin + eps,
        axis=0,
    )
    return points[mask]


def compute_time_delay_intervals(
    receiver_positions,
    grid_positions,
    sample_rate,
    speed_of_sound,
    resolution,
    chunk_elements=20_000_000,
):
    """Pre-compute time-delay boundaries for pairs of receivers at cubic search grid cells

    Vectorized over grid points and receiver pairs (processed in chunks of grid
    points to bound memory). Implements the gradient-based accumulation limits of the
    M-SRP algorithm (eqs. 9, 12-14).

    Args:
        receiver_positions: pd.DataFrame with receiver positions in meters, shape (N, 2) or (N, 3)
        grid_positions: pd.DataFrame with grid positions in meters, shape (M, 2) or (M, 3)
        sample_rate: float, sample rate in Hz
        speed_of_sound: float, speed of sound in m/s
        resolution: edge length of the (cubic) grid cells in meters
        chunk_elements: max number of (grid point x receiver pair x dimension) float
            elements held in memory at once; lower to reduce peak memory

    Returns:
        (t_min, t_max): two pd.DataFrames of int32 sample delays, index = grid
        coordinate tuples, columns = ordered receiver-pair tuples (all permutations,
        so both (a,b) and (b,a) can be looked up)

    Author: Sam Lapp, translated from Tim Huang (original Matlab implementation) and Richard Hedley
    (R implementation)
    """
    rec = receiver_positions.values.astype(float)  # (N, D)
    grid = grid_positions.values.astype(float)  # (G, D)
    n_receivers, dims = rec.shape

    # all ordered pairs of receivers, as integer positions into `rec`
    pair_idx = np.array(list(itertools.permutations(range(n_receivers), 2))).T  # (2,P)
    a_idx, b_idx = pair_idx
    n_pairs = pair_idx.shape[1]
    rec_ids = receiver_positions.index.to_numpy()

    T1 = np.zeros((len(grid), n_pairs), dtype=np.int32)
    T2 = np.zeros((len(grid), n_pairs), dtype=np.int32)

    chunk = max(1, int(chunk_elements // max(1, n_pairs * dims)))
    eps = 1e-12  # avoid division by zero; large values are ignored because of min()
    for start in range(0, len(grid), chunk):
        g = grid[start : start + chunk]  # (g, D)
        # unit vectors from each receiver to the grid point, and distances
        diff = g[:, None, :] - rec[None, :, :]  # (g, N, D)
        dist = np.sqrt((diff**2).sum(axis=2)) + 1e-6  # (g, N)
        unit = diff / dist[:, :, None]

        # gradient of the time delay (eq 9), for every receiver pair: (g, P, D)
        gradient_tau = (unit[:, b_idx, :] - unit[:, a_idx, :]) / speed_of_sound
        grad_mag = np.linalg.norm(gradient_tau, axis=2)  # (g, P)

        # distance from the cell center to the cell edge along the gradient direction
        # (eqs 12-14); theta: elevation from z-axis, phi: azimuth
        if dims < 3:
            theta = np.full(grad_mag.shape, np.pi / 2)
        else:
            theta = np.arccos(
                np.clip(gradient_tau[:, :, 2] / np.maximum(grad_mag, eps), -1, 1)
            )
        phi = np.arctan2(gradient_tau[:, :, 1], gradient_tau[:, :, 0])
        normalized_directional_distances = np.stack(
            [
                1 / np.abs(np.cos(phi) * np.sin(theta) + eps),
                1 / np.abs(np.sin(phi) * np.sin(theta) + eps),
                1 / np.abs(np.cos(theta) + eps),
            ]
        )
        d = 0.5 * resolution * normalized_directional_distances.min(axis=0)

        paired_distance_diff = dist[:, b_idx] - dist[:, a_idx]  # (g, P)
        center = paired_distance_diff / speed_of_sound
        half_width = grad_mag * d
        T1[start : start + chunk] = np.round((center - half_width) * sample_rate)
        T2[start : start + chunk] = np.round((center + half_width) * sample_rate)

    columns = pd.MultiIndex.from_tuples(
        [(rec_ids[i], rec_ids[j]) for i, j in pair_idx.T]
    )
    index = pd.MultiIndex.from_tuples([tuple(pos) for pos in grid])
    return (
        pd.DataFrame(T1, columns=columns, index=index),
        pd.DataFrame(T2, columns=columns, index=index),
    )


def _pairwise_envelopes(signals, receiver_pairs, freq_low, freq_high, cc_filter, sr):
    """GCC -> Hilbert envelope for each receiver pair; returns array (n_pairs, 2n-1)"""
    envelopes = []
    for rec_a, rec_b in receiver_pairs:
        gcc_result = gcc(
            signals[rec_b],  # target signal
            signals[rec_a],  # reference signal
            cc_filter=cc_filter,
            frequency_range=(freq_low, freq_high),
            sample_rate=sr,
        )
        envelopes.append(np.abs(scipy_signal.hilbert(gcc_result)))
    # float64 so that cumulative sums over long cross-correlations stay accurate
    return np.stack(envelopes).astype(np.float64)


def normalize_envelopes(envelopes):
    """Robustly z-score each row (receiver pair) of a GCC envelope array

    Subtracts the median and divides by 1.4826 * MAD of the full cross-correlation
    envelope. Most lags in a GCC lie outside any physically possible delay window, so
    these statistics describe the pair's noise floor. This puts all pairs on a common
    scale so that a single pair with an unusually large or noisy correlation
    cannot dominate the steered response power.
    """
    med = np.median(envelopes, axis=-1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(envelopes - med), axis=-1, keepdims=True)
    return (envelopes - med) / np.maximum(mad, 1e-12)


_FAST_AGGREGATIONS = {np.sum: "sum", np.mean: "mean"}
_STRING_AGGREGATIONS = ("sum", "mean", "pair_max")


def _range_max(envelopes, lo, hi):
    """Max of each row of `envelopes` (P, L) over inclusive windows [lo, hi] (G, P)

    Uses a sparse table (O(L log L) to build, O(1) per query); windows must be
    non-empty (hi >= lo) and inside [0, L-1].
    """
    n_pairs, length = envelopes.shape
    table = [envelopes]
    k = 1
    while 2**k <= length:
        prev = table[-1]
        half = 2 ** (k - 1)
        table.append(np.maximum(prev[:, :-half], prev[:, half:]))
        k += 1
    width = hi - lo + 1
    level = np.floor(np.log2(np.maximum(width, 1))).astype(int)
    pair_ix = np.broadcast_to(np.arange(n_pairs)[None, :], lo.shape)
    out = np.empty(lo.shape)
    for k in np.unique(level):
        m = level == k
        a = table[k][pair_ix[m], lo[m]]
        b = table[k][pair_ix[m], hi[m] - 2**k + 1]
        out[m] = np.maximum(a, b)
    return out


def compute_msrp(
    signals,
    search_map,
    freq_low,
    freq_high,
    cc_filter="phat",
    aggregation_fn="sum",
    normalize_pairs=False,
):
    """Calculate steered-response power for each search location.

    Computes generalized cross-correlations (GCC) for all receiver pairs, takes the
    Hilbert envelope, optionally normalizes each pair's envelope to its own noise floor,
    and aggregates envelope values across each cell's valid time-delay window.

    Window sums are obtained from a cumulative sum of each pair's envelope, so the cost
    is O(cells x pairs) array lookups rather than Python loops.

    Args:
        signals (dict): mapping receiver_id -> 1-D numpy array of audio samples.
            All signals should have the same length and be synchronized.
        search_map (SearchMap): precomputed search grid and pairwise time-delay
            intervals (from `SearchMap._make_time_intervals()` or created with
            `SearchMap(..., compute_time_intervals=True)`).
        freq_low (float or None): low frequency bound (Hz) for bandpass filtering
            applied during GCC. Pass None to disable frequency filtering.
        freq_high (float or None): high frequency bound (Hz) for bandpass filtering
            applied during GCC. Pass None to disable frequency filtering.
        cc_filter (str): cross-correlation filter passed to
            `opensoundscape.signal_processing.gcc`. Options include 'phat', 'roth',
            'scot', 'ht', 'cc', 'cc_norm'. Default: 'phat'.
        aggregation_fn: how to combine envelope values in each cell's windows.
            Fast (vectorized) options:
            - "sum" (or np.sum): sum of all envelope values in all windows (the
              original M-SRP behavior).
            - "mean" (or np.mean): mean over all envelope values pooled across pairs.
            - "pair_max": mean over valid pairs of each pair's maximum envelope in its
              window: the window is the cell's delay uncertainty, so the cell is scored
              by the best-matching delay within it.
            Any other callable is applied to the concatenated window values of each cell
            (slow; python loop over cells).
        normalize_pairs (bool): if True, z-score each pair's envelope
            (see `normalize_envelopes`) before aggregation.

    Pairs whose delay window for a cell lies entirely outside the correlation's lag
    range are ignored for that cell; windows partly outside are truncated.

    Returns:
        pd.Series: steered-response power (SRP) indexed by grid-point coordinate
            tuples (the same index as `search_map.time_delay_min`).

    Author: Sam Lapp, translated from Tim Huang (original Matlab implementation) and Richard Hedley
    (R implementation)
    """
    signal_len = len(next(iter(signals.values())))
    cc_len = signal_len * 2 - 1  # Length of cross-correlation result

    receiver_pairs = list(itertools.combinations(list(signals.keys()), 2))
    for rec_pair in receiver_pairs:
        if rec_pair not in search_map.time_delay_min.columns:
            raise ValueError(f"Missing time delay data for receiver pair {rec_pair}")

    # (n_cells, n_pairs) window bounds as indices into the cross-correlation;
    # signal_len-1 shifts lag 0 to the center index of the gcc output
    lo = search_map.time_delay_min[receiver_pairs].to_numpy() + (signal_len - 1)
    hi = search_map.time_delay_max[receiver_pairs].to_numpy() + (signal_len - 1)
    valid = (hi >= lo) & (hi >= 0) & (lo <= cc_len - 1)  # nonempty & overlaps lags
    lo = np.clip(lo, 0, cc_len - 1)
    hi = np.clip(hi, 0, cc_len - 1)

    envelopes = _pairwise_envelopes(
        signals, receiver_pairs, freq_low, freq_high, cc_filter, search_map.sample_rate
    )
    if normalize_pairs:
        envelopes = normalize_envelopes(envelopes)

    agg = _FAST_AGGREGATIONS.get(aggregation_fn, aggregation_fn)
    index = search_map.time_delay_min.index

    if isinstance(agg, str):
        if agg not in _STRING_AGGREGATIONS:
            raise ValueError(f"unknown aggregation_fn '{agg}'")
        # window sums via cumulative sum with a leading zero: S = C[hi+1] - C[lo]
        csum = np.concatenate(
            [np.zeros((len(receiver_pairs), 1)), np.cumsum(envelopes, axis=1)], axis=1
        )
        pair_ix = np.arange(len(receiver_pairs))[None, :]
        window_sum = csum[pair_ix, hi + 1] - csum[pair_ix, lo]
        counts = np.where(valid, hi - lo + 1, 0)
        window_sum = np.where(valid, window_sum, 0.0)
        if agg == "sum":
            power = window_sum.sum(axis=1)
        elif agg == "mean":
            power = window_sum.sum(axis=1) / np.maximum(counts.sum(axis=1), 1)
        else:  # pair_max
            wmax = np.where(valid, _range_max(envelopes, lo, hi), 0.0)
            power = wmax.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
        return pd.Series(power, index=index, dtype=float)

    # fallback: arbitrary aggregation callable over concatenated window values
    power = np.zeros(len(index))
    for g in range(len(index)):
        cell_ccs = []
        for p in range(len(receiver_pairs)):
            if valid[g, p]:
                cell_ccs.extend(envelopes[p, lo[g, p] : hi[g, p] + 1])
        power[g] = agg(cell_ccs) if len(cell_ccs) else 0.0
    return pd.Series(power, index=index, dtype=float)


def find_peaks(power_map, n_peaks=5, min_separation=None, min_zscore=None):
    """Extract multiple well-separated local maxima from an SRP map

    Greedy non-maximum suppression: repeatedly take the highest remaining cell, then
    discard all cells within `min_separation` meters of it.

    Args:
        power_map: pd.Series from `compute_msrp`, indexed by grid-point coordinate tuples
        n_peaks: maximum number of peaks to return
        min_separation: minimum distance (m) between returned peaks. Should be at
            least a few grid cells, and about the width of the SRP main lobe; default
            is 5x the median spacing between neighboring grid points
        min_zscore: if not None, discard peaks whose robust z-score
            ((power - median)/(1.4826 MAD) across the whole map) is below this value

    Returns:
        pd.DataFrame sorted by descending power with one row per peak: columns are
        the coordinate columns ("x","y",("z") positions as a tuple in 'location'),
        'power' and 'zscore'
    """
    coords = np.array([tuple(i) for i in power_map.index], dtype=float)
    power = power_map.to_numpy()

    if min_separation is None:
        sample = coords[: min(len(coords), 2000)]
        d = np.linalg.norm(sample[:, None] - sample[None], axis=2)
        np.fill_diagonal(d, np.inf)
        min_separation = 5 * np.median(d.min(axis=1)) if len(sample) > 1 else 0.0

    med = np.median(power)
    mad = 1.4826 * np.median(np.abs(power - med))
    z = (power - med) / max(mad, 1e-12)

    remaining = np.ones(len(power), dtype=bool)
    rows = []
    for _ in range(n_peaks):
        if not remaining.any():
            break
        i = np.flatnonzero(remaining)[np.argmax(power[remaining])]
        if min_zscore is not None and z[i] < min_zscore:
            break
        rows.append({"location": tuple(coords[i]), "power": power[i], "zscore": z[i]})
        remaining &= np.linalg.norm(coords - coords[i], axis=1) > min_separation
    return pd.DataFrame(rows, columns=["location", "power", "zscore"])


def null_max_power(
    signals,
    search_map,
    n_null=50,
    random_state=None,
    **msrp_kwargs,
):
    """Null distribution of the SRP map maximum from decohered signals

    Each receiver's signal is circularly shifted by a random amount (at least 10% of
    the signal length), which preserves each channel's spectrum and noise but destroys
    inter-channel coherence. The maximum SRP of the resulting maps estimates how large
    a spurious peak can be by chance for this array, grid, band and filter.

    Args:
        signals, search_map: as for `compute_msrp`
        n_null: number of shuffles
        random_state: int seed or np.random.Generator
        **msrp_kwargs: forwarded to `compute_msrp` (freq_low, freq_high, ...)

    Returns:
        np.ndarray of length n_null, the maximum SRP of each null map
    """
    rng = np.random.default_rng(random_state)
    n = len(next(iter(signals.values())))
    lo_shift = max(1, int(0.1 * n))
    out = np.empty(n_null)
    for k in range(n_null):
        shifted = {
            rid: np.roll(np.asarray(sig), int(rng.integers(lo_shift, n - lo_shift + 1)))
            for rid, sig in signals.items()
        }
        out[k] = compute_msrp(shifted, search_map, **msrp_kwargs).max()
    return out


def localize(
    signals,
    search_map,
    freq_low=None,
    freq_high=None,
    keep_maps=True,
    cc_filter="phat",
    aggregation_fn="sum",
    convex_hull_margin=0,
    detrend=True,
    normalize_pairs=False,
    n_peaks=1,
    min_separation=None,
    min_zscore=None,
    n_null=0,
    random_state=None,
):
    """Localize a sound source using the M-SRP (modified steered-response power) algorithm.

    This is a convenience wrapper that computes the steered-response power across the
    provided `search_map` and returns the best location along with optional maps.

    Args:
        signals (dict): mapping receiver_id -> 1-D numpy array of audio samples.
            All signals must be synchronized and of equal length.
        search_map (SearchMap): grid object containing search points and precomputed
            time-delay intervals (see `SearchMap`). If time-delay intervals are not
            present they will be computed.
        freq_low (float or None): low frequency bound (Hz) for GCC bandpass. Pass
            None to disable.
        freq_high (float or None): high frequency bound (Hz) for GCC bandpass. Pass
            None to disable.
        keep_maps (bool): if True, the returned dict will include 'power_map' (the
            SRP Series) and 'search_map' (the SearchMap used). Default: True.
        cc_filter (str): filter passed to `opensoundscape.signal_processing.gcc`.
        aggregation_fn: how GCC envelope values are aggregated within each grid cell;
            "sum" / np.sum (default, original M-SRP), "mean" / np.mean, "pair_max",
            or any callable. See `compute_msrp`.
        convex_hull_margin (float or None): if not None, filter the search grid to
            the convex hull of the provided receivers expanded by this margin (m).
            Pass None to disable convex-hull filtering.
        detrend (bool): if True, subtract the mean from each input signal before
            computing GCC. Default: True.
        normalize_pairs (bool): z-score each receiver pair's GCC envelope against its own
            noise floor before aggregating (see `normalize_envelopes`). Default: False.
        n_peaks (int): number of well-separated peaks to extract from the power map
            (see `find_peaks`). The first is always the global maximum. Default: 1.
        min_separation: minimum distance (m) between extracted peaks; see `find_peaks`
        min_zscore: discard extracted peaks with map-level robust z-score below this
        n_null (int): if > 0, build a null distribution of the map maximum from
            `n_null` decohered (randomly circularly shifted) copies of the signals and
            report for each peak the p-value of its power against it. Default: 0 (off).
        random_state: seed for the null distribution

    Returns:
        dict: with keys:
            - 'location': grid-point tuple at which SRP is maximum (e.g. (x, y) or (x, y, z))
            - 'max_power': scalar maximum SRP value
            - 'peaks': pd.DataFrame of up to n_peaks peaks (cols 'location', 'power',
                'zscore', and 'p_value' if n_null>0), most powerful first
            - 'power_map' (optional): pd.Series of SRP indexed by grid-point tuples
            - 'search_map' (optional): the SearchMap object used for localization

    Author: Sam Lapp (Python implementation); Richard Hedley (R implementation); Tim Huang (original
    Matlab implementation);
    """
    # detrend, subtracting dc offset # TODO do we want/need this?
    if detrend:
        signals = {
            receiver_id: np.asarray(signal) - np.mean(signal)
            for receiver_id, signal in signals.items()
        }

    # track time to perform localization
    # locstarttime = time.time()

    if convex_hull_margin is not None:
        # filter search map to convex hull of receiver positions + margin
        search_map = search_map.subset(
            receivers=signals.keys(),
            margin=convex_hull_margin,
        )

    if search_map.time_delay_min is None or search_map.time_delay_max is None:
        search_map._make_time_intervals()

    # Run MSRP
    msrp_kwargs = dict(
        freq_low=freq_low,
        freq_high=freq_high,
        cc_filter=cc_filter,
        aggregation_fn=aggregation_fn,
        normalize_pairs=normalize_pairs,
    )
    power_map = compute_msrp(signals=signals, search_map=search_map, **msrp_kwargs)

    # Extract global maximum location, and (optionally) additional peaks
    location = power_map.idxmax()
    peaks = find_peaks(
        power_map,
        n_peaks=n_peaks,
        min_separation=min_separation,
        min_zscore=min_zscore,
    )
    if n_null > 0:
        null = null_max_power(
            signals, search_map, n_null=n_null, random_state=random_state, **msrp_kwargs
        )
        peaks["p_value"] = [
            (1 + np.sum(null >= pw)) / (1 + len(null)) for pw in peaks["power"]
        ]

    # Build output dictionary
    out = {"location": location, "max_power": np.max(power_map), "peaks": peaks}

    if keep_maps:
        out["power_map"] = power_map
        out["search_map"] = search_map
    return out
