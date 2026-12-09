"""
Modified Steered Response Power Implementation
"""
import torch
import scipy.signal as sig
from .gcc import gcc

def msrp_reduce(x, dim = 0, reduction = 'mean', keepdim = False):
    """
    Reduce a tensor over a dimension
    """
    match reduction:
        case 'max':
            x = x.amax(dim=dim)
        case 'mean':
            x = x.mean(dim=dim)
        case 'median':
            x = x.median(dim=dim)[0]
        case 'sum':
            x = x.sum(dim=dim)
        case 'none' | None | _:
            return x

    if keepdim:
        x = x.unsqueeze(dim)

    return x


class MSRPCore(torch.nn.Module):
    """
    GPU-Accelerated Implementation of Modified Steered Response Power, using a sliding window over recordings
    to isolate events and help prevent masking of low-energy events
    """
    @torch.no_grad()
    def __init__(self,
                 recorder_array,
                 point_grid,
                 gcc_filter: str = 'phat',
                 msrp_z_reduction = None,
                 device=None,
                 dtype=torch.float32,
                 chunksize=None):
        """
        Initialize the Module with a given point grid and recorder_array

        Args:
          recorder_array: RecorderLocalizationArray object containing recorder array parameters (such as recorder locations, samplerates, etc)
          point_grid: UniformLocalizationGrid object containing (uniform) grid points to evaluate mSRP on
          gcc_filter: the generalized cross-correlation filter to use, see signal_processing.gcc() for more details
          device: torch device to run initialization code on, this can be changed later
          dtype: datatype to store internal data, can use to control memory vs precision tradeoff (but you may get infs!)
          chunksize: The size of chunks to vectorize operations with; if memory issues are encountered, reducing this can decrease memory
                     use at the cost of performance
        """
        super().__init__()

        # move all tensors to correct device
        if device is None:
            device = torch.get_default_device()

        # store needed recorder information
        self.recorder_array = recorder_array.to(device=device, dtype=dtype)

        # Store grid internally
        self.point_grid = point_grid.to(device=device, dtype=dtype)

        ### Store Module Initialization Data
        self.fs = recorder_array.samplerate
        self.sos = recorder_array.speed_of_sound
        self.dtype = dtype
        self.device = device
        self.chunksize = chunksize

        # msrp z reduction setting
        self.z_reduction = msrp_z_reduction

        self.n_recorders = recorder_array.recorder_locations.shape[0]

        ### precompute info for MSRP calculation
        idxs_lo, idxs_hi = self._calculate_pair_lags(self.recorder_array, self.point_grid, chunksize)
        self.idxs_lo = torch.nn.Buffer(idxs_lo)
        self.idxs_hi = torch.nn.Buffer(idxs_hi)

        ### Setup pre-msrp recording windowing and cross-correlation calculation
        self.get_cc_window = lambda win_len : torch.tensor(sig.get_window(('tukey', 0.5), win_len, fftbins=False))
        self.gcc_filter = gcc_filter

    @staticmethod
    @torch.no_grad()
    def _calculate_pair_lags(recorder_array, point_grid, chunksize = None, eps=1e-8):
        """
        Calculate ranges of cross-correlation sums for recorder pair and grid point combination

        This is a slight variant on the original Cobos mSRP formula which always has full cell coverage
        (median 3% more than the cobos method)
        """
        ## Compute constants
        G = point_grid.n_points
        P = recorder_array.recorder_pairs.shape[0]

        sos = recorder_array.speed_of_sound # m/s
        fs = recorder_array.samplerate # 1/s
        r = point_grid.spacing
        rho = 0.866*r # approx sqrt(3)/2

        grid = point_grid.grid # [G, 3]
        recorder_locs = recorder_array.recorder_locations # [N, 3]
        recorder_pairs = recorder_array.recorder_pairs # [P, 2]

        # set the idx dtype based on the lag range needed
        max_lag = int(recorder_array.recorder_range * fs / sos)
        idx_dtype = torch.int16 if 2 * max_lag < 2**15 else torch.int32

        pair_i = recorder_pairs[:, 0] # [P]
        pair_j = recorder_pairs[:, 1] # [P]

        # resulting offsets
        idxs_lo = torch.empty(P, G, dtype=idx_dtype, device=grid.device)
        idxs_hi = torch.empty_like(idxs_lo)

        ### chunk the computation for memory
        chunksize = G if chunksize is None else chunksize
        for ch_idx in range(0, G, chunksize):
            ch_slice = slice(ch_idx, ch_idx + chunksize)
            # get grid subset
            ch_grid = grid[ch_slice, :] # [C, 3]

            # compute vectors and distances from grid cells to recorders
            d_vec = ch_grid[None] - recorder_locs[:, None] # [N, C, 3]
            d = torch.linalg.norm(d_vec, dim=-1).clamp_min(eps) # [N, C]
            # per-recorder unit vectors
            u = d_vec / d[..., None] # [N, C, 3]

            # compute lags
            tau = (d[pair_i] - d[pair_j]) / sos # [P, C]

            # build up h_lin (within h)
            # h_lin = r/(2*sos) * ||dtau||_1
            h = torch.zeros_like(tau) # [P, C]
            for k in range(3): # element wise ||dtau||_1 to avoid making a [P, C, 3] matrix
                u_k = u[..., k]
                h += (u_k[pair_i] - u_k[pair_j]).abs()
            h *= r / (2 * sos)

            # add h_curv (curvature term)
            curv_inv = 1 / (d - rho).clamp_min(eps)
            h += rho**2/(2*sos) * (curv_inv[pair_i] + curv_inv[pair_j])

            ## compute buonded intervals
            tau_lo = tau - h # [P, C]
            tau_hi = tau + h # [P, C]

            ## convert to indexes
            idxs_lo[..., ch_slice] = torch.floor(tau_lo * fs).clamp(-max_lag, max_lag).to(idx_dtype) # [P, C]
            idxs_hi[..., ch_slice] = torch.ceil(tau_hi * fs).clamp(-max_lag, max_lag).to(idx_dtype) # [P, C]

        return idxs_lo, idxs_hi # [P, G], [P, G]

    def localize_event(self, recordings: torch.tensor, sel_recorders: list,
                 audio_filters: list[tuple] | tuple[float, float] | None = None,
                 return_msrp = False):
        """
        Compute mSRP over grid points with selected recorder pairs, and localize event by finding the global maxima
        Args:
          recordings: _all_ recordings, size [N, L]
          sel_recorders: list of selected recorder IDs to use for localization (will use all their pairs too)
          audio_filters: list of audio filters, as tuples (f_lo, f_hi),
                         if f_lo or f_hi is none a highpass or lowpass will be applied (respectively)

        Steps:
        0) Apply window to the recordings (of the given length)
        1) Compute GCC of recorder pairs, trim to the max valid length, then accumulate in one operation
        2) Compute mSRP value for each grid cell
        3) take argmax to find global mSRP max (after optional z reduction)
        """
        recordings = recordings.to(dtype=self.dtype, device=self.device)

        # normalize audio filters
        if isinstance(audio_filters, tuple):
            audio_filters = [audio_filters]

        if audio_filters is not None:
            audio_filters = [(None if lo is None else 2*lo/self.fs,
                              None if hi is None else 2*hi/self.fs)
                             for lo, hi in audio_filters]

        ## apply taper to recordings
        L = recordings.shape[-1]
        cc_window = self.get_cc_window(L).to(dtype=self.dtype, device=self.device)
        recordings = recordings * cc_window

        ## Get selected recorder indexes
        recorder_pairs, pair_mask = self.recorder_array.get_pairs(sel_recorders) # size [P', 2], [P]

        ## find largest inter-recorder distance possible
        # max fft size needed to avoid alising on the useful parts is K = max_lag
        max_lag = int(self.recorder_array.recorder_range / self.sos * self.fs)

        # get recordings to cross-correlate
        x_recordings = torch.index_select(recordings, -2, recorder_pairs[:, 0]) # [P', N]
        y_recordings = torch.index_select(recordings, -2, recorder_pairs[:, 1]) # [P', N]

        ## compute recording GCCs:
        # we can get away with aliasing in the lags we don't use
        pair_ccs = gcc(
            x = x_recordings,
            y = y_recordings,
            audio_filters=audio_filters,
            gcc_filter = self.gcc_filter,
            max_lag=max_lag
        ).abs() # the absolute value is _really_ important - otherwise the GCCs cancel

        ## shortcut MSRP sum evaluation by pre-accumulating CCs
        pair_ccs_accum = torch.nn.functional.pad(torch.cumsum(pair_ccs, -1), (1, 0)) # [P, K]

        ### Compute mSRP grid:
        # with accumulated cross-correlations, the original accumulation becomes a subtraction
        G = self.point_grid.n_points
        chunksize = G if self.chunksize is None else self.chunksize
        msrp_grid_vals = torch.empty(G, dtype=pair_ccs_accum.dtype, device=pair_ccs_accum.device)

        for ch_idx in range(0, G, chunksize):
            ch_slice = slice(ch_idx, ch_idx + chunksize)
            idxs_lo = self.idxs_lo[pair_mask, ch_slice].long() + max_lag
            idxs_hi = self.idxs_hi[pair_mask, ch_slice].long() + max_lag + 1

            msrp_grid_vals[ch_slice] = (pair_ccs_accum.gather(-1, idxs_hi) - pair_ccs_accum.gather(-1, idxs_lo)
                                        ).sum(dim=-2)

        # turn into 3d grid
        msrp = msrp_grid_vals.reshape(*self.point_grid.ax_sizes) # [X, Y, Z]

        # apply z reduction
        msrp = msrp_reduce(msrp, dim=-1, reduction=self.z_reduction)

        # get localized point
        max_val, max_idx = msrp.flatten().max(0)
        max_idx = torch.unravel_index(max_idx, msrp.shape)
        max_point = torch.stack([ax[idx] for ax, idx in zip(self.point_grid.axes, max_idx)])

        if return_msrp:
            res = max_point, msrp
        else:
            res = max_point

        return res
