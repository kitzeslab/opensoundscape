"""
Modified Steered Response Power Implementation
"""
import torch
import scipy.signal as sig
from gcc import gcc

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


class MSRPRecordings(torch.nn.Module):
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
          window_length: length of sliding window to use, in seconds
          window_stride: stride of windows (eg how many seconds between consecutive windows), in seconds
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

        self = self.to(device) # this is maybe scuffed

        # store needed recorder information
        self.recorder_array = recorder_array.to(device=device, dtype=dtype)

        # Store grid internally
        self.point_grid = point_grid.to(device=device, dtype=dtype)

        ### Store Module Initialization Data
        self.fs = recorder_array.samplerate
        self.sos = recorder_array.speed_of_sound
        self.dtype = dtype
        self.device = device

        # msrp z reduction setting
        self.z_reduction = msrp_z_reduction

        self.n_recorders = recorder_array.recorder_locations.shape[0]

        ### precompute info for MSRP calculation
        idxs_lo, idxs_hi = self._calculate_pair_lags(self.recorder_array, self.point_grid)
        self.idxs_lo = torch.nn.Buffer(idxs_lo)
        self.idxs_hi = torch.nn.Buffer(idxs_hi)

        ### Setup pre-msrp recording windowing and cross-correlation calculation
        self.get_cc_window = lambda win_len : torch.tensor(sig.get_window(('tukey', 0.5), win_len, fftbins=False))
        self.gcc_filter = gcc_filter

    @staticmethod
    @torch.no_grad()
    def _calculate_pair_lags(recorder_array, point_grid, eps=1e-8):
        """
        Calculate ranges of cross-correlation sums for recorder pair and grid point combination

        This is a slight variant on the original Cobos mSRP formula which always has full cell coverage
        (median 3% more than the cobos method)
        """
        G = point_grid.n_points

        sos = recorder_array.speed_of_sound # m/s
        fs = recorder_array.samplerate # 1/s
        r = point_grid.spacing

        grid = point_grid.grid # [G, 3]
        recorder_locs = recorder_array.recorder_locations # [N, 3]
        recorder_pairs = recorder_array.recorder_pairs # [P, 2]

        ### compute bounds:
        rec_i = torch.index_select(recorder_locs, 0, recorder_pairs[:, 0]) # [P, 3]
        rec_j = torch.index_select(recorder_locs, 0, recorder_pairs[:, 1]) # [P, 3]

        ## compute the lag at each cell
        r_i = grid - rec_i[:, None, :] # [P, G, 3]
        r_j = grid - rec_j[:, None, :] # [P, G, 3]
        d_i = torch.linalg.norm(r_i, dim=-1) # [P, G]
        d_j = torch.linalg.norm(r_j, dim=-1) # [P, G]
        tau = (d_i - d_j) / sos # [P, G]

        ## compute gradient at each cell
        u_i = r_i / d_i[..., None]
        u_j = r_j / d_j[..., None]
        dtau = (u_i - u_j) / sos # [P, G, 3]

        ## compute linear approximation of span
        h_lin = r/2 * dtau.abs().sum(dim = -1)

        ## compute curvature adjustment term
        rho = 0.866*r # approx sqrt(3)/2
        h_curv = (rho**2)/(2*sos) * (1/(d_i - rho).clamp_min(eps) + 1/(d_j - rho).clamp_min(eps))

        h = h_lin + h_curv # [P, G]

        ## compute buonded intervals
        tau_lo = tau - h # [P, G]
        tau_hi = tau + h # [P, G]

        ## convert to indexes
        idxs_lo = torch.floor(tau_lo * fs).to(torch.int32)
        idxs_hi = torch.ceil(tau_hi * fs).to(torch.int32)

        ## clamp to max recorder distance
        max_lag = (recorder_array.recorder_range * fs / sos)//2
        idxs_lo = torch.clamp(idxs_lo, -max_lag, max_lag)
        idxs_hi = torch.clamp(idxs_hi, -max_lag, max_lag)

        return idxs_lo, idxs_hi # [P, G], [P, G]

    def localize(self, recordings: torch.tensor, sel_recorders: list,
                 audio_filters: list[tuple] | tuple[float, float] | None = None,
                 return_msrp = False):
        """
        Compute mSRP over grid points with selected recorder pairs
        Args:
          recordings: _all_ recordings, size [N, L]
          sel_recorders: list of selected recorder IDs to use for localization (will use all their pairs too)
          audio_filters: list of audio filters, as tuples (f_lo, f_hi),
                         if f_lo or f_hi is none a highpass or lowpass will be applied (respectively)

        Steps:
        0) Apply window to the recordings (of the given length)
        1) Compute GCC of recorder pairs, trim to the max valid length, then accumulate in one operation
        2) Compute mSRP value for each grid cell
        """
        recordings = recordings.to(dtype=self.dtype, device=self.device)
        recorder_pairs = recorder_pairs.to(self.device)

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
        recorder_pairs = self.recorder_array.get_pairs(sel_recorders) # size [P, 2]

        ## find largest inter-recorder distance possible
        # max fft size needed to avoid alising on the useful parts is K
        K = self.recorder_array.recorder_range / self.sos * self.fs

        # get recordings to cross-correlate
        x_recordings = torch.index_select(recordings, -2, recorder_pairs[:, 0]) # [P, N]
        y_recordings = torch.index_select(recordings, -2, recorder_pairs[:, 1]) # [P, N]

        ## compute recording GCCs:
        # we can get away with aliasing in the lags we don't use
        max_lag = K//2
        pair_ccs = gcc(
            x = x_recordings,
            y = y_recordings,
            audio_filters=audio_filters,
            gcc_filter = self.gcc_filter,
            max_lag=max_lag
        )

        ## shortcut MSRP sum evaluation by pre-accumulating CCs
        pair_ccs_accum = torch.nn.functional.pad(torch.cumsum(pair_ccs, -1), (1, 0)) # [P, K]

        ### Compute mSRP grid:
        # with accumulated cross-correlations, the original accumulation becomes a subtraction
        idxs_lo = self.idxs_lo + max_lag # [P, G]
        idxs_hi = self.idxs_hi + max_lag # [P, G]

        # this has to be [P, K], [P, G] -> [P, G] -> G
        msrp_grid_vals = (pair_ccs_accum.gather(-1, idxs_hi) - pair_ccs_accum.gather(-1, idxs_lo)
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
