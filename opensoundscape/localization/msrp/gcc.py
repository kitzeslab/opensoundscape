"""
Generalized Cross-Correlation w/ Audio Filters (this is works only with tensors, and is maybe more stable than using the eps, so...)
"""
import torch
from scipy.fft import next_fast_len

def gcc(x: torch.tensor, y: torch.tensor,
        audio_filters: list[tuple[float, float]] | tuple[float, float] | None = None,
        gcc_filter: str = 'phat',
        beta: float = 1,
        cc_length: int | None = None,
        max_lag: int | None = None,
        dtype=torch.float32) -> torch.tensor:
    """
    Compute the Generalized Cross Correlation [1] of input signals, optionally batched

    Args:
        x, y: input tensors, of shape [N], [M] or [B, N], [B, M] for batch size B
        audio_filters: optional audio filter to apply during the gcc computation,
                      as a tuple of the filters lower and upper cutoff frequency, normalized from 0 to 1 (from 0 to fs/2),
                      either cutoff can be omitted to create a lowpass/highpass filter,
                      eg (None, w_c) would create a lowpass filter, (w_c, None) would create a highpass filter
        gcc_filter: Generalized Cross Correlation Filter to use, see [1] for more details
            'phat': Phase Transform, default: G_xy = (XY*)/(|XY*|)
            'scot': Smoothed Coherence Transform: G_xy = (XY*)/(|XX*||YY*|)^0.5
            'norm': Normalized Cross-Correlation with no GCC Filter (assumes x, y are zero mean)
            'none': No GCC Filter
        cc_length: minimum length of the cross-correlation output (values less than M + N - 1 will have temporal aliasing)
        max_lag: the maximum offset from the cross-correlation to crop the output cross-correlation to
        beta: Power of the filter denominator, values to between 0 and 1 interpolate between the normal cross-correlation and GCC.
            Most commonly used for PHAT; G_xy = (XY*)/(|XY*|)^beta, but can be applied to other filters

    [1] Knapp, C.H. and Carter, G.C (1976)
    The Generalized Correlation Method for Estimation of Time Delay. IEEE Trans. Acoust. Speech Signal Process, 24, 320-327.
    http://dx.doi.org/10.1109/TASSP.1976.1162830
    """
    # input vetting
    if gcc_filter not in {'phat', 'scot', 'norm', 'none'}:
        raise ValueError("Unsupported GCC filter. Must be one of norm, phat, scot, or none")

    if isinstance(audio_filters, tuple):
        audio_filters = [audio_filters]

    N = x.shape[-1] # length of x
    M = y.shape[-1] # length of y

    # to avoid temporal aliasing, we must have the result having N + M + 1 samples
    if max_lag is None:
        max_lag = max(N, M) - 1                  # every lag of the linear CC
    min_len = max(N, M) + max_lag                # smallest FFT with lags ±max_lag alias-free
    if cc_length is None:
        cc_length = min_len
    elif cc_length < min_len:
        raise ValueError(f"cc_length must be >= max(N, M) + max_lag = {min_len}")
    fft_length = next_fast_len(cc_length, real=True)
    L = fft_length

    x = x.to(dtype=dtype)
    y = y.to(dtype=dtype)

    # take RFFTs of each signal
    X = torch.fft.rfft(x, n=fft_length, dim=-1, norm='backward')
    Y = torch.fft.rfft(y, n=fft_length, dim=-1, norm='backward')

    # apply frequency sampled audio filter
    # this expects normalized frequencies (from 0-1)
    # also we can apply multiple filters
    n_bins = X.shape[-1]
    if audio_filters is not None:
        freq_idxs = torch.arange(X.shape[-1], device=X.device)
        freq_mask = torch.zeros_like(freq_idxs)
        for f in audio_filters:
            low_idx = 0 if f[0] is None else int(f[0]*L/2)
            high_idx = n_bins if f[1] is None else int(f[1]*L/2) + 1
            freq_mask[low_idx:high_idx] = 1

        X *= (freq_mask > 0)

    # Cross-Correlation is XY*
    G_xy = X * torch.conj(Y)

    # Apply GCC Filter:
    match gcc_filter:
        case 'norm': # normalization in time and frequency is equivalent due to linearity
            scale = torch.linalg.vector_norm(x, dim=-1) * torch.linalg.vector_norm(y, dim=-1)
            G_xy = G_xy / scale.unsqueeze(-1)

        case 'phat':
            # since elements where G_xy ~= 0 have undefined phase (typically assumed to be zero)
            # we must set that manually (as opposed to adding an epsilon offset)
            G_xy_abs = G_xy.abs()
            zero_idxs = torch.isclose(G_xy_abs, torch.tensor(0).type_as(G_xy_abs))
            G_xy[zero_idxs] = 1

            # apply PHAT filter
            G_xy = G_xy / torch.pow(G_xy.abs(), beta)
            G_xy[zero_idxs] = 0

        case 'scot':
            F = (X.abs()**2)*(Y.abs()**2)
            zero_idxs = torch.isclose(F, torch.tensor(0).type_as(F))
            F[zero_idxs] = 1

            G_xy = G_xy / torch.pow(F, beta/2)
            G_xy[zero_idxs] = 0

        case 'none' | _:
            pass

    # perform IFFT to get back cross-correlated signal
    r_xy = torch.fft.irfft(G_xy, n = fft_length, norm='backward')

    # lag tau = 0 will be at r_xy[0], not centered, by default
    # roll the result to center lag 0
    center = r_xy.shape[-1]//2
    r_xy = torch.roll(r_xy, center, dims=-1)
    # if requested by the user, crop the output to a specific length, otherwise crop to cc_length
    max_lag = res_length // 2 if max_lag is None else max_lag
    r_xy = r_xy[..., (center - max_lag):(center + max_lag + 1)]

    return r_xy
