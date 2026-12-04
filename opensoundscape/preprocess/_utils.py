"""private helpers for preprocessing (not part of the public API)"""

import copy
import inspect
import matplotlib
import numpy as np


def get_args(func):
    """get list of arguments and default values from a function

    ignores 'kwargs' argument, which is included in inspect.signature.parameters"""
    signature = inspect.signature(func)
    return {k: v.default for k, v in signature.parameters.items() if k != "kwargs"}


def get_reqd_args(func):
    """get list of required arguments from a function"""
    signature = inspect.signature(func)
    return [
        k
        for k, v in signature.parameters.items()
        if v.default is inspect.Parameter.empty and k != "kwargs"
    ]


def process_tensor_for_display(
    tensor,
    channel=None,
    normalize_from_range=[-1, 1],
    invert=False,
    clip=None,
):
    """process tensor for display as image

    Moves channel axis from first to third position, converts
    torch.Tensor to numpy array, rescales values from [min,max] to [0,1]

    Args:
        tensor: torch.Tensor of shape [c,w,h]
        channel: specify an integer to plot only one channel (axis 0)
            otherwise will return all channels
        normalize_from_range: list of [min,max] values to normalize tensor from
        invert: if true, flips value range via x=1-x
        clip: if specified, tuple of (min,max) to clip values to after normalization

    Returns:
        numpy array of shape [w,h] or [w,h,c]
    """

    tensor = copy.deepcopy(tensor)

    if normalize_from_range is not None:
        min_val, max_val = normalize_from_range
        tensor = (tensor - min_val) / (max_val - min_val)

    if invert:
        tensor = 1 - tensor

    # re-arrange dimensions for img plotting
    sample = tensor.detach().numpy().transpose([1, 2, 0])

    if clip is not None:
        min_clip, max_clip = clip
        sample = np.clip(sample, min_clip, max_clip)

    if channel is not None:
        sample = sample[:, :, channel]

    return sample
