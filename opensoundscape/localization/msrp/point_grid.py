"""
mSRP Point Grids

Generates point grids to evaluate mSRP on, currently only supports uniform point grids
"""
import numpy as np
import torch

class UniformPointGrid(torch.nn.Module):
    """
    Uniform Point Grid for mSRP evaluation
    """
    def __init__(self, grid_extents: torch.tensor, spacing: float):
        """
        Generate Uniform 3d Grid from x, y, and z extents and spacing.
        Args:
          grid_extents: minimum and maximum values for each grid axis, shape [2, 3],
                        with grid_extents[0, :] being the minimum value, and grid_extents[1, :] being the maximum
          spacing: absolute spacing between grid points
        """
        super().__init__()
        # Generate each axis
        # each of these are inclusive of the start and end points
        self.x_ax = torch.nn.Buffer(torch.arange(grid_extents[0, 0], grid_extents[1, 0] + spacing*0.1, spacing))
        self.y_ax = torch.nn.Buffer(torch.arange(grid_extents[0, 1], grid_extents[1, 1] + spacing*0.1, spacing))
        self.z_ax = torch.nn.Buffer(torch.arange(grid_extents[0, 2], grid_extents[1, 2] + spacing*0.1, spacing))
        self.axes = (self.x_ax, self.y_ax, self.z_ax)

        # generate grid as cartesian product of the axes
        self.grid = torch.nn.Buffer(torch.cartesian_prod(self.x_ax, self.y_ax, self.z_ax))

        # other general helpful constants
        self.spacing = spacing
        self.grid_extents = torch.nn.Buffer(grid_extents)
        self.ax_sizes = tuple([ax.shape[0] for ax in self.axes])
        self.n_points = self.grid.shape[0]

    @classmethod
    def from_array(cls, recorder_array,
                   padding = None,
                   grid_spacing: float = 1/16,
                   relative_spacing: bool = True):
        """
        Create a uniform grid based on recorder positions within an array:
        By default the grid extents are the extents of the recorder array, although padding can be added with the 'padding' argument

        Args:
          recorder_array: RecorderLocalizationArray to use as a reference for grid size and resolution
          relative_resolution: if True, the grid_resolution is relative to the average distance between adjacent recorders
                               (eg spacing = avg_rec_spacing * grid_spacing), if False, grid_resolution is the absolute spacing between grid points
          grid_spacing: The relative (default) or absolute spacing between grid points
          padding: Padding to add to the edges of the grid, selected overall (if it's a float) or per-axis (if ndarray)
                   if the array is flat (eg no z coordinate is provided), the SRP result will be symmetric, so padding is only applied
                   downwards
        """
        # get the array extents
        grid_extents = recorder_array.array_extents.clone()

        if padding is not None:
            padding = torch.tensor(padding, dtype=grid_extents.dtype, device=grid_extents.device)
            # if the array is completley flat in any dimension, make the padding for that dimension one-sided
            dim_sizes = grid_extents[1, :] - grid_extents[0, :]
            padding_masked = padding*torch.logical_not(torch.isclose(dim_sizes, torch.zeros_like(dim_sizes)))

            grid_extents[0, :] -= padding
            grid_extents[1, :] += padding_masked

        # compute spacing
        if relative_spacing:
            rec_spacing = recorder_array.avg_spacing
            grid_spacing *= rec_spacing

        # create grid
        grid = cls(
            grid_extents=grid_extents,
            spacing = grid_spacing
        )
        return grid
