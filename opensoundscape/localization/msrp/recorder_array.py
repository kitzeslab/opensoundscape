"""
Recorder Localization Array Class:
This class stores all of the (meta-)data relating to, and provides useful utilities for,
an array of synchronized recorders to be used for localization

Currently, it's not tied to the actual recordings made by the array (but it could be?)
"""
import numpy as np
import torch
import pandas as pd

class RecorderLocalizationArray(torch.nn.Module):
    """
    Recorder Localization Array Class, primarily a container to store array parameters
    """
    def __init__(self, recorder_locations: np.ndarray,
                 coordinate_offset: np.ndarray,
                 array_extents: np.ndarray,
                 recorder_ids: np.ndarray,
                 recorder_pairs: np.ndarray,
                 recorder_range: float,
                 speed_of_sound: float, samplerate: int,
                 avg_recorder_spacing: float):
        """
        Initialize a Recorder Localization Array to store information about a recorder array

        Args:
          recorder_locations: Locations of recorders in x, y, z, shape [N, 3]
          coordinate_offset: Offset (in x, y) to map recorder locations to original coordinate system, size [2]
          array_extents: the maximum extents of the array, shape [2, 3]
          recorder_ids: names/ids of recorders corresponding to recorder_locations, shape [N]
          recorder_pairs: Pairs of recorders to use, as indexes into recorder_locations, shape [M, 2]
          recorder_range: Maximum distance between recorders in a pair
          speed_of_sound: speed of sound in the array
          samplerate: recorder samplerate in Hz
          avg_recorder_spacing: average distance between the nearest recorder pairs
        """
        super().__init__()
        ### Recorder Metadata
        self.recorder_locations = torch.nn.Buffer(torch.tensor(recorder_locations))
        self.coordinate_offset = torch.nn.Buffer(torch.tensor(coordinate_offset))
        self.array_extents = torch.nn.Buffer(torch.tensor(array_extents))
        self.recorder_pairs = torch.nn.Buffer(torch.tensor(recorder_pairs))
        self.recorder_ids = recorder_ids

        ### Array Geometry Metadata
        self.n_recorders = self.recorder_locations.shape[0]
        self.n_pairs = self.recorder_pairs.shape[0]
        self.recorder_range = recorder_range
        self.avg_spacing = avg_recorder_spacing

        # Array Constants:
        self.speed_of_sound = speed_of_sound
        self.samplerate = samplerate

    @classmethod
    def from_dataframe(cls, recorder_locations: pd.DataFrame,
                       speed_of_sound: float, samplerate: int,
                       recorder_range: float):
        """
        Initialize a recorder array from a dataframe with recorder locations, and other metadata

        Args:
          recorder_locations: DataFrame with index of recorder ids/names, and columns ['x', 'y'] or ['x', 'y', 'z']
                              (if no z is provided, the z coordinate is assumed to be zero)
                              if using smaller floating point datatypes, consider having the coordinate system of the array be around (0, 0),
                              (ie don't use the lat, lon directly)
          speed_of_sound: the speed of sound within the array, in the same distance units as recorder_locations
          samplerate: recorder samplerate
          recorder_range: maximum distance between recorders in an evaluated recorder pair
        """
        recorder_locations = recorder_locations.copy()
        ### Add z coordinate if it doesn't exist
        if 'z' not in recorder_locations.columns:
            recorder_locations['z'] = 0

        # get columns into correct order
        recorder_locations_df = recorder_locations[['x', 'y', 'z']]

        ### get array data
        recorder_locations = recorder_locations_df.to_numpy()
        recorder_ids = recorder_locations_df.index.to_numpy(str)

        # get the array extents
        array_extents = np.stack([
            recorder_locations.min(axis=0),
            recorder_locations.max(axis=0)
        ])

        # center the array on coordinate (0, 0)
        coordinate_offset = array_extents.mean(axis=0)
        recorder_locations = recorder_locations - coordinate_offset
        array_extents = array_extents - coordinate_offset

        # compute distance from each recorder to every other recorder
        rec_distance_matrix = np.linalg.norm(recorder_locations[None, :] - recorder_locations[:, None], axis=-1)
        rec_distance_matrix[rec_distance_matrix <= 0] = rec_distance_matrix.max() + 1

        # compute average array spacing, which is the average distance from a recorder to it's nearest neighbor
        avg_recorder_spacing = rec_distance_matrix[..., 1:].min(axis=0).mean() # since the matrix is upper triangular, we can get a stray

        # get adjacency matrix for recorder pairs
        rec_adjacency_matrix = np.triu(rec_distance_matrix < recorder_range, 1)
        # convert to pairs
        recorder_pairs = np.stack(np.nonzero(rec_adjacency_matrix)).T

        # create the recorderarray object
        array = cls(
            recorder_locations=recorder_locations,
            coordinate_offset=coordinate_offset,
            array_extents=array_extents,
            recorder_ids=recorder_ids,
            recorder_pairs=recorder_pairs,
            recorder_range=recorder_range,
            speed_of_sound=speed_of_sound,
            samplerate=samplerate,
            avg_recorder_spacing=avg_recorder_spacing
        )

        return array

    def get_pairs(self, recorder_ids):
        """
        Get all of the pairs with the recorders in recorder_ids in them, returns as a torch tensor
        """
        recorder_pair_mask = torch.zeros(self.recorder_pairs.shape[0], device=self.recorder_pairs.device)
        for num, recname in enumerate(self.recorder_ids):
            if recname in recorder_ids:
                # get the pairs corresponding to that recorder
                rec_idxs = torch.logical_or((self.recorder_pairs[:, 0] == num),
                                            (self.recorder_pairs[:, 1] == num))

                recorder_pair_mask = torch.logical_or(recorder_pair_mask, rec_idxs)

        # get the pertinent pairs
        rec_pairs = self.recorder_pairs[recorder_pair_mask, :].clone()

        return rec_pairs, recorder_pair_mask
