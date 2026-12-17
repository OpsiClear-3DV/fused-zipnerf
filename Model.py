"""ZipNeRF/Model.py"""

import torch

import Framework
from Methods.Base.Model import BaseModel
from Methods.ZipNeRF.ZipNeRFCudaBackend import native


class HashGrid(torch.nn.Module):
    """Stores a multiresolution hash grid (dense coarse levels) in a single table."""

    def __init__(self, n_levels: int, n_features_per_level: int, log2_hashmap_size: int, base_resolution: int, per_level_scale: float) -> None:
        super().__init__()
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.max_value = native.grid_max_value
        table = torch.empty(0)
        self.sizes, self.level_entries, self.offsets, self.n_output_features = native.initialize_grid(
            table, n_levels, n_features_per_level, log2_hashmap_size, base_resolution, per_level_scale)
        self.table = torch.nn.Parameter(table)

    def level_tables(self) -> list[torch.Tensor]:
        return native.level_views(self.table, self.level_entries)

    def scale_feature_magnitudes(self) -> torch.Tensor:
        return native.scale_feature_magnitudes(self.table, self.level_entries)


@Framework.Configurable.configure(
    N_SAMPLES=[64, 64, 32],  # samples per ray for the two proposal levels and the NeRF level
    PROPOSAL_POWERS=[1.0, 1.0],  # sampling-weight exponent per proposal, after annealing
    SPARSE_REFINEMENT=0,  # correction passes for the final resampling step (0, 1, or 2)
    GRID_QUADRATURE=[6, 6, 6],  # cone integration nodes per interval for each grid (1, 2, or 6)
    FP16_FINAL_GRID=False,  # use half-precision final-grid weights for inference only
    RAYDIST_POWER=-1.5,  # power ladder curve that spaces the samples along the rays (must not be 0 or 1)
    RAYDIST_PREMULT=2.0,
    HASHGRID_N_LEVELS=[6, 8, 10],  # resolution levels of the hash grid of each sampling level
    HASHGRID_N_FEATURES_PER_LEVEL=[1, 1, 4],
    HASHGRID_LOG2_HASHMAP_SIZE=21,
    HASHGRID_BASE_RESOLUTION=16,
    HASHGRID_PER_LEVEL_SCALE=2.0,
    MLP_DENSITY_WIDTH=64,  # hidden width of the density MLPs of all levels
    MLP_BOTTLENECK_WIDTH=256,
    MLP_VIEW_WIDTH=256,  # width of the three view-dependent layers of the NeRF MLP
    DIRECTION_ENCODING_DEGREE=4,
)
class ZipNeRFModel(BaseModel):
    """Defines the ZipNeRF model (https://github.com/jonbarron/camp_zipnerf): a hash grid and an MLP per sampling level."""

    def build(self) -> 'ZipNeRFModel':
        """Builds the model."""
        self.grids = torch.nn.ModuleList([
            HashGrid(n_levels, n_features_per_level, self.HASHGRID_LOG2_HASHMAP_SIZE, self.HASHGRID_BASE_RESOLUTION, self.HASHGRID_PER_LEVEL_SCALE)
            for n_levels, n_features_per_level in zip(self.HASHGRID_N_LEVELS, self.HASHGRID_N_FEATURES_PER_LEVEL, strict=True)
        ])
        self.proposal_layout, self.nerf_layout, proposal, nerf, scales = native.initialize_model(self, self.get_default_parameters())
        self.register_buffer('scale_magnitudes', scales)
        self.proposal_mlp_params = torch.nn.Parameter(proposal)
        self.nerf_mlp_params = torch.nn.Parameter(nerf)
        return self

    def ray_warp(self, near: float, far: float) -> tuple[float, ...]:
        """Returns the constants of the mapping between normalized and metric ray distances."""
        return native.ray_warp(near, far, self.RAYDIST_POWER, self.RAYDIST_PREMULT)

    def level_scale_magnitudes(self) -> list[torch.Tensor]:
        """Returns views of the scale feature magnitudes per grid."""
        return native.level_views(self.scale_magnitudes, self.HASHGRID_N_LEVELS)

    def proposal_parameter(self, level: int, name: str, buffer: torch.Tensor | None = None) -> torch.Tensor:
        """Returns a proposal MLP tensor as a view into the parameter buffer or the given buffer."""
        return self.proposal_layout.view(self.proposal_mlp_params if buffer is None else buffer, f'{level}.{name}')

    def proposal_mlp(self, level: int) -> tuple[torch.Tensor, ...]:
        """Returns the tensors (w0, b0, w1, b1) of a proposal MLP."""
        return native.proposal_mlp(self, level, self.proposal_mlp_params)

    def nerf_parameter(self, name: str, buffer: torch.Tensor | None = None) -> torch.Tensor:
        """Returns a NeRF MLP tensor as a view into the parameter buffer or the given buffer."""
        return self.nerf_layout.view(self.nerf_mlp_params if buffer is None else buffer, name)
