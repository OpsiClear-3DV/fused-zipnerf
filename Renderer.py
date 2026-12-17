"""ZipNeRF/Renderer.py"""

from dataclasses import astuple
from typing import Any

import Framework
import torch
from Cameras.Equirectangular import EquirectangularCamera
from Cameras.Perspective import PerspectiveCamera
from Cameras.utils import RadialTangentialDistortion
from Datasets.utils import View
from Methods.Base.Model import BaseModel
from Methods.Base.Renderer import BaseRenderer
from Methods.ZipNeRF.Model import ZipNeRFModel
from Methods.ZipNeRF.utils import pixel_radius
from Methods.ZipNeRF.ZipNeRFCudaBackend import native
from Visual.utils import apply_color_map


@Framework.Configurable.configure(
    RAY_BATCH_SIZE=65_536,
    TENSOR_PROPOSALS=False,  # opt into Tensor Core proposal density inference where supported
    PROPOSAL_TILE=1,  # image-only proposal stride (1 off, 2–8 share one distribution per tile)
    INTERPOLATE_PROPOSALS=False,  # interpolate neighboring tile quantiles instead of using the nearest tile
    RECURRENT_GROUP=0,  # 0 disables feedback; otherwise refine one ray per Morton group
    RECURRENT_SPLITS=2,  # child intervals replacing one selected interval
    RECURRENT_CRITERION=0,  # 0: opacity uncertainty, 1: color contrast, 2: uniform ray control
    RENDER_EXTRAS=False,  # if True, inference also outputs the opacity and the depth
    USE_MEDIAN_DEPTH=False,  # if True, the depth is the median depth instead of the expected depth
)
class ZipNeRFRenderer(BaseRenderer):
    """Renders ZipNeRF with runtime-compiled grid kernels and fused fp16 inference, with a cuBLASLt training/fallback path."""

    def __init__(self, model: BaseModel) -> None:
        super().__init__(model, [ZipNeRFModel])
        self.pixel_order_key: tuple[int, int] | None = None
        self.pixel_order_indices: torch.Tensor | None = None
        self.packed_weights: torch.Tensor | None = None
        self.packed_view_weights: torch.Tensor | None = None
        self.packed_final_grid: torch.Tensor | None = None
        self.packed_iteration = -1
        self.ray_direction_cache = None
        self.background_cache = None
        self.initial_interval_cache = None
        self.featurizers, self.nerf_mlp = native.renderer_operators(self.model)

    def render_rays_training(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        radii: torch.Tensor,
        encoded_directions: torch.Tensor,
        sdist: torch.Tensor,
        tdist: torch.Tensor,
        near: float,
        far: float,
        scale_magnitudes: list[torch.Tensor],
        seed: int,
        anneal: float,
    ) -> dict[str, Any]:
        """Renders a ray batch for training, returning everything the backward needs."""
        return native.render_rays_training(
            self, (origins, directions, radii, encoded_directions, sdist, tdist),
            self.model.ray_warp(near, far), scale_magnitudes, seed, anneal)

    @torch.no_grad()
    def evaluate_rays_inference(
        self,
        rays: tuple[torch.Tensor, ...],
        near: float,
        far: float,
        scale_magnitudes: list[torch.Tensor],
        nerf_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns final MLP outputs and edges for independent rays, without image proposal tiling."""
        return native.evaluate_rays_inference(self, rays, self.model.ray_warp(near, far), scale_magnitudes, nerf_weights)

    @torch.no_grad()
    def render_rays_inference(
        self,
        rays: tuple[torch.Tensor, ...],
        near: float,
        far: float,
        background: torch.Tensor,
        scale_magnitudes: list[torch.Tensor],
        nerf_weights: torch.Tensor,
        pixel_indices: torch.Tensor,
        rgb: torch.Tensor,
        alpha: torch.Tensor,
        depth: torch.Tensor,
    ) -> None:
        """Renders independent rays without image proposal tiling, skipping empty image buffers."""
        native.render_rays_inference(
            self, rays, self.model.ray_warp(near, far), background, scale_magnitudes, nerf_weights,
            pixel_indices, rgb, alpha, depth, self.USE_MEDIAN_DEPTH)

    def pixel_order(self, width: int, height: int) -> torch.Tensor:
        """Returns the pixel indices in Morton order, so that each ray batch covers compact image tiles."""
        if self.pixel_order_key != (width, height):
            self.pixel_order_indices = native.pixel_order(width, height, self.model.nerf_mlp_params)
            self.pixel_order_key = (width, height)
        return self.pixel_order_indices

    def nerf_weights(self) -> torch.Tensor:
        """Refresh inference weights together after a training iteration or checkpoint load."""
        if self.packed_iteration != self.model.num_iterations_trained:
            self.packed_weights, self.packed_view_weights, self.packed_final_grid = native.pack_inference(self)
            self.packed_iteration = self.model.num_iterations_trained
        return self.packed_weights

    @staticmethod
    def ray_direction_key(camera) -> tuple | None:
        """Keys the supported cameras by values, independently of GUI camera snapshots."""
        if type(camera) is EquirectangularCamera:
            return (type(camera), camera.width, camera.height)
        if type(camera) is not PerspectiveCamera:
            return None
        distortion = camera.distortion
        if distortion is not None and type(distortion) is not RadialTangentialDistortion:
            return None
        distortion_key = None if distortion is None else astuple(distortion)
        return (type(camera), camera.width, camera.height, camera.focal_x, camera.focal_y,
                camera.center_x, camera.center_y, distortion_key)

    def local_ray_directions(self, camera) -> torch.Tensor:
        key = self.ray_direction_key(camera)
        if key is None:
            return camera.compute_local_ray_directions()
        if self.ray_direction_cache is None or self.ray_direction_cache[0] != key:
            self.ray_direction_cache = (key, camera.compute_local_ray_directions(enable_cache=False))
        return self.ray_direction_cache[1]

    @staticmethod
    def camera_pose(view, device: torch.device) -> torch.Tensor:
        """Upload poses asynchronously; pinned allocation lifetime is tracked by PyTorch."""
        if device.type != 'cuda' or not hasattr(view, 'c2w_numpy'):
            return view.c2w[:3].contiguous()
        host_pose = torch.empty((3, 4), dtype=torch.float32, device='cpu', pin_memory=True)
        host_pose.copy_(torch.from_numpy(view.c2w_numpy[:3]))
        return host_pose.to(device=device, non_blocking=True)

    def background(self, camera, device: torch.device) -> torch.Tensor:
        color = camera.shared_settings.background_color_numpy
        key = (color.tobytes(), device)
        if self.background_cache is None or self.background_cache[0] != key:
            if device.type == 'cuda':
                host_color = torch.empty(3, dtype=torch.float32, device='cpu', pin_memory=True)
                host_color.copy_(torch.from_numpy(color))
                value = host_color.to(device=device, non_blocking=True)
            else:
                value = torch.as_tensor(color, device=device)
            self.background_cache = (key, value)
        return self.background_cache[1]

    def graph_inputs(self) -> tuple:
        """Hold the cached allocations read by a graph even after a later eager render replaces them."""
        return (self.pixel_order_indices, self.ray_direction_cache, self.background_cache,
                self.packed_weights, self.packed_view_weights, self.packed_final_grid, self.initial_interval_cache)

    @torch.no_grad()
    def render_image(self, view: View, to_chw: bool = False, benchmark: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        camera = view.camera
        order = self.pixel_order(camera.width, camera.height)
        local_directions = self.local_ray_directions(camera)
        c2w = self.camera_pose(view, local_directions.device)
        radius = pixel_radius(camera)
        warp = self.model.ray_warp(camera.near_plane, camera.far_plane)
        background = self.background(camera, local_directions.device)
        self.nerf_weights()
        return native.render_image(
            self, order, local_directions, c2w, radius, warp, background, camera.width, camera.height,
            self.RAY_BATCH_SIZE, self.RENDER_EXTRAS, self.USE_MEDIAN_DEPTH, to_chw)

    def postprocess_outputs(self, outputs: dict[str, torch.Tensor], *_) -> dict[str, torch.Tensor]:
        """Postprocesses the model outputs, returning tensors of shape 3xHxW."""
        outputs_color = native.render_colors(outputs)
        if 'alpha' in outputs:
            outputs_color['depth'] = apply_color_map(
                color_map='SPECTRAL', image=outputs['depth'], mask=outputs['alpha'], interpolate=True)
        return outputs_color
