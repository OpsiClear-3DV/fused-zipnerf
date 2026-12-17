"""ZipNeRF/utils.py"""

from Cameras.Perspective import PerspectiveCamera
from Methods.ZipNeRF.ZipNeRFCudaBackend import native

next_multiple = native.next_multiple
ray_warp = native.ray_warp
schlick_bias = native.schlick_bias


def pixel_radius(camera: PerspectiveCamera) -> float:
    """Returns the cone radius at unit distance (2 / sqrt(12) times the mean pixel size)."""
    return native.pixel_radius(camera.focal_x, camera.focal_y)
