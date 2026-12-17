import os
from pathlib import Path

_DLL_HANDLES = []
if os.name == 'nt':
    cuda_path = os.environ.get('CUDA_PATH')
    if cuda_path:
        for subdir in ('bin', os.path.join('bin', 'x64')):
            dll_dir = Path(cuda_path) / subdir
            if dll_dir.is_dir():
                _DLL_HANDLES.append(os.add_dll_directory(str(dll_dir)))

from ZipNeRFCudaBackend import _C as native

grid_max_value = native.grid_max_value
nerf_mlp_grad_scale = native.nerf_mlp_grad_scale
Featurizer = native.Featurizer
nerf_mlp_parameters = native.nerf_mlp_parameters
NerfMlp = native.NerfMlp
Adam = native.Adam
generate_rays = native.generate_rays
view_rays = native.view_rays
view_rays_cached = native.view_rays_cached
resample_inference = native.resample_inference
initialize_rays = native.initialize_rays
sample_uniforms = native.sample_uniforms
composite_and_resample = native.composite_and_resample
train_final = native.train_final
composite_final = native.composite_final
