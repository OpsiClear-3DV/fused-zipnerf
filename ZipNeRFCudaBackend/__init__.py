from pathlib import Path

import Framework

extension_dir = Path(__file__).parent
__extension_name__ = extension_dir.name
__install_command__ = [
    'pip', 'install',
    str(extension_dir),
    '--no-build-isolation',  # to build the extension using the current environment instead of creating a new one
]

try:
    from .ZipNeRFCudaBackend.torch_bindings.pipeline import (
        native, grid_max_value, nerf_mlp_grad_scale, Featurizer, nerf_mlp_parameters, NerfMlp, Adam,
        generate_rays, view_rays, view_rays_cached, initialize_rays, sample_uniforms, composite_and_resample,
        resample_inference, train_final, composite_final,
    )
    __all__ = [
        'native', 'grid_max_value', 'nerf_mlp_grad_scale', 'Featurizer', 'nerf_mlp_parameters', 'NerfMlp', 'Adam', 'generate_rays', 'view_rays', 'initialize_rays',
        'view_rays_cached', 'sample_uniforms', 'composite_and_resample', 'resample_inference', 'train_final', 'composite_final',
    ]
    # set up runtime compilation (the featurization kernels are read from the source tree, compiled kernels are cached)
    native.set_rtc_dirs(str(extension_dir / 'rtc' / 'cache'), str(extension_dir / 'ZipNeRFCudaBackend' / 'featurization' / 'rtc'))
except ImportError as error:
    # The framework installs missing dependencies in order. Its non-isolated
    # extension build must use the environment's Torch and nanobind headers.
    from importlib.util import find_spec

    if find_spec('nanobind') is None:
        raise Framework.ExtensionError(name='nanobind', install_command=['pip', 'install', 'nanobind>=2.5']) from error
    raise Framework.ExtensionError(name=__extension_name__, install_command=__install_command__) from error
