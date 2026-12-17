import os
from pathlib import Path

import nanobind
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

__author__ = 'Florian Hahlbohm'
__description__ = 'CUDA backend of ZipNeRF: runtime-compiled multisampled hash grid featurization with fused MLPs, sampling, and losses.'

ENABLE_FASTMATH = True  # set to False to disable fast math optimizations (e.g., for debugging)
ENABLE_NVCC_LINEINFO = False  # set to True for profiling kernels with Nsight Compute (overhead is minimal)

module_root = Path(__file__).parent.absolute()
extension_name = module_root.name
extension_root = module_root / extension_name
nb_include = Path(nanobind.include_dir())

# The kernels in featurization/rtc are compiled at runtime.
# These pipeline kernels are only used by the standalone native executable.
STANDALONE_ONLY = {'allocation.cu', 'junction.cu', 'quant_grid.cu'}
sources = [
    *(p for p in sorted(extension_root.glob('*/src/**/*.cu')) if p.name not in STANDALONE_ONLY),
    *sorted(extension_root.glob('*/src/**/*.cpp')),
    *sorted(extension_root.glob('torch_bindings/*.cpp')),
    Path(nanobind.source_dir()) / 'nb_combined.cpp',
]
include_dirs = [
    *sorted(extension_root.glob('*/include')),
    extension_root / 'torch_bindings',
    nb_include,
    nb_include.parent / 'ext/robin_map/include',
]

# set up compiler flags
cxx_flags = ['/std:c++17', '/bigobj'] if os.name == 'nt' else ['-std=c++17', '-fno-strict-aliasing', '-fvisibility=hidden']
cxx_flags.append('-DNB_DOMAIN=zipnerf_cuda')
nvcc_flags = ['-std=c++17', '--expt-relaxed-constexpr']
if ENABLE_FASTMATH:
    cxx_flags.append('/O2' if os.name == 'nt' else '-O3')
    nvcc_flags.append('-O3')
    nvcc_flags.append('-use_fast_math')
if ENABLE_NVCC_LINEINFO:
    nvcc_flags.append('-lineinfo')

# define the CUDA extension
extension = CUDAExtension(
    name=f'{extension_name}._C',
    sources=[str(path) for path in sources],
    include_dirs=[str(path) for path in include_dirs],
    extra_compile_args={
        'cxx': cxx_flags,
        'nvcc': nvcc_flags
    },
    libraries=['cuda', 'nvrtc', 'cublasLt'],
)

# set up the package
setup(
    name=extension_name,
    author=__author__,
    packages=[f'{extension_name}.torch_bindings'],
    ext_modules=[extension],
    description=__description__,
    cmdclass={'build_ext': BuildExtension}
)
