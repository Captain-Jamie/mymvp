# --------------------------------------------------------
# Modified from
# https://github.com/OpenGVLab/InternImage
# --------------------------------------------------------

import os
import glob

import torch

from torch.utils.cpp_extension import CUDA_HOME
from torch.utils.cpp_extension import CppExtension
from torch.utils.cpp_extension import CUDAExtension

from setuptools import find_packages
from setuptools import setup

requirements = ["torch", "torchvision"]


def get_extensions():
    this_dir = os.path.dirname(os.path.abspath(__file__))
    extensions_dir = os.path.join(this_dir, "src")

    main_file = glob.glob(os.path.join(extensions_dir, "*.cpp"))
    source_cpu = glob.glob(os.path.join(extensions_dir, "cpu", "*.cpp"))
    source_cuda = glob.glob(os.path.join(extensions_dir, "cuda", "*.cu"))

    sources = main_file + source_cpu
    extension = CppExtension

    # 【修正 1】在 Linux 上, C++ 标志应该是 -D...
    # 我们也在这里添加 -std=c++14
    extra_compile_args = {"cxx": ["-D_DISABLE_STL_HOST_AWARE_CHECK", "-std=c++14"]}
    define_macros = []

    if torch.cuda.is_available() and CUDA_HOME is not None:
        extension = CUDAExtension
        sources += source_cuda
        define_macros += [("WITH_CUDA", None)]

        # 【修正 2】同样, 传递给 nvcc 和 Xcompiler 的标志也应该是 -D...
        extra_compile_args["nvcc"] = [
            "-allow-unsupported-compiler",
            "-Xcompiler",
            "-D_DISABLE_STL_HOST_AWARE_CHECK",  # 修正 /D 为 -D
            "-D_DISABLE_STL_HOST_AWARE_CHECK",
            "-std=c++14"
        ]
    else:
        raise NotImplementedError('Cuda is not availabel')

    sources = [os.path.join(extensions_dir, s) for s in sources]
    include_dirs = [extensions_dir]

    # 【修正 3】必须删除这个错误合并！
    # 原始代码中的这部分逻辑是错误的, 它会导致 cxx 编译器收到 nvcc 专用标志
    # if "cxx" in extra_compile_args and "nvcc" in extra_compile_args:
    #     extra_compile_args["cxx"].extend(extra_compile_args["nvcc"])

    ext_modules = [
        extension(
            "DSCN",
            sources,
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args, # 字典会在这里被 PyTorch 正确处理
        )
    ]
    return ext_modules


setup(
    name="DSCN",
    version="0.1",
    author="Zewen Yu, based on InternImage ops_dcnv3",
    url=None,
    description=
    "PyTorch Wrapper for CUDA Functions of Deformable Strip Convolution (DSCN)",
    packages=find_packages(exclude=(
        "configs",
        "tests",
    )),
    ext_modules=get_extensions(),
    cmdclass={"build_ext": torch.utils.cpp_extension.BuildExtension},
)