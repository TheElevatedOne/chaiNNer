import os

from api import GB, KB, MB, Dependency, add_package
from gpu import gpus, nvidia
from logger import logger
from system import is_arm_mac, is_linux, is_windows

general = "PyTorch uses .pth models to upscale images."

if is_arm_mac:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    package_description = general
    inst_hint = f"{general} It is the most widely-used upscaling architecture."
else:
    package_description = (
        f"{general} It runs on Nvidia GPUs (CUDA), AMD GPUs on Linux (ROCm) and"
        " Intel Arc GPUs (XPU). Without a supported GPU it installs with CPU support"
        " (which is very slow)."
    )
    inst_hint = f"{general} It is the most widely-used upscaling architecture."

PYTORCH_INDEX = "https://download.pytorch.org/whl"
# ROCm build of the PyTorch wheels (they bundle the ROCm runtime; only the
# amdgpu kernel driver with /dev/kfd is needed)
ROCM_VERSION = "rocm6.3"


def pytorch_variant() -> tuple[str | None, str]:
    """(local version suffix, wheel index) for this machine's GPU."""
    if nvidia.is_available:
        if nvidia.any_needs_legacy_cuda:
            return "cu126", f"{PYTORCH_INDEX}/cu126"
        return "cu128", f"{PYTORCH_INDEX}/cu128"
    if is_linux and gpus.has_amd_compute:
        return ROCM_VERSION, f"{PYTORCH_INDEX}/{ROCM_VERSION}"
    if (is_linux or is_windows) and gpus.has_intel_arc:
        return "xpu", f"{PYTORCH_INDEX}/xpu"
    return None, f"{PYTORCH_INDEX}/cpu"


def get_pytorch():
    if is_arm_mac:
        return [
            Dependency(
                display_name="PyTorch",
                pypi_name="torch",
                version="2.7.0",
                size_estimate=55.8 * MB,
                auto_update=False,
            ),
            Dependency(
                display_name="TorchVision",
                pypi_name="torchvision",
                version="0.22.0",
                size_estimate=1.3 * MB,
                auto_update=False,
            ),
        ]

    variant, index = pytorch_variant()
    torch_size = {
        None: 140 * MB,
        "cu126": 2 * GB,
        "cu128": 2 * GB,
        "xpu": 1.5 * GB,
    }.get(variant, 4.5 * GB)  # ROCm wheels are the largest
    return [
        Dependency(
            display_name="PyTorch",
            pypi_name="torch",
            version=f"2.7.0+{variant}" if variant else "2.7.0",
            size_estimate=torch_size,
            extra_index_url=index,
            auto_update=False,
        ),
        Dependency(
            display_name="TorchVision",
            pypi_name="torchvision",
            version=f"0.22.0+{variant}" if variant else "0.22.0",
            size_estimate=2 * MB if variant else 800 * KB,
            extra_index_url=index,
            auto_update=False,
        ),
    ]


package = add_package(
    __file__,
    id="chaiNNer_pytorch",
    name="PyTorch",
    description=package_description,
    dependencies=[
        *get_pytorch(),
        Dependency(
            display_name="FaceXLib",
            pypi_name="facexlib",
            version="0.3.0",
            size_estimate=59.6 * KB,
        ),
        Dependency(
            display_name="Einops",
            pypi_name="einops",
            version="0.6.1",
            size_estimate=42.2 * KB,
        ),
        Dependency(
            display_name="safetensors",
            pypi_name="safetensors",
            version="0.4.0",
            size_estimate=1 * MB,
        ),
        Dependency(
            display_name="Spandrel",
            pypi_name="spandrel",
            version="0.4.1",
            size_estimate=264 * KB,
        ),
        Dependency(
            display_name="Spandrel extra architectures",
            pypi_name="spandrel_extra_arches",
            version="0.2.0",
            size_estimate=83 * KB,
        ),
    ],
    icon="PyTorch",
    color="#DD6B20",
)

pytorch_category = package.add_category(
    name="PyTorch",
    description="Nodes for using the PyTorch Neural Network Framework with images.",
    icon="PyTorch",
    color="#DD6B20",
    install_hint=inst_hint,
)

logger.debug("Loaded package %s", package.name)
