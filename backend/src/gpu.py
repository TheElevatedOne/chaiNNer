"""
GPU detection for all vendors.

- NVIDIA: NVML (pynvml), as before.
- AMD on Linux: the amdgpu driver's sysfs files (no ROCm install needed to
  detect the card; PyTorch's ROCm wheels bring their own runtime).
- Intel on Linux: sysfs (i915/xe), for Intel Arc / XPU PyTorch wheels.

`gpus` lists every detected device; `nvidia` is kept for NVIDIA-only
features (CUDA wheels, TensorRT).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from logger import logger
from system import is_linux

try:
    import pynvml as nv
except Exception:  # pragma: no cover - pynvml is a server dependency
    nv = None  # type: ignore


@dataclass
class MemoryUsage:
    total: int
    used: int
    free: int


# ---------------------------------------------------------------- NVIDIA

if nv is not None:
    _FP16_ARCH_ABILITY_MAP = {
        nv.NVML_DEVICE_ARCH_KEPLER: False,
        nv.NVML_DEVICE_ARCH_MAXWELL: False,
        nv.NVML_DEVICE_ARCH_PASCAL: False,
        nv.NVML_DEVICE_ARCH_VOLTA: True,
        nv.NVML_DEVICE_ARCH_TURING: True,
        nv.NVML_DEVICE_ARCH_AMPERE: True,
        nv.NVML_DEVICE_ARCH_ADA: True,
        nv.NVML_DEVICE_ARCH_HOPPER: True,
        nv.NVML_DEVICE_ARCH_UNKNOWN: False,
    }
else:
    _FP16_ARCH_ABILITY_MAP = {}


@dataclass(frozen=True)
class NvDevice:
    index: int
    handle: object
    name: str
    vendor: str = "nvidia"

    @staticmethod
    def from_index(index: int) -> NvDevice:
        assert nv is not None
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        return NvDevice(index=index, handle=handle, name=nv.nvmlDeviceGetName(handle))

    @cached_property
    def architecture(self) -> int:
        assert nv is not None
        # older drivers don't have nvmlDeviceGetArchitecture
        try:
            return nv.nvmlDeviceGetArchitecture(self.handle)
        except Exception:
            return nv.NVML_DEVICE_ARCH_UNKNOWN

    @cached_property
    def compute_capability(self) -> tuple[int, int] | None:
        assert nv is not None
        try:
            return nv.nvmlDeviceGetCudaComputeCapability(self.handle)
        except Exception:
            return None

    @property
    def supports_fp16(self) -> bool:
        assert nv is not None
        arch = self.architecture
        # Turing also contains the GTX 1600 cards, which do not support FP16.
        if arch == nv.NVML_DEVICE_ARCH_TURING:
            return "RTX" in self.name
        # future architectures will support FP16
        return _FP16_ARCH_ABILITY_MAP.get(arch, arch > nv.NVML_DEVICE_ARCH_HOPPER)

    def get_current_vram_usage(self) -> MemoryUsage:
        assert nv is not None
        info = nv.nvmlDeviceGetMemoryInfo(self.handle)
        return MemoryUsage(info.total, info.used, info.free)  # type: ignore


class NvInfo:
    def __init__(self, devices: Sequence[NvDevice], clean_up: Callable[[], None]):
        self.__devices: Sequence[NvDevice] = devices
        self.__clean_up = clean_up

    @staticmethod
    def unavailable():
        return NvInfo([], lambda: None)

    def __del__(self):
        self.__clean_up()

    @property
    def devices(self) -> Sequence[NvDevice]:
        return self.__devices

    @property
    def is_available(self):
        return len(self.devices) > 0

    @property
    def all_support_fp16(self) -> bool:
        return all(gpu.supports_fp16 for gpu in self.devices)

    @property
    def any_needs_legacy_cuda(self) -> bool:
        """CUDA 12.8 dropped Pascal (GTX 1000) and older; those need CUDA 12.6."""
        if nv is None:
            return False
        return any(
            gpu.architecture
            in (
                nv.NVML_DEVICE_ARCH_PASCAL,
                nv.NVML_DEVICE_ARCH_MAXWELL,
                nv.NVML_DEVICE_ARCH_KEPLER,
            )
            for gpu in self.devices
        )

    @cached_property
    def driver_major_version(self) -> int | None:
        if nv is None:
            return None
        try:
            return int(nv.nvmlSystemGetDriverVersion().split(".")[0])
        except Exception:
            return None


def _is_real_nvidia(device: NvDevice) -> bool:
    """
    NVML shims such as ZLUDA's report AMD/Intel GPUs as Nvidia devices; those
    must not get CUDA wheels or TensorRT.
    """
    assert nv is not None
    if "ZLUDA" in device.name.upper():
        return False
    try:
        pci = nv.nvmlDeviceGetPciInfo(device.handle)
        vendor = pci.pciDeviceId & 0xFFFF
        if vendor and vendor != 0x10DE:
            return False
    except Exception:
        pass
    return True


def _get_nvidia_info() -> NvInfo:
    if nv is None:
        return NvInfo.unavailable()
    try:
        nv.nvmlInit()
    except Exception as e:
        if isinstance(e, nv.NVMLError):
            logger.info("No Nvidia GPU found, or invalid driver installed.")
        else:
            logger.info("Unknown error when initializing NVML: %s", e)
        return NvInfo.unavailable()

    def shutdown():
        try:
            nv.nvmlShutdown()
        except Exception:
            logger.warning("Failed to shut down NVML.", exc_info=True)

    try:
        count = nv.nvmlDeviceGetCount()
        devices = [NvDevice.from_index(i) for i in range(count)]
        real = [d for d in devices if _is_real_nvidia(d)]
        for d in devices:
            if d not in real:
                logger.info("Ignoring non-Nvidia device reported by NVML: %s", d.name)
        if not real:
            shutdown()
            return NvInfo.unavailable()
        return NvInfo(real, shutdown)
    except Exception as e:
        logger.info("Unknown error when querying Nvidia GPUs: %s", e)
        shutdown()
        return NvInfo.unavailable()


# ---------------------------------------------------------------- sysfs (AMD, Intel)


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except Exception:
        return None


def _kfd_gfx_targets() -> dict[str, str]:
    """PCI location → gfx target (e.g. "gfx1031") from the KFD topology."""
    out: dict[str, str] = {}
    nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    if not nodes.is_dir():
        return out
    for node in nodes.iterdir():
        props = _read(node / "properties")
        if not props:
            continue
        values = dict(
            line.split(" ", 1) for line in props.splitlines() if " " in line
        )
        version = int(values.get("gfx_target_version", "0"))
        if version == 0:
            continue
        major, minor, step = version // 10000, (version // 100) % 100, version % 100
        location = int(values.get("location_id", "0"))
        domain = int(values.get("domain", "0"))
        bus, dev, fn = (location >> 8) & 0xFF, (location >> 3) & 0x1F, location & 0x7
        pci = f"{domain:04x}:{bus:02x}:{dev:02x}.{fn:x}"
        out[pci] = f"gfx{major}{minor:x}{step:x}"
    return out


@dataclass(frozen=True)
class SysfsDevice:
    index: int
    vendor: str  # "amd" | "intel"
    name: str
    path: Path
    gfx: str | None = None

    @property
    def supports_fp16(self) -> bool:
        if self.vendor == "amd":
            # GCN 5 (Vega, gfx9) and newer have fast packed FP16
            return self.gfx is None or not self.gfx.startswith("gfx8")
        # Intel Arc (Xe-HPG) and newer
        return True

    def get_current_vram_usage(self) -> MemoryUsage:
        total = _read(self.path / "mem_info_vram_total")
        used = _read(self.path / "mem_info_vram_used")
        if total is None or used is None:
            # Intel xe exposes per-tile usage elsewhere; report unknown
            return MemoryUsage(0, 0, 0)
        t, u = int(total), int(used)
        return MemoryUsage(t, u, t - u)


def _pci_name(vendor: str, device: str) -> str | None:
    """Marketing name from the system's pci.ids (e.g. "Navi 22 [Radeon RX 6700 XT]")."""
    vendor, device = vendor.lower().removeprefix("0x"), device.lower().removeprefix("0x")
    for path in ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids", "/usr/share/pci.ids"):
        try:
            in_vendor = False
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("#") or not line.strip():
                        continue
                    if not line.startswith("\t"):
                        if in_vendor:
                            return None
                        in_vendor = line.startswith(vendor + "  ")
                    elif in_vendor and line.startswith("\t" + device + "  "):
                        return line.strip()[len(device) :].strip()
        except OSError:
            continue
    return None


def _amd_name(device: Path, gfx: str | None) -> str:
    name = _read(device / "product_name")
    if name:
        return name
    pci = _pci_name(_read(device / "vendor") or "", _read(device / "device") or "")
    if pci:
        return pci
    return f"AMD Radeon ({gfx})" if gfx else "AMD Radeon GPU"


def _get_sysfs_devices() -> list[SysfsDevice]:
    if not is_linux:
        return []
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return []
    gfx_targets = _kfd_gfx_targets()
    devices: list[SysfsDevice] = []
    seen: set[str] = set()
    for card in sorted(drm.iterdir()):
        if not card.name.startswith("card") or "-" in card.name:
            continue
        device = (card / "device").resolve()
        if str(device) in seen:
            continue
        seen.add(str(device))
        vendor_id = _read(device / "vendor")
        pci = device.name
        if vendor_id == "0x1002":
            gfx = gfx_targets.get(pci)
            # skip APU-less display adapters without compute (no kfd node) only
            # when kfd exists at all; otherwise keep the card for VRAM stats
            devices.append(
                SysfsDevice(len(devices), "amd", _amd_name(device, gfx), device, gfx)
            )
        elif vendor_id == "0x8086":
            driver = Path(os.path.realpath(device / "driver")).name
            if driver in ("i915", "xe"):
                devices.append(
                    SysfsDevice(len(devices), "intel", "Intel GPU", device, None)
                )
    return devices


# ---------------------------------------------------------------- all vendors


class GpuInfo:
    def __init__(self, nvidia: NvInfo, others: Sequence[SysfsDevice]):
        self.nvidia = nvidia
        self.amd: list[SysfsDevice] = [d for d in others if d.vendor == "amd"]
        self.intel: list[SysfsDevice] = [d for d in others if d.vendor == "intel"]

    @property
    def devices(self) -> list[NvDevice | SysfsDevice]:
        return [*self.nvidia.devices, *self.amd, *self.intel]

    @property
    def has_amd_compute(self) -> bool:
        """An AMD GPU usable by ROCm (amdgpu with the KFD compute interface)."""
        return any(d.gfx for d in self.amd) and Path("/dev/kfd").exists()

    @property
    def has_intel_arc(self) -> bool:
        return len(self.intel) > 0

    @property
    def all_support_fp16(self) -> bool:
        devices = self.devices
        return len(devices) > 0 and all(d.supports_fp16 for d in devices)


nvidia = _get_nvidia_info()
gpus = GpuInfo(nvidia, _get_sysfs_devices())

if gpus.amd:
    logger.info(
        "AMD GPU(s): %s (ROCm compute %s)",
        ", ".join(f"{d.name} [{d.gfx or '?'}]" for d in gpus.amd),
        "available" if gpus.has_amd_compute else "unavailable: no /dev/kfd",
    )

__all__ = ["GpuInfo", "MemoryUsage", "NvDevice", "NvInfo", "SysfsDevice", "gpus", "nvidia"]
