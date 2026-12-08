//! Burn devices: wgpu (GPU through Vulkan/Metal/DX12, any vendor) and flex
//! (pure-Rust CPU mode).

use burn::tensor::{Device, DeviceKind, Tensor};

/// Runs a tiny convolution on a device to check it works.
pub fn smoke(device: &Device) -> f32 {
    let x = Tensor::<4>::ones([1, 1, 4, 4], device);
    let w = Tensor::<4>::ones([1, 1, 3, 3], device);
    let y = burn::tensor::module::conv2d(x, w, None, burn::tensor::ops::ConvOptions::new([1, 1], [1, 1], [1, 1], 1));
    y.sum().into_scalar()
}

pub fn gpu(index: usize) -> Device {
    if index == 0 { Device::wgpu(DeviceKind::DefaultDevice) } else { Device::wgpu(DeviceKind::DiscreteGpu(index)) }
}

pub fn cpu() -> Device {
    Device::flex()
}
