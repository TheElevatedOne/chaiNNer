//! spandrel's ModelDescriptor: a detected architecture with its weights,
//! uploaded to a Burn device on first use.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow};
use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};

use super::statedict::StateDict;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tiling {
    Supported,
    Discouraged,
    Internal,
}

#[derive(Clone, Copy, Debug)]
pub struct SizeReq {
    pub minimum: usize,
    pub multiple_of: usize,
    pub square: bool,
}

impl Default for SizeReq {
    fn default() -> Self {
        SizeReq { minimum: 0, multiple_of: 1, square: false }
    }
}

impl SizeReq {
    pub fn new(minimum: usize, multiple_of: usize, square: bool) -> Self {
        let minimum = if minimum % multiple_of != 0 { (minimum / multiple_of + 1) * multiple_of } else { minimum };
        SizeReq { minimum, multiple_of, square }
    }
    pub fn padding(&self, w: usize, h: usize) -> (usize, usize) {
        let ceil = |x: usize, m: usize| x.div_ceil(m) * m;
        let mut pw = ceil(self.minimum.max(w), self.multiple_of);
        let mut ph = ceil(self.minimum.max(h), self.multiple_of);
        if self.square {
            pw = pw.max(ph);
            ph = pw;
        }
        (pw - w, ph - h)
    }
}

/// Weights on one device, by state dict key.
pub struct Params {
    pub device: Device,
    map: HashMap<String, Tensor<1>>,
    shapes: HashMap<String, Vec<usize>>,
}

impl Params {
    fn new(sd: &StateDict, extra: &StateDict, device: &Device, dtype: DType) -> Params {
        let mut map = HashMap::new();
        let mut shapes = HashMap::new();
        for (k, t) in sd.keys.iter().map(|k| (k, &sd.map[k])).chain(extra.keys.iter().map(|k| (k, &extra.map[k]))) {
            let opts = TensorCreationOptions::new(device.clone()).with_dtype(dtype);
            map.insert(k.clone(), Tensor::<1>::from_data(TensorData::new(t.data.clone(), [t.data.len()]), opts));
            shapes.insert(k.clone(), t.shape.clone());
        }
        Params { device: device.clone(), map, shapes }
    }

    /// Parameters of a helper network that has no descriptor.
    pub fn from_state(sd: &StateDict, device: &Device, dtype: DType) -> Params {
        Params::new(sd, &StateDict::default(), device, dtype)
    }

    /// Every parameter (flat), by state-dict key.
    pub fn tensors(&self) -> impl Iterator<Item = (&String, &Tensor<1>)> {
        self.map.iter()
    }

    pub fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }

    pub fn shape(&self, k: &str) -> Option<&[usize]> {
        self.shapes.get(k).map(|s| &s[..])
    }

    /// The tensor `k` with its state dict shape (rank must be D).
    pub fn get<const D: usize>(&self, k: &str) -> Result<Tensor<D>> {
        let t = self.map.get(k).ok_or_else(|| anyhow!("missing weight {k}"))?;
        let s = &self.shapes[k];
        let dims: [usize; D] = s.as_slice().try_into().map_err(|_| anyhow!("weight {k} has rank {} not {D}", s.len()))?;
        Ok(t.clone().reshape(dims))
    }

    pub fn opt<const D: usize>(&self, k: &str) -> Result<Option<Tensor<D>>> {
        if self.has(k) { self.get(k).map(Some) } else { Ok(None) }
    }
}

/// A network's forward pass (NCHW float tensors, RGB order like PyTorch).
pub trait Network: Send + Sync {
    fn forward(&self, p: &Params, x: Tensor<4>) -> Result<Tensor<4>>;

    /// Face models: `model(x, return_rgb=False, weight=weight)[0]` on a [-1, 1] input.
    fn forward_face(&self, p: &Params, x: Tensor<4>, _weight: f64) -> Result<Tensor<4>> {
        self.forward(p, x)
    }

    /// Inpainting models: `model(image, mask)` with a binary mask.
    fn forward_masked(&self, _p: &Params, _img: Tensor<4>, _mask: Tensor<4>) -> Result<Tensor<4>> {
        anyhow::bail!("Expected an Inpainting model.")
    }
}

pub struct ModelDescriptor {
    pub arch_id: &'static str,
    pub arch_name: &'static str,
    pub purpose: &'static str,
    pub tags: Vec<String>,
    pub supports_half: bool,
    pub supports_bfloat16: bool,
    pub scale: usize,
    pub in_nc: usize,
    pub out_nc: usize,
    pub size_req: SizeReq,
    pub tiling: Tiling,
    pub net: Box<dyn Network>,
    pub state: Arc<StateDict>,
    /// Weights derived at load time (fused convs, ...): uploaded, never saved.
    pub extra: StateDict,
    params: Mutex<Option<Arc<Params>>>,
    params_key: Mutex<Option<(Device, DType)>>,
}

impl std::fmt::Debug for ModelDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ModelDescriptor({} {}x {}->{})", self.arch_name, self.scale, self.in_nc, self.out_nc)
    }
}

pub struct Desc {
    pub purpose: &'static str,
    pub tags: Vec<String>,
    pub supports_half: bool,
    pub supports_bfloat16: bool,
    pub scale: usize,
    pub in_nc: usize,
    pub out_nc: usize,
    pub size_req: SizeReq,
    pub tiling: Tiling,
}

impl Desc {
    pub fn sr(scale: usize, in_nc: usize, out_nc: usize, tags: Vec<String>) -> Desc {
        Desc {
            purpose: if scale == 1 { "Restoration" } else { "SR" },
            tags,
            supports_half: true,
            supports_bfloat16: true,
            scale,
            in_nc,
            out_nc,
            size_req: SizeReq::default(),
            tiling: Tiling::Supported,
        }
    }
}

impl ModelDescriptor {
    pub fn new(arch_id: &'static str, arch_name: &'static str, d: Desc, net: Box<dyn Network>, state: StateDict) -> Self {
        ModelDescriptor {
            arch_id,
            arch_name,
            purpose: d.purpose,
            tags: d.tags,
            supports_half: d.supports_half,
            supports_bfloat16: d.supports_bfloat16,
            scale: d.scale,
            in_nc: d.in_nc,
            out_nc: d.out_nc,
            size_req: d.size_req,
            tiling: d.tiling,
            net,
            state: Arc::new(state),
            extra: StateDict::default(),
            params: Mutex::new(None),
            params_key: Mutex::new(None),
        }
    }

    /// Weights on `device` in `dtype` (cached for the last device used).
    pub fn params(&self, device: &Device, dtype: DType) -> Arc<Params> {
        let mut key = self.params_key.lock().unwrap();
        let mut p = self.params.lock().unwrap();
        if key.as_ref() != Some(&(device.clone(), dtype)) || p.is_none() {
            *p = Some(Arc::new(Params::new(&self.state, &self.extra, device, dtype)));
            *key = Some((device.clone(), dtype));
        }
        p.clone().unwrap()
    }

    /// Freshly uploaded parameters (not cached), e.g. for a capture device.
    pub fn fresh_params(&self, device: &Device, dtype: DType) -> Params {
        Params::new(&self.state, &self.extra, device, dtype)
    }

    /// Bytes of all parameters as float32 (`sum(p.numel() * 4)`).
    pub fn param_bytes(&self) -> u64 {
        self.state.map.values().map(|t| t.numel() as u64 * 4).sum()
    }
}
