//! NumPy's `np.random.default_rng(seed)`: SeedSequence + PCG64 and the
//! distributions chaiNNer uses, bit for bit (NumPy 1.24).

use super::ziggurat::{FI_DOUBLE, KI_DOUBLE, WI_DOUBLE};

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;

fn hashmix(value: u32, hc: &mut u32) -> u32 {
    let mut v = value ^ *hc;
    *hc = hc.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hc);
    v ^ (v >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> 16)
}

/// `SeedSequence(seed).generate_state(n_words, np.uint64)`.
fn seed_sequence(seed: u128, n_words: usize) -> Vec<u64> {
    let mut entropy = Vec::new();
    let mut s = seed;
    loop {
        entropy.push(s as u32);
        s >>= 32;
        if s == 0 {
            break;
        }
    }
    let mut pool = [0u32; 4];
    let mut hc = INIT_A;
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hc);
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src], &mut hc));
            }
        }
    }
    for e in entropy.iter().skip(4) {
        for dst in 0..4 {
            pool[dst] = mix(pool[dst], hashmix(*e, &mut hc));
        }
    }
    let mut hb = INIT_B;
    let words: Vec<u32> = (0..n_words * 2)
        .map(|i| {
            let mut v = pool[i % 4] ^ hb;
            hb = hb.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hb);
            v ^ (v >> 16)
        })
        .collect();
    words.chunks(2).map(|w| w[0] as u64 | (w[1] as u64) << 32).collect()
}

const PCG_MULT: u128 = (2549297995355413924u128 << 64) + 4865540595714422341u128;

pub struct Generator {
    state: u128,
    inc: u128,
    /// PCG64's buffered upper half for `next_uint32`.
    uinteger: Option<u32>,
}

impl Generator {
    /// `np.random.default_rng(seed)`.
    pub fn new(seed: u128) -> Self {
        let v = seed_sequence(seed, 4);
        let initstate = (v[0] as u128) << 64 | v[1] as u128;
        let initseq = (v[2] as u128) << 64 | v[3] as u128;
        let mut g = Generator { state: 0, inc: (initseq << 1) | 1, uinteger: None };
        g.step();
        g.state = g.state.wrapping_add(initstate);
        g.step();
        g
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if let Some(u) = self.uinteger.take() {
            return u;
        }
        let n = self.next_u64();
        self.uinteger = Some((n >> 32) as u32);
        n as u32
    }

    /// NumPy's `random_interval(max)`: uniform in 0..=max by masked rejection.
    pub fn random_interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for s in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> s;
        }
        if max <= 0xffff_ffff {
            loop {
                let v = (self.next_u32() as u64) & mask;
                if v <= max {
                    return v;
                }
            }
        }
        loop {
            let v = self.next_u64() & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// `Generator.shuffle` of a 1-D array (Fisher-Yates from the end).
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.random_interval(i as u64) as usize;
            v.swap(i, j);
        }
    }

    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    pub fn standard_normal(&mut self) -> f64 {
        const R: f64 = 3.6541528853610087963519472518;
        const INV_R: f64 = 0.27366123732975827203338247596;
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * WI_DOUBLE[idx];
            if sign & 1 == 1 {
                x = -x;
            }
            if rabs < KI_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -INV_R * (-self.next_double()).ln_1p();
                    let yy = -(-self.next_double()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 { -(R + xx) } else { R + xx };
                    }
                }
            } else if (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * self.next_double() + FI_DOUBLE[idx] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_double()
    }

    /// `random_poisson` for lam < 10 (multiplication method); larger values use PTRS.
    pub fn poisson(&mut self, lam: f64) -> i64 {
        if lam >= 10.0 {
            return self.poisson_ptrs(lam);
        }
        if lam == 0.0 {
            return 0;
        }
        let enlam = (-lam).exp();
        let mut x = 0;
        let mut prod = 1.0;
        loop {
            prod *= self.next_double();
            if prod > enlam {
                x += 1;
            } else {
                return x;
            }
        }
    }

    fn poisson_ptrs(&mut self, lam: f64) -> i64 {
        let slam = lam.sqrt();
        let loglam = lam.ln();
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let invalpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = self.next_double() - 0.5;
            let v = self.next_double();
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lam + 0.43).floor() as i64;
            if us >= 0.07 && v <= vr {
                return k;
            }
            if k < 0 || (us < 0.013 && v > us) {
                continue;
            }
            if (v.ln() + invalpha.ln() - (a / (us * us) + b).ln()) <= -lam + k as f64 * loglam - libm_lgamma(k as f64 + 1.0) {
                return k;
            }
        }
    }
}

/// NumPy's `random_loggam`.
fn libm_lgamma(x: f64) -> f64 {
    const A: [f64; 10] = [
        8.333333333333333e-02, -2.777777777777778e-03, 7.936507936507937e-04, -5.952380952380952e-04, 8.417508417508418e-04,
        -1.917526917526918e-03, 6.410256410256410e-03, -2.955065359477124e-02, 1.796443723688307e-01, -1.39243221690590e+00,
    ];
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { (7.0 - x) as i64 } else { 0 };
    let mut x0 = x + n as f64;
    let x2 = 1.0 / (x0 * x0);
    let xp = 2.0 * std::f64::consts::PI;
    let mut gl0 = A[9];
    for k in (0..9).rev() {
        gl0 *= x2;
        gl0 += A[k];
    }
    let mut gl = gl0 / x0 + 0.5 * xp.ln() + (x0 - 0.5) * x0.ln() - x0;
    if x < 7.0 {
        for _ in 1..=n {
            gl -= (x0 - 1.0).ln();
            x0 -= 1.0;
        }
    }
    gl
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHUFFLE_5: [i64; 12] = [172, 79, 62, 86, 232, 100, 84, 40, 95, 23, 17, 21];
    const PERM_77: [i64; 10] = [9, 10, 38, 35, 18, 4, 2, 27, 13, 23];

    #[test]
    fn matches_numpy() {
        assert_eq!(Generator::new(0).next_u64(), 0xa30febcfd9c2825f);
        let mut g = Generator::new(12345);
        let n: Vec<f64> = (0..5).map(|_| g.normal(0.0, 1.0)).collect();
        assert_eq!(n, [-1.4238250364546312, 1.2637284581291104, -0.8706617379590857, -0.2591732349343976, -0.07534330701052097]);
        let mut g = Generator::new(7);
        let p: Vec<i64> = (0..8).map(|_| g.poisson(0.3)).collect();
        assert_eq!(p, [0, 1, 0, 0, 1, 1, 0, 0]);
        assert_eq!([g.uniform(-1.0, 1.0), g.uniform(-1.0, 1.0)], [-0.44314877579845335, -0.4902608246917508]);
        let mut g = Generator::new((1u128 << 40) + 3);
        assert_eq!([g.next_double(), g.next_double()], [0.7736560850714245, 0.9958573802012665]);
        let mut g = Generator::new(5);
        let p: Vec<i64> = (0..6).map(|_| g.poisson(25.0)).collect();
        assert_eq!(p, [25, 14, 24, 27, 32, 23]);
        let mut a: Vec<i64> = (0..256).collect();
        Generator::new(5).shuffle(&mut a);
        assert_eq!(a[..12], SHUFFLE_5);
        let mut a: Vec<i64> = (0..40).collect();
        Generator::new(77).shuffle(&mut a);
        assert_eq!(a[..10], PERM_77);
    }
}
