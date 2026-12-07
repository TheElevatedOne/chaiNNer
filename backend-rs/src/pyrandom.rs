//! Python's `random.Random` (MT19937 with CPython's seeding), so seeds give
//! the same numbers as the Python backend.

use sha2::{Digest, Sha512};

pub struct PyRandom {
    mt: [u32; 624],
    index: usize,
}

impl PyRandom {
    fn init_genrand(s: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = s;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Self { mt, index: 624 }
    }

    fn init_by_array(key: &[u32]) -> Self {
        let mut r = Self::init_genrand(19650218);
        let mt = &mut r.mt;
        let n = 624usize;
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = n.max(key.len());
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= n {
                mt[0] = mt[n - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        k = n - 1;
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= n {
                mt[0] = mt[n - 1];
                i = 1;
            }
            k -= 1;
        }
        mt[0] = 0x8000_0000;
        r
    }

    /// From little-endian bytes of a non-negative integer.
    fn from_le_bytes(bytes: &[u8]) -> Self {
        let mut key: Vec<u32> = bytes
            .chunks(4)
            .map(|c| {
                let mut b = [0u8; 4];
                b[..c.len()].copy_from_slice(c);
                u32::from_le_bytes(b)
            })
            .collect();
        while key.len() > 1 && *key.last().unwrap() == 0 {
            key.pop();
        }
        if key.is_empty() {
            key.push(0);
        }
        Self::init_by_array(&key)
    }

    /// `Random(n)` for an integer seed (the sign is ignored, like CPython).
    pub fn from_int(n: i128) -> Self {
        Self::from_le_bytes(&n.unsigned_abs().to_le_bytes())
    }

    /// `Random(b)` for a bytes seed (version 2: bytes + sha512(bytes)).
    pub fn from_bytes(b: &[u8]) -> Self {
        let mut all = b.to_vec();
        all.extend_from_slice(&Sha512::digest(b));
        all.reverse(); // big-endian integer -> little-endian bytes
        Self::from_le_bytes(&all)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[i] = v;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    pub fn getrandbits(&mut self, k: u32) -> u128 {
        if k == 0 {
            return 0;
        }
        if k <= 32 {
            return (self.next_u32() >> (32 - k)) as u128;
        }
        let mut out: u128 = 0;
        let mut remaining = k;
        let mut shift = 0;
        while remaining > 0 {
            let mut r = self.next_u32();
            if remaining < 32 {
                r >>= 32 - remaining;
            }
            out |= (r as u128) << shift;
            shift += 32;
            remaining = remaining.saturating_sub(32);
        }
        out
    }

    fn randbelow(&mut self, n: u128) -> u128 {
        let k = 128 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    /// `randint(a, b)`, both ends included.
    pub fn randint(&mut self, a: i128, b: i128) -> anyhow::Result<i128> {
        if b < a {
            anyhow::bail!("empty range in randint({a}, {b})");
        }
        Ok(a + self.randbelow((b - a + 1) as u128) as i128)
    }

    /// `random()`: a float in [0, 1).
    pub fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }
}

pub const U32_MAX: i128 = 4294967296;

/// chaiNNer's `Seed.from_bytes`.
pub fn seed_from_bytes(b: &[u8]) -> i128 {
    PyRandom::from_bytes(b).randint(0, U32_MAX - 1).unwrap()
}

/// chaiNNer's `Seed.to_range`.
pub fn seed_to_range(seed: i128, a: i128, b: i128) -> i128 {
    if a <= seed && seed <= b {
        return seed;
    }
    PyRandom::from_int(seed).randint(a, b).unwrap()
}

pub fn seed_to_u32(seed: i128) -> u32 {
    seed_to_range(seed, 0, U32_MAX - 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    // values from CPython 3.11
    #[test]
    fn matches_cpython() {
        // random.Random(42).randint(0, 100) == 81
        assert_eq!(PyRandom::from_int(42).randint(0, 100).unwrap(), 81);
        // random.Random(0).random() == 0.8444218515250481
        assert!((PyRandom::from_int(0).random() - 0.8444218515250481).abs() < 1e-15);
        assert_eq!(PyRandom::from_bytes(b"abc").randint(0, U32_MAX - 1).unwrap(), 2397318194);
        assert_eq!(PyRandom::from_int(-7).randint(1, 1_000_000_000_000).unwrap(), 434439589176);
        assert_eq!(PyRandom::from_int((1 << 40) + 5).randint(0, 9).unwrap(), 8);
    }
}
