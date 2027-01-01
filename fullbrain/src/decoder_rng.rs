//! The CPU generator used for the fixed decoder of the reference runs: MT19937 seeded with a 32-bit
//! seed, float uniforms from the low 24 bits, and Box–Muller in blocks of 16
//! (`u1 = 1 - x[j]`, `u2 = x[j+8]`, j < 8). For tensors whose size is not a multiple of 16 the
//! last 16 values are regenerated from fresh uniforms. This reproduces the fixed Gaussian decoder
//! matrices `randn(C, M) / sqrt(M) * 3` with seed `4242 + seed` to within float rounding of the
//! transcendental functions.

pub struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, idx: 624 }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
            let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                v ^= 0x9908_b0df;
            }
            self.mt[i] = v;
        }
        self.idx = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    pub fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() & ((1 << 24) - 1)) as f32 * (1.0 / (1u32 << 24) as f32)
    }
}

fn normal_fill_16(d: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0 - d[j];
        let u2 = d[j + 8];
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = (2.0 * std::f64::consts::PI) as f32 * u2;
        d[j] = radius * theta.cos();
        d[j + 8] = radius * theta.sin();
    }
}

/// Standard normal tensor of `n >= 16` values.
pub fn randn(gen: &mut Mt19937, n: usize) -> Vec<f32> {
    assert!(n >= 16, "only the n >= 16 path is implemented");
    let mut d: Vec<f32> = (0..n).map(|_| gen.uniform_f32()).collect();
    let mut i = 0;
    while i + 16 <= n {
        normal_fill_16(&mut d[i..i + 16]);
        i += 16;
    }
    if !n.is_multiple_of(16) {
        let s = n - 16;
        for v in d[s..].iter_mut() {
            *v = gen.uniform_f32();
        }
        normal_fill_16(&mut d[s..]);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mt19937_reference() {
        // Reference: first outputs of std::mt19937 with seed 5489.
        let mut g = Mt19937::new(5489);
        assert_eq!(g.next_u32(), 3499211612);
        assert_eq!(g.next_u32(), 581869302);
        let mut g = Mt19937::new(5489);
        for _ in 0..9999 {
            g.next_u32();
        }
        assert_eq!(g.next_u32(), 4123659995);
    }

    #[test]
    fn decoder_matrix_matches_reference_checkpoint() {
        // First values of the stored fixed decoder (head 0, seed 4242) of the reference runs.
        let mut g = Mt19937::new(4242);
        let d: Vec<f32> = randn(&mut g, 2 * 96)
            .into_iter()
            .map(|v| v * 3.0 / 96f32.sqrt())
            .collect();
        let reference = [0.124_201_566_f32, -0.266_060_26, -0.023_667_246];
        for (a, b) in d.iter().zip(reference) {
            assert!((a - b).abs() < 2e-7, "{a} vs {b}");
        }
    }
}
