//! Eight floats at a time: AVX2 where the processor has it, plain arrays elsewhere.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(32))]
pub struct Lane(pub [f32; 8]);

pub const ZERO: Lane = Lane([0.0; 8]);

/// Implementations may use instructions the build doesn't assume, so callers must have
/// checked for them: [`Wide`] is only used under [`has_wide`].
pub trait Simd: Copy {
    fn load(l: &Lane) -> Self;
    fn store(self, l: &mut Lane);
    fn splat(v: f32) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn min(self, o: Self) -> Self;
    fn max(self, o: Self) -> Self;
    /// `self * b + c`
    fn fma(self, b: Self, c: Self) -> Self;
    /// 2^n for each lane holding `n + ROUND`.
    fn exp2_rounded(self) -> Self;
    /// Each lane's sum, in order.
    fn sums(v: [Self; 8]) -> Self;

    #[inline(always)]
    fn total(self) -> f32 {
        let mut l = ZERO;
        self.store(&mut l);
        l.0.iter().sum()
    }

    #[inline(always)]
    fn largest(self) -> f32 {
        let mut l = ZERO;
        self.store(&mut l);
        l.0.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }

    #[inline(always)]
    fn exp(self) -> Self {
        let s = Self::splat;
        let x = self.max(s(-87.0)).min(s(88.0));
        let n = x.fma(s(std::f32::consts::LOG2_E), s(ROUND));
        let whole = n.sub(s(ROUND));
        let r = whole.fma(s(-0.693_359_4), x);
        let r = whole.fma(s(2.121_944_4e-4), r);
        let p = s(1.987_569_1e-4).fma(r, s(1.398_199_9e-3));
        let p = p.fma(r, s(8.333_452e-3));
        let p = p.fma(r, s(4.166_579_6e-2));
        let p = p.fma(r, s(1.666_666_5e-1));
        let p = p.fma(r, s(0.5));
        let p = p.fma(r.mul(r), r.add(s(1.0)));
        p.mul(n.exp2_rounded())
    }

    /// x · tanh(ln(1 + eˣ))
    #[inline(always)]
    fn mish(self) -> Self {
        let two = Self::splat(2.0);
        let y = self.min(Self::splat(30.0)).exp();
        let p = y.mul(y.add(two));
        self.mul(p.div(p.add(two)))
    }
}

/// Added to a float below 2^22, leaves the nearest integer in its low bits.
const ROUND: f32 = 12_582_912.0;

#[derive(Clone, Copy)]
pub struct Plain([f32; 8]);

impl Plain {
    #[inline(always)]
    fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        Plain(std::array::from_fn(|i| f(self.0[i], o.0[i])))
    }
}

impl Simd for Plain {
    #[inline(always)]
    fn load(l: &Lane) -> Self {
        Plain(l.0)
    }
    #[inline(always)]
    fn store(self, l: &mut Lane) {
        l.0 = self.0;
    }
    #[inline(always)]
    fn splat(v: f32) -> Self {
        Plain([v; 8])
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self.zip(o, |a, b| a + b)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self.zip(o, |a, b| a - b)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self.zip(o, |a, b| a * b)
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        self.zip(o, |a, b| a / b)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        self.zip(o, |a, b| if a < b { a } else { b })
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        self.zip(o, |a, b| if a > b { a } else { b })
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        self.mul(b).add(c)
    }
    #[inline(always)]
    fn exp2_rounded(self) -> Self {
        Plain(
            self.0
                .map(|v| f32::from_bits(v.to_bits().wrapping_add(127) << 23)),
        )
    }
    #[inline(always)]
    fn sums(v: [Self; 8]) -> Self {
        Plain(v.map(|l| l.0.iter().sum()))
    }
}

#[cfg(target_arch = "x86_64")]
pub use wide::Wide;

#[cfg(target_arch = "x86_64")]
pub fn has_wide() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{Lane, Simd};
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Wide(__m256);

    // SAFETY, for every block here: `Wide` is only used behind `has_wide`, and loads and
    // stores go through a `Lane`, which is 32 bytes and aligned to them.
    impl Simd for Wide {
        #[inline(always)]
        fn load(l: &Lane) -> Self {
            Wide(unsafe { _mm256_load_ps(l.0.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, l: &mut Lane) {
            unsafe { _mm256_store_ps(l.0.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn splat(v: f32) -> Self {
            Wide(unsafe { _mm256_set1_ps(v) })
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Wide(unsafe { _mm256_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Wide(unsafe { _mm256_sub_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            Wide(unsafe { _mm256_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: Self) -> Self {
            Wide(unsafe { _mm256_div_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn min(self, o: Self) -> Self {
            Wide(unsafe { _mm256_min_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn max(self, o: Self) -> Self {
            Wide(unsafe { _mm256_max_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            Wide(unsafe { _mm256_fmadd_ps(self.0, b.0, c.0) })
        }
        #[inline(always)]
        fn exp2_rounded(self) -> Self {
            Wide(unsafe {
                let n = _mm256_add_epi32(_mm256_castps_si256(self.0), _mm256_set1_epi32(127));
                _mm256_castsi256_ps(_mm256_slli_epi32::<23>(n))
            })
        }
        #[inline(always)]
        fn sums(v: [Self; 8]) -> Self {
            Wide(unsafe {
                let pair = |a: Self, b: Self| _mm256_hadd_ps(a.0, b.0);
                let low = _mm256_hadd_ps(pair(v[0], v[1]), pair(v[2], v[3]));
                let high = _mm256_hadd_ps(pair(v[4], v[5]), pair(v[6], v[7]));
                _mm256_add_ps(
                    _mm256_permute2f128_ps::<0x20>(low, high),
                    _mm256_permute2f128_ps::<0x31>(low, high),
                )
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close<S: Simd>() {
        let mut out = ZERO;
        for i in -800..=300 {
            let x = i as f32 * 0.1;
            S::splat(x).exp().store(&mut out);
            assert!((out.0[3] / x.exp() - 1.0).abs() < 3e-7, "exp {x}");
            S::splat(x).mish().store(&mut out);
            let want = x as f64 * (x as f64).exp().ln_1p().tanh();
            assert!(
                (out.0[3] as f64 - want).abs() < 4e-7 * (1.0 + want.abs()),
                "mish {x}"
            );
        }
        let rows = std::array::from_fn(|i| S::splat(i as f32));
        S::sums(rows).store(&mut out);
        assert_eq!(out.0, std::array::from_fn(|i| 8.0 * i as f32));
    }

    #[test]
    fn functions_match_the_standard_librarys() {
        close::<Plain>();
        #[cfg(target_arch = "x86_64")]
        if has_wide() {
            close::<Wide>();
        }
    }
}
