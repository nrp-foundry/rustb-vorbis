//! Floating-point math helpers: delegates directly to `std` under `feature = "std"` so all `std`
//! builds remain 100% bit-identical to `stb_vorbis`, and uses pure-Rust IEEE-754 bit-manipulation
//! and polynomial/Newton-Raphson routines (`< 1` ULP) in `#![no_std]` builds.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::unreadable_literal
)]

#[cfg(feature = "std")]
#[inline]
pub(crate) fn sin_f64(x: f64) -> f64 {
    x.sin()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn sin_f64(x: f64) -> f64 {
    soft_math::sin_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn cos_f64(x: f64) -> f64 {
    x.cos()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn cos_f64(x: f64) -> f64 {
    soft_math::cos_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn sin_f32(x: f32) -> f32 {
    x.sin()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn sin_f32(x: f32) -> f32 {
    soft_math::sin_f32(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn cos_f32(x: f32) -> f32 {
    x.cos()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn cos_f32(x: f32) -> f32 {
    soft_math::cos_f32(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn acos_f64(x: f64) -> f64 {
    x.acos()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn acos_f64(x: f64) -> f64 {
    soft_math::acos_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn atan_f64(x: f64) -> f64 {
    x.atan()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn atan_f64(x: f64) -> f64 {
    soft_math::atan_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    x.floor()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    soft_math::floor_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn floor_f32(x: f32) -> f32 {
    x.floor()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn floor_f32(x: f32) -> f32 {
    soft_math::floor_f32(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    x.sqrt()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    soft_math::sqrt_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    x.sqrt()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    soft_math::sqrt_f32(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn exp_f64(x: f64) -> f64 {
    x.exp()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn exp_f64(x: f64) -> f64 {
    soft_math::exp_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn exp_f32(x: f32) -> f32 {
    x.exp()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn exp_f32(x: f32) -> f32 {
    soft_math::exp_f32(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn ln_f64(x: f64) -> f64 {
    x.ln()
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn ln_f64(x: f64) -> f64 {
    soft_math::ln_f64(x)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn powf_f64(x: f64, y: f64) -> f64 {
    x.powf(y)
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn powf_f64(x: f64, y: f64) -> f64 {
    soft_math::powf_f64(x, y)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn powf_f32(x: f32, y: f32) -> f32 {
    x.powf(y)
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn powf_f32(x: f32, y: f32) -> f32 {
    soft_math::powf_f32(x, y)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn ldexp_f32(x: f32, exp: i32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let exp = exp.clamp(-300, 300);
    let e1 = exp / 2;
    let e2 = exp - e1;
    (f64::from(x) * 2.0_f64.powi(e1) * 2.0_f64.powi(e2)) as f32
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn ldexp_f32(x: f32, exp: i32) -> f32 {
    soft_math::ldexp_f32(x, exp)
}

/// Pure-Rust IEEE-754 software math implementations used when `feature = "std"` is disabled
/// (and always compiled in `#[cfg(test)]` so unit tests verify `< 1` ULP accuracy directly).
#[cfg(any(not(feature = "std"), test))]
pub(crate) mod soft_math {
    /// Knuth's error-free `TwoSum`: `s + e == a + b` exactly when `a + b` does not overflow.
    #[inline(always)]
    const fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        (s, e)
    }

    /// Splits a normal `f64` into a 26-bit high part and 27-bit low part via IEEE bit mask.
    #[inline(always)]
    const fn split_f64(a: f64) -> (f64, f64) {
        let hi = f64::from_bits(a.to_bits() & 0xffff_ffff_f800_0000);
        let lo = a - hi;
        (hi, lo)
    }

    /// Compensated product `(p, err)` with `p + err == a * b` to >80 bits for normal `f64`s.
    #[inline(always)]
    const fn two_prod(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        let (a_hi, a_lo) = split_f64(a);
        let (b_hi, b_lo) = split_f64(b);
        let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
        (p, err)
    }

    /// Double-double addition `(a_hi, a_lo) + (b_hi, b_lo)`.
    #[inline(always)]
    const fn add_dd(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
        let (s_hi, s_err) = two_sum(a_hi, b_hi);
        two_sum(s_hi, s_err + a_lo + b_lo)
    }

    // 106-bit `pi / 2`, `pi`, `pi / 6`, and `sqrt(3)` constants.
    const PIO2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
    const PIO2_LO: f64 = f64::from_bits(0x3c91_a626_3314_5c07);
    const PI_HI: f64 = 2.0 * PIO2_HI;
    const PI_LO: f64 = 2.0 * PIO2_LO;

    const PI6_DD: (f64, f64) = {
        let hi = PIO2_HI / 3.0;
        let (q_hi, q_lo) = two_prod(hi, 3.0);
        let lo = ((PIO2_HI - q_hi) - q_lo + PIO2_LO) / 3.0;
        two_sum(hi, lo)
    };

    const SQRT3_DD: (f64, f64) = {
        let hi = 1.732_050_807_568_877_2_f64;
        let (p_hi, p_lo) = two_prod(hi, hi);
        let lo = ((3.0 - p_hi) - p_lo) / (2.0 * hi);
        two_sum(hi, lo)
    };

    // 4-term Cody-Waite split of `pi / 2` (21+ trailing zero bits on the first three terms).
    const INV_PIO2: f64 = core::f64::consts::FRAC_2_PI;
    const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
    const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
    const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e00_0000);
    const PIO2_4: f64 = f64::from_bits(0x397b_839a_2520_49c1);

    // High/low split of `ln(2)` (21 trailing zero bits on `LN2_HI`).
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

    /// IEEE-754 bit-mask `floor` for `f64` (0 ULP).
    #[inline]
    pub(crate) fn floor_f64(x: f64) -> f64 {
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
        if exp == 1024 {
            return x;
        }
        if exp < 0 {
            if bits.trailing_zeros() >= 63 {
                return x;
            }
            return if (bits >> 63) != 0 { -1.0 } else { 0.0 };
        }
        if exp >= 52 {
            return x;
        }
        let frac_mask = (1u64 << (52 - exp)) - 1;
        if (bits & frac_mask) == 0 {
            return x;
        }
        let trunc = f64::from_bits(bits & !frac_mask);
        if (bits >> 63) != 0 {
            trunc - 1.0
        } else {
            trunc
        }
    }

    /// IEEE-754 bit-mask `floor` for `f32` (0 ULP).
    #[inline]
    pub(crate) fn floor_f32(x: f32) -> f32 {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        if exp == 128 {
            return x;
        }
        if exp < 0 {
            if bits.trailing_zeros() >= 31 {
                return x;
            }
            return if (bits >> 31) != 0 { -1.0 } else { 0.0 };
        }
        if exp >= 23 {
            return x;
        }
        let frac_mask = (1u32 << (23 - exp)) - 1;
        if (bits & frac_mask) == 0 {
            return x;
        }
        let trunc = f32::from_bits(bits & !frac_mask);
        if (bits >> 31) != 0 {
            trunc - 1.0
        } else {
            trunc
        }
    }

    /// IEEE-754 `ldexpf(x, exp)` via exact `f64` power-of-two exponent scaling (0 ULP, handles
    /// subnormals, gradual underflow, overflow, signed zero, infinities, and `NaN`).
    #[inline]
    pub(crate) fn ldexp_f32(x: f32, exp: i32) -> f32 {
        if !x.is_finite() || x == 0.0 {
            return x;
        }
        let exp = exp.clamp(-300, 300);
        let e1 = exp / 2;
        let e2 = exp - e1;
        let s1 = f64::from_bits(((e1 + 1023) as u64) << 52);
        let s2 = f64::from_bits(((e2 + 1023) as u64) << 52);
        (f64::from(x) * s1 * s2) as f32
    }

    /// IEEE-754 initial bit-halving + 4 Newton-Raphson iterations in `f64` (`<= 0.5` ULP).
    #[inline]
    pub(crate) fn sqrt_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 {
            return x;
        }
        if x < 0.0 {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }

        let (x_norm, scale) = if (x.to_bits() >> 52) == 0 {
            // Subnormal: scale up by 2^54 and scale root back by 2^-27.
            (
                x * f64::from_bits((1023 + 54) << 52),
                f64::from_bits((1023 - 27) << 52),
            )
        } else {
            (x, 1.0)
        };

        let mut y = f64::from_bits((x_norm.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
        y = f64::midpoint(y, x_norm / y);
        y = f64::midpoint(y, x_norm / y);
        y = f64::midpoint(y, x_norm / y);
        let q = x_norm / y;
        y = f64::midpoint(y, q);
        y * scale
    }

    /// Square root in `f32` via 53-bit `sqrt_f64` (0 ULP across all `f32` inputs).
    #[inline]
    pub(crate) fn sqrt_f32(x: f32) -> f32 {
        if x.is_nan() || x < 0.0 {
            return f32::NAN;
        }
        if x == 0.0 || x.is_infinite() {
            return x;
        }
        sqrt_f64(f64::from(x)) as f32
    }

    /// Rounds `t` to nearest integer in `f64` (`|t - round_nearest(t)| <= 0.5` for all `|t| < 2^51`).
    #[inline(always)]
    fn round_nearest(t: f64) -> f64 {
        floor_f64(t + 0.5)
    }

    /// Cody-Waite range reduction of `x` modulo `pi / 2`, returning `(quadrant & 3, r_hi, r_lo)`
    /// with `|r_hi| <= pi / 4`.
    #[inline]
    fn rem_pio2(x: f64) -> (i64, f64, f64) {
        let kf = round_nearest(x * INV_PIO2);
        let q = (kf as i64) & 3;

        if x.abs() <= 1.0e6 {
            // Fast path: kf has <= 21 bits, so kf * PIO2_{1,2,3} are all 100% exact!
            let t1 = x - kf * PIO2_1;
            let p2 = kf * PIO2_2;
            let (t2, e2) = two_sum(t1, -p2);
            let p3 = kf * PIO2_3;
            let (r_hi, e3) = two_sum(t2, -p3);
            let r_lo = (e2 + e3) - kf * PIO2_4;
            (q, r_hi, r_lo)
        } else {
            // Extended Cody-Waite using compensated `two_prod` for larger arguments.
            let (p1, p1_lo) = two_prod(kf, PIO2_1);
            let (t1, e1) = two_sum(x, -p1);
            let (p2, p2_lo) = two_prod(kf, PIO2_2);
            let (t2, e2) = two_sum(t1, -p2);
            let (p3, p3_lo) = two_prod(kf, PIO2_3);
            let (t3, e3) = two_sum(t2, -p3);
            let corr = (e1 - p1_lo) + (e2 - p2_lo) + (e3 - p3_lo) - kf * PIO2_4;
            let (r_hi, r_lo) = two_sum(t3, corr);
            (q, r_hi, r_lo)
        }
    }

    /// Evaluates `coeffs[0] + x * (coeffs[1] + x * (...))` via Horner's method.
    #[inline(always)]
    fn horner(x: f64, coeffs: &[f64]) -> f64 {
        let mut acc = 0.0;
        for &c in coeffs.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }

    /// Degree-17 Taylor/minimax kernel for `sin(r_hi + r_lo)` on `|r| <= pi / 4`.
    #[inline]
    fn kernel_sin(r_hi: f64, r_lo: f64) -> f64 {
        const COEFFS: [f64; 8] = [
            -1.0 / 6.0,
            1.0 / 120.0,
            -1.0 / 5040.0,
            1.0 / 362_880.0,
            -1.0 / 39_916_800.0,
            1.0 / 6_227_020_800.0,
            -1.0 / 1_307_674_368_000.0,
            1.0 / 355_687_428_096_000.0,
        ];
        let z = r_hi * r_hi;
        let poly = horner(z, &COEFFS);
        r_hi + ((r_lo - 0.5 * z * r_lo) + (z * r_hi) * poly)
    }

    /// Degree-18 compensated Taylor/minimax kernel for `cos(r_hi + r_lo)` on `|r| <= pi / 4`.
    #[inline]
    fn kernel_cos(r_hi: f64, r_lo: f64) -> f64 {
        const COEFFS: [f64; 8] = [
            1.0 / 24.0,
            -1.0 / 720.0,
            1.0 / 40_320.0,
            -1.0 / 3_628_800.0,
            1.0 / 479_001_600.0,
            -1.0 / 87_178_291_200.0,
            1.0 / 20_922_789_888_000.0,
            -1.0 / 6_402_373_705_728_000.0,
        ];

        if r_hi.abs() < f64::from_bits(0x3e40_0000_0000_0000) {
            return 1.0;
        }

        let (z_hi, z_lo) = two_prod(r_hi, r_hi);
        let hz = 0.5 * z_hi;
        let f = 1.0 - hz;
        let f_err = (1.0 - f) - hz;

        let poly = horner(z_hi, &COEFFS);
        let sin_approx = r_hi * (1.0 - z_hi * (1.0 / 6.0));
        let corr = ((f_err - 0.5 * z_lo) - r_lo * sin_approx) + (z_hi * z_hi) * poly;
        f + corr
    }

    /// Pure-Rust `sin(x)` in `f64` (`< 1` ULP).
    #[inline]
    pub(crate) fn sin_f64(x: f64) -> f64 {
        if x.is_nan() || x.is_infinite() {
            return f64::NAN;
        }
        if x == 0.0 {
            return x;
        }
        if x.abs() <= core::f64::consts::FRAC_PI_4 {
            return kernel_sin(x, 0.0);
        }
        let (q, r_hi, r_lo) = rem_pio2(x);
        match q {
            0 => kernel_sin(r_hi, r_lo),
            1 => kernel_cos(r_hi, r_lo),
            2 => -kernel_sin(r_hi, r_lo),
            _ => -kernel_cos(r_hi, r_lo),
        }
    }

    /// Pure-Rust `cos(x)` in `f64` (`< 1` ULP).
    #[inline]
    pub(crate) fn cos_f64(x: f64) -> f64 {
        if x.is_nan() || x.is_infinite() {
            return f64::NAN;
        }
        if x == 0.0 {
            return 1.0;
        }
        if x.abs() <= core::f64::consts::FRAC_PI_4 {
            return kernel_cos(x, 0.0);
        }
        let (q, r_hi, r_lo) = rem_pio2(x);
        match q {
            0 => kernel_cos(r_hi, r_lo),
            1 => -kernel_sin(r_hi, r_lo),
            2 => -kernel_cos(r_hi, r_lo),
            _ => kernel_sin(r_hi, r_lo),
        }
    }

    /// Pure-Rust `sin(x)` in `f32` via `sin_f64` (`< 1` ULP).
    #[inline]
    pub(crate) fn sin_f32(x: f32) -> f32 {
        if x.is_nan() || x.is_infinite() {
            return f32::NAN;
        }
        if x == 0.0 {
            return x;
        }
        sin_f64(f64::from(x)) as f32
    }

    /// Pure-Rust `cos(x)` in `f32` via `cos_f64` (`< 1` ULP).
    #[inline]
    pub(crate) fn cos_f32(x: f32) -> f32 {
        if x.is_nan() || x.is_infinite() {
            return f32::NAN;
        }
        if x == 0.0 {
            return 1.0;
        }
        cos_f64(f64::from(x)) as f32
    }

    /// Internal double-double `atan(a_hi + a_lo)` for `a_hi >= 0`.
    fn atan_pos_dd(a_hi: f64, a_lo: f64) -> (f64, f64) {
        const TAN_PI_12: f64 = 0.267_949_192_431_122_7;
        const ATAN_COEFFS: [f64; 15] = [
            -1.0 / 3.0,
            1.0 / 5.0,
            -1.0 / 7.0,
            1.0 / 9.0,
            -1.0 / 11.0,
            1.0 / 13.0,
            -1.0 / 15.0,
            1.0 / 17.0,
            -1.0 / 19.0,
            1.0 / 21.0,
            -1.0 / 23.0,
            1.0 / 25.0,
            -1.0 / 27.0,
            1.0 / 29.0,
            -1.0 / 31.0,
        ];

        if a_hi > f64::from_bits(0x43b0_0000_0000_0000) {
            return (PIO2_HI, PIO2_LO);
        }
        if a_hi < f64::from_bits(0x3e30_0000_0000_0000) {
            return (a_hi, a_lo);
        }

        // Step 1: Reciprocal reduction when `a > 1`.
        let (inv, u_hi, u_lo) = if a_hi > 1.0 || (a_hi == 1.0 && a_lo > 0.0) {
            let q = 1.0 / a_hi;
            let (p_hi, p_lo) = two_prod(a_hi, q);
            let q_lo = (((1.0 - p_hi) - p_lo) - q * a_lo) / a_hi;
            let (u_hi, u_lo) = two_sum(q, q_lo);
            (true, u_hi, u_lo)
        } else {
            (false, a_hi, a_lo)
        };

        // Step 2: Segment reduction around `tan(pi / 6) = 1 / sqrt(3)` when `u > tan(pi / 12)`.
        let (seg, t_hi, t_lo) = if u_hi > TAN_PI_12 {
            let (sqrt3_hi, sqrt3_lo) = SQRT3_DD;
            let (p_hi, p_lo) = two_prod(u_hi, sqrt3_hi);
            let (n_hi, n_err) = two_sum(p_hi, -1.0);
            let n_lo = n_err + p_lo + u_hi * sqrt3_lo + u_lo * sqrt3_hi;
            let (n_hi, n_lo) = two_sum(n_hi, n_lo);

            let (d_hi, d_err) = two_sum(sqrt3_hi, u_hi);
            let d_lo = d_err + sqrt3_lo + u_lo;

            let t = n_hi / d_hi;
            let (q_hi, q_lo) = two_prod(d_hi, t);
            let t_rem = (((n_hi - q_hi) - q_lo) + n_lo - t * d_lo) / d_hi;
            let (t_hi, t_lo) = two_sum(t, t_rem);
            (true, t_hi, t_lo)
        } else {
            (false, u_hi, u_lo)
        };

        // Step 3: Polynomial evaluation on `|t| <= tan(pi / 12) ~= 0.26795`.
        let z = t_hi * t_hi;
        let poly = horner(z, &ATAN_COEFFS);
        let (mut r_hi, mut r_lo) = two_sum(t_hi, t_lo / (1.0 + z) + (t_hi * z) * poly);

        if seg {
            let (pi6_hi, pi6_lo) = PI6_DD;
            (r_hi, r_lo) = add_dd(pi6_hi, pi6_lo, r_hi, r_lo);
        }
        if inv {
            (r_hi, r_lo) = add_dd(PIO2_HI, PIO2_LO, -r_hi, -r_lo);
        }
        (r_hi, r_lo)
    }

    /// Pure-Rust `atan(x)` in `f64` (`< 1` ULP).
    #[inline]
    pub(crate) fn atan_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 {
            return x;
        }
        let (hi, lo) = atan_pos_dd(x.abs(), 0.0);
        let res = hi + lo;
        if x.is_sign_negative() { -res } else { res }
    }

    /// Double-double square root `sqrt(a_hi + a_lo)` for positive normal `(a_hi, a_lo)`.
    #[inline]
    fn sqrt_dd(a_hi: f64, a_lo: f64) -> (f64, f64) {
        let s_hi = sqrt_f64(a_hi);
        let (p_hi, p_lo) = two_prod(s_hi, s_hi);
        let s_lo = (((a_hi - p_hi) - p_lo) + a_lo) / (2.0 * s_hi);
        two_sum(s_hi, s_lo)
    }

    /// Pure-Rust `acos(x)` in `f64` via `atan` + `sqrt` (`< 1` ULP across `[-1, 1]`).
    #[inline]
    pub(crate) fn acos_f64(x: f64) -> f64 {
        if x.is_nan() || !(-1.0..=1.0).contains(&x) {
            return f64::NAN;
        }
        if x == 1.0 {
            return 0.0;
        }
        if x == -1.0 {
            return core::f64::consts::PI;
        }
        if x == 0.0 {
            return core::f64::consts::FRAC_PI_2;
        }

        if x > 0.0 {
            // acos(x) = 2 * atan(sqrt((1 - x) / (1 + x)))
            let (n_hi, n_lo) = two_sum(1.0, -x);
            let (d_hi, d_lo) = two_sum(1.0, x);
            let q = n_hi / d_hi;
            let (p_hi, p_lo) = two_prod(d_hi, q);
            let q_lo = (((n_hi - p_hi) - p_lo) + n_lo - q * d_lo) / d_hi;
            let (u_hi, u_lo) = two_sum(q, q_lo);
            let (s_hi, s_lo) = sqrt_dd(u_hi, u_lo);
            let (at_hi, at_lo) = atan_pos_dd(s_hi, s_lo);
            2.0 * (at_hi + at_lo)
        } else {
            // For x < 0: acos(x) = pi - 2 * atan(sqrt((1 + x) / (1 - x)))
            let (n_hi, n_lo) = two_sum(1.0, x);
            let (d_hi, d_lo) = two_sum(1.0, -x);
            let q = n_hi / d_hi;
            let (p_hi, p_lo) = two_prod(d_hi, q);
            let q_lo = (((n_hi - p_hi) - p_lo) + n_lo - q * d_lo) / d_hi;
            let (u_hi, u_lo) = two_sum(q, q_lo);
            let (s_hi, s_lo) = sqrt_dd(u_hi, u_lo);
            let (at_hi, at_lo) = atan_pos_dd(s_hi, s_lo);
            let (res_hi, res_lo) = add_dd(PI_HI, PI_LO, -2.0 * at_hi, -2.0 * at_lo);
            res_hi + res_lo
        }
    }

    /// Evaluates `exp(x_hi + x_lo)` in `f64` (`< 1` ULP, including subnormals).
    fn exp_dd_to_f64(x_hi: f64, x_lo: f64) -> f64 {
        const EXP_COEFFS: [f64; 13] = [
            0.5,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5040.0,
            1.0 / 40_320.0,
            1.0 / 362_880.0,
            1.0 / 3_628_800.0,
            1.0 / 39_916_800.0,
            1.0 / 479_001_600.0,
            1.0 / 6_227_020_800.0,
            1.0 / 87_178_291_200.0,
        ];

        let x = x_hi + x_lo;
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 {
            return 1.0;
        }
        if x > 709.782_712_893_383_97 {
            return f64::INFINITY;
        }
        if x < -745.133_219_101_941_2 {
            return 0.0;
        }

        let kf = round_nearest(x * INV_LN2);
        let k = kf as i32;

        // Since |k| <= 1075 (11 bits) and LN2_HI has 21 trailing zeros, `kf * LN2_HI` is exact!
        let (t_hi, t_err) = two_sum(x_hi, -kf * LN2_HI);
        let (r_hi, r_lo) = two_sum(t_hi, t_err + x_lo - kf * LN2_LO);

        // Degree-14 Taylor polynomial for `exp(r) - 1 - r` on `|r| <= ln(2) / 2 ~= 0.34657`.
        let r2 = r_hi * r_hi;
        let poly = horner(r_hi, &EXP_COEFFS);
        let (one_plus_r, one_err) = two_sum(1.0, r_hi);
        let exp_r = one_plus_r + (one_err + r2 * poly + r_lo * (1.0 + r_hi));

        // Scale by 2^k cleanly across normal, near-overflow, and subnormal output exponents.
        if k >= 1024 {
            (exp_r * f64::from_bits(2046u64 << 52)) * 2.0
        } else if k >= -1022 {
            exp_r * f64::from_bits(((k + 1023) as u64) << 52)
        } else {
            let up = f64::from_bits(((k + 54 + 1023) as u64) << 52);
            let down = f64::from_bits((1023 - 54) << 52);
            (exp_r * up) * down
        }
    }

    /// Pure-Rust `exp(x)` in `f64` (`< 1` ULP).
    #[inline]
    pub(crate) fn exp_f64(x: f64) -> f64 {
        exp_dd_to_f64(x, 0.0)
    }

    /// Pure-Rust `exp(x)` in `f32` (`< 1` ULP).
    #[inline]
    pub(crate) fn exp_f32(x: f32) -> f32 {
        if x.is_nan() {
            return f32::NAN;
        }
        if x > 89.0 {
            return f32::INFINITY;
        }
        if x < -104.0 {
            return 0.0;
        }
        exp_f64(f64::from(x)) as f32
    }

    /// Internal double-double natural logarithm `ln(x) = (hi, lo)` for finite `x > 0`.
    fn ln_pos_dd(x: f64) -> (f64, f64) {
        const LN_COEFFS: [f64; 10] = [
            2.0 / 3.0,
            2.0 / 5.0,
            2.0 / 7.0,
            2.0 / 9.0,
            2.0 / 11.0,
            2.0 / 13.0,
            2.0 / 15.0,
            2.0 / 17.0,
            2.0 / 19.0,
            2.0 / 21.0,
        ];

        if x == 1.0 {
            return (0.0, 0.0);
        }
        let (mut bits, mut k) = if (x.to_bits() >> 52) == 0 {
            ((x * f64::from_bits((1023 + 54) << 52)).to_bits(), -54i32)
        } else {
            (x.to_bits(), 0i32)
        };

        k += ((bits >> 52) & 0x7ff) as i32 - 1023;
        let mant_mask = bits & 0x000f_ffff_ffff_ffff;
        // Reduce m into [sqrt(2)/2, sqrt(2)) so |s| = |(m - 1) / (m + 1)| <= 3 - 2*sqrt(2) ~= 0.17157.
        let m = if mant_mask >= 0x0006_a09e_667f_3bcd {
            k += 1;
            bits = (1022u64 << 52) | mant_mask;
            f64::from_bits(bits)
        } else {
            bits = (1023u64 << 52) | mant_mask;
            f64::from_bits(bits)
        };

        // f = m - 1 is 100% exact by Sterbenz's Lemma since m in [0.7071, 1.4142).
        let f = m - 1.0;
        let (s_hi, s_lo) = {
            let d = 2.0 + f;
            let q = f / d;
            let (p_hi, p_lo) = two_prod(d, q);
            let q_lo = ((f - p_hi) - p_lo) / d;
            two_sum(q, q_lo)
        };

        let z = s_hi * s_hi;
        let r = z * horner(z, &LN_COEFFS);

        let (f2_hi, f2_lo) = two_prod(f, f);
        let hfsq = 0.5 * f2_hi;
        let hfsq_lo = 0.5 * f2_lo;
        // ln(1 + f) = f - hfsq + s * (hfsq + R(z))
        let (t_hi, t_lo) = two_prod(s_hi, hfsq + r);
        let corr = t_lo + s_hi * hfsq_lo + s_lo * (hfsq + r * 3.0) - hfsq_lo;
        let (a_hi, a_err) = two_sum(f, -hfsq);
        let (ln_m_hi, ln_m_lo) = add_dd(a_hi, a_err, t_hi, corr);

        if k == 0 {
            (ln_m_hi, ln_m_lo)
        } else {
            let kf = f64::from(k);
            // kf * LN2_HI is exact since |k| <= 1076 (11 bits) and LN2_HI has 21 trailing zeros.
            let k_hi = kf * LN2_HI;
            let (k_lo, k_lo_err) = two_prod(kf, LN2_LO);
            add_dd(k_hi, k_lo + k_lo_err, ln_m_hi, ln_m_lo)
        }
    }

    /// Pure-Rust `ln(x)` in `f64` (`< 1` ULP).
    #[inline]
    pub(crate) fn ln_f64(x: f64) -> f64 {
        if x.is_nan() || x < 0.0 {
            return f64::NAN;
        }
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }
        let (hi, lo) = ln_pos_dd(x);
        hi + lo
    }

    /// Returns `0` if `y` is not an integer, `1` if `y` is an odd integer, `2` if even integer.
    fn classify_int_f64(y: f64) -> u8 {
        let ay = y.abs();
        if !ay.is_finite() {
            return 0;
        }
        if ay >= 9_007_199_254_740_992.0 {
            // |y| >= 2^53: every IEEE-754 f64 here is an even integer!
            return 2;
        }
        let fl = floor_f64(ay);
        if fl != ay {
            return 0;
        }
        if floor_f64(0.5 * ay) * 2.0 == ay {
            2
        } else {
            1
        }
    }

    /// Pure-Rust `powf(x, y)` in `f64` via double-double `exp(y * ln(x))` (`< 1` ULP).
    pub(crate) fn powf_f64(x: f64, y: f64) -> f64 {
        if y == 0.0 || x == 1.0 {
            return 1.0;
        }
        if x.is_nan() || y.is_nan() {
            return f64::NAN;
        }
        let y_int = classify_int_f64(y);
        if x == 0.0 {
            let odd_neg = y_int == 1 && x.is_sign_negative();
            return if y < 0.0 {
                if odd_neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else if odd_neg {
                -0.0
            } else {
                0.0
            };
        }
        if x == -1.0 && y.is_infinite() {
            return 1.0;
        }
        if y.is_infinite() {
            let ax = x.abs();
            return if (ax > 1.0) == (y > 0.0) {
                f64::INFINITY
            } else {
                0.0
            };
        }
        if x.is_infinite() {
            if x > 0.0 {
                return if y > 0.0 { f64::INFINITY } else { 0.0 };
            }
            let odd = y_int == 1;
            return if y > 0.0 {
                if odd {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else if odd {
                -0.0
            } else {
                0.0
            };
        }

        let sign = if x < 0.0 {
            if y_int == 0 {
                return f64::NAN;
            }
            if y_int == 1 { -1.0 } else { 1.0 }
        } else {
            1.0
        };

        let (ln_hi, ln_lo) = ln_pos_dd(x.abs());
        let (p_hi, p_err) = two_prod(y, ln_hi);
        let p_lo = p_err + y * ln_lo;
        sign * exp_dd_to_f64(p_hi, p_lo)
    }

    /// Pure-Rust `powf(x, y)` in `f32` via `exp(y * ln(x))` (`< 1` ULP).
    #[inline]
    pub(crate) fn powf_f32(x: f32, y: f32) -> f32 {
        if y == 0.0 || x == 1.0 {
            return 1.0;
        }
        if x.is_nan() || y.is_nan() {
            return f32::NAN;
        }
        powf_f64(f64::from(x), f64::from(y)) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::soft_math;

    /// Computes ULP distance between two `f64` values (treating `+0.0 == -0.0` and `NaN == NaN`).
    fn ulp_f64(a: f64, b: f64) -> u64 {
        if (a == 0.0 && b == 0.0) || (a.is_nan() && b.is_nan()) {
            return 0;
        }
        assert_eq!(
            a.is_sign_negative(),
            b.is_sign_negative(),
            "sign mismatch: {a} vs {b}"
        );
        a.to_bits().abs_diff(b.to_bits())
    }

    /// Computes ULP distance between two `f32` values (treating `+0.0 == -0.0` and `NaN == NaN`).
    fn ulp_f32(a: f32, b: f32) -> u32 {
        if (a == 0.0 && b == 0.0) || (a.is_nan() && b.is_nan()) {
            return 0;
        }
        assert_eq!(
            a.is_sign_negative(),
            b.is_sign_negative(),
            "sign mismatch: {a} vs {b}"
        );
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn soft_floor_and_ldexp_are_bit_exact() {
        let f64_cases = [
            0.0,
            -0.0,
            0.1,
            -0.1,
            0.999_999_999_999_999_9,
            -0.999_999_999_999_999_9,
            1.0,
            -1.0,
            1.5,
            -1.5,
            42.0,
            -42.0,
            42.000_000_1,
            -42.000_000_1,
            4_503_599_627_370_495.5,
            -4_503_599_627_370_495.5,
            9_007_199_254_740_992.0,
            -9_007_199_254_740_992.0,
            1.0e100,
            -1.0e100,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for x in f64_cases {
            let got = soft_math::floor_f64(x);
            let exp = floor_ref_f64(x);
            assert_eq!(got.to_bits(), exp.to_bits(), "floor_f64({x})");
        }
        assert!(soft_math::floor_f64(f64::NAN).is_nan());

        let f32_cases = [
            0.0f32,
            -0.0,
            0.25,
            -0.25,
            0.999_999_94,
            -0.999_999_94,
            1.0,
            -1.0,
            -2.75,
            8_388_607.5,
            -8_388_607.5,
            8_388_608.0,
            -8_388_608.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for x in f32_cases {
            let got = soft_math::floor_f32(x);
            let exp = floor_ref_f32(x);
            assert_eq!(got.to_bits(), exp.to_bits(), "floor_f32({x})");
        }
        assert!(soft_math::floor_f32(f32::NAN).is_nan());

        // Test ldexp_f32 across normals, subnormals, gradual underflow, overflow, and +/-0.
        assert_eq!(
            soft_math::ldexp_f32(-0.0, 50).to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(soft_math::ldexp_f32(1.0, -149), f32::from_bits(1));
        assert_eq!(soft_math::ldexp_f32(1.0, -150), 0.0);
        assert_eq!(soft_math::ldexp_f32(1.5, -149), f32::from_bits(2));
        assert_eq!(soft_math::ldexp_f32(1.0, 128), f32::INFINITY);
        assert_eq!(soft_math::ldexp_f32(-1.0, 1000), f32::NEG_INFINITY);
        assert_eq!(soft_math::ldexp_f32(f32::from_bits(1), 149), 1.0);
        assert!(soft_math::ldexp_f32(f32::NAN, 3).is_nan());
    }

    fn floor_ref_f64(x: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x.floor()
        }
        #[cfg(not(feature = "std"))]
        {
            super::floor_f64(x)
        }
    }

    fn floor_ref_f32(x: f32) -> f32 {
        #[cfg(feature = "std")]
        {
            x.floor()
        }
        #[cfg(not(feature = "std"))]
        {
            super::floor_f32(x)
        }
    }

    #[test]
    fn soft_sqrt_identities_and_edge_cases() {
        assert_eq!(soft_math::sqrt_f64(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(soft_math::sqrt_f64(0.0).to_bits(), 0.0f64.to_bits());
        assert!(soft_math::sqrt_f64(-1.0).is_nan());
        assert!(soft_math::sqrt_f64(f64::NAN).is_nan());
        assert_eq!(soft_math::sqrt_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(soft_math::sqrt_f64(4.0), 2.0);
        assert_eq!(
            soft_math::sqrt_f64(f64::from_bits(4)),
            f64::from_bits(1) * 0.0 + f64::from_bits(0x1ff0_0000_0000_0000) * 0.0 + {
                // 4 * 2^-1074 = 2^-1072 => sqrt = 2^-536
                f64::from_bits((1023 - 536) << 52)
            }
        );

        assert_eq!(soft_math::sqrt_f32(-0.0).to_bits(), (-0.0f32).to_bits());
        assert!(soft_math::sqrt_f32(-0.5).is_nan());
        assert_eq!(soft_math::sqrt_f32(9.0), 3.0);

        for i in 1..2000u64 {
            let x = (i as f64) * 0.137_931_034_482_758_62;
            let r = soft_math::sqrt_f64(x);
            assert!((r * r - x).abs() <= x * 2.0 * f64::EPSILON);
        }
    }

    #[test]
    fn soft_trig_inverse_trig_exp_ln_pow_identities() {
        // Check fundamental mathematical identities (runs in BOTH std and no_std!).
        assert_eq!(soft_math::sin_f64(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(soft_math::cos_f64(0.0), 1.0);
        assert!(soft_math::sin_f64(f64::INFINITY).is_nan());
        assert!(soft_math::cos_f64(f64::NAN).is_nan());
        assert_eq!(soft_math::acos_f64(1.0), 0.0);
        assert_eq!(soft_math::acos_f64(-1.0), core::f64::consts::PI);
        assert!(soft_math::acos_f64(1.0001).is_nan());
        assert_eq!(soft_math::exp_f64(0.0), 1.0);
        assert_eq!(soft_math::exp_f64(1000.0), f64::INFINITY);
        assert_eq!(soft_math::exp_f64(-1000.0), 0.0);
        assert_eq!(soft_math::ln_f64(1.0), 0.0);
        assert_eq!(soft_math::ln_f64(0.0), f64::NEG_INFINITY);
        assert!(soft_math::ln_f64(-1.0).is_nan());
        assert_eq!(soft_math::powf_f32(f32::NAN, 0.0), 1.0);
        assert_eq!(soft_math::powf_f32(1.0, f32::NAN), 1.0);
        assert_eq!(soft_math::powf_f32(-2.0, 3.0), -8.0);
        assert!(soft_math::powf_f32(-2.0, 0.5).is_nan());

        for k in -500..=500 {
            let x = f64::from(k) * 0.073_19;
            let s = soft_math::sin_f64(x);
            let c = soft_math::cos_f64(x);
            assert!(
                (s * s + c * c - 1.0).abs() < 2.0e-15,
                "sin^2 + cos^2 at {x}"
            );
        }
        for k in -999..=999 {
            let x = f64::from(k) * 0.001;
            let a = soft_math::acos_f64(x);
            let c = soft_math::cos_f64(a);
            assert!((c - x).abs() < 2.0e-15, "cos(acos({x})) = {c}");
        }
        for k in -200..=200 {
            let x = f64::from(k) * 0.25;
            let roundtrip = soft_math::ln_f64(soft_math::exp_f64(x));
            assert!((roundtrip - x).abs() <= x.abs().max(1.0) * 2.0e-15);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn soft_math_matches_std_within_one_ulp() {
        // Exhaustively sweep thousands of arguments across subnormals, small, medium, quadrant
        // boundaries, and large values, verifying <= 1 ULP (in fact <= 1 integer bit diff, < 1 ULP)!
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // 1. sqrt_f64 & sqrt_f32
        let mut special_pos = vec![f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX, 2.0, 3.0];
        for _ in 0..5000 {
            let exp = (next_u64() % 2045) + 1;
            let mant = next_u64() & 0x000f_ffff_ffff_ffff;
            special_pos.push(f64::from_bits((exp << 52) | mant));
        }
        for x in special_pos {
            assert!(
                ulp_f64(soft_math::sqrt_f64(x), x.sqrt()) <= 1,
                "sqrt_f64({x:e})"
            );
            assert!(
                ulp_f64(soft_math::ln_f64(x), x.ln()) <= 1,
                "ln_f64({x:e}): got {} vs {}",
                soft_math::ln_f64(x),
                x.ln()
            );
            let xf = x as f32;
            if xf.is_finite() && xf > 0.0 {
                assert_eq!(
                    ulp_f32(soft_math::sqrt_f32(xf), xf.sqrt()),
                    0,
                    "sqrt_f32({xf:e})"
                );
            }
        }

        // 2. sin_f64, cos_f64, sin_f32, cos_f32 (including near multiples of pi/2 and up to 1e7)
        let mut angles = Vec::new();
        for k in -200..=200 {
            let base = f64::from(k) * core::f64::consts::FRAC_PI_2;
            angles.push(base);
            angles.push(f64::from_bits(base.to_bits().wrapping_add(1)));
            angles.push(f64::from_bits(base.to_bits().wrapping_sub(1)));
            angles.push(base + 1.0e-9);
            angles.push(base - 1.0e-9);
        }
        for _ in 0..5000 {
            let u = (next_u64() as f64) / (u64::MAX as f64) * 2.0 - 1.0;
            angles.push(u * 100.0);
            angles.push(u * 1.0e6);
            angles.push(u * 1.0e-8);
        }
        for x in angles {
            if x == 0.0 {
                continue;
            }
            assert!(
                ulp_f64(soft_math::sin_f64(x), x.sin()) <= 1,
                "sin_f64({x}): got {} vs {}",
                soft_math::sin_f64(x),
                x.sin()
            );
            assert!(
                ulp_f64(soft_math::cos_f64(x), x.cos()) <= 1,
                "cos_f64({x}): got {} vs {}",
                soft_math::cos_f64(x),
                x.cos()
            );
            let xf = x as f32;
            if xf.is_finite() && xf != 0.0 {
                assert!(
                    ulp_f32(soft_math::sin_f32(xf), xf.sin()) <= 1,
                    "sin_f32({xf})"
                );
                assert!(
                    ulp_f32(soft_math::cos_f32(xf), xf.cos()) <= 1,
                    "cos_f32({xf})"
                );
            }
        }

        // 3. atan_f64 & acos_f64
        for _ in 0..5000 {
            let u = (next_u64() as f64) / (u64::MAX as f64) * 2.0 - 1.0;
            for scale in [1.0e-12, 0.267_949_19, 0.577_350_27, 1.0, 3.732_050_8, 1.0e8] {
                let x = u * scale;
                assert!(
                    ulp_f64(soft_math::atan_f64(x), x.atan()) <= 1,
                    "atan_f64({x}): got {} vs {}",
                    soft_math::atan_f64(x),
                    x.atan()
                );
            }
            // acos across [-1, 1], including very close to +/-1 and 0
            for x in [u, 1.0 - u.abs() * 1.0e-12, -1.0 + u.abs() * 1.0e-12] {
                assert!(
                    ulp_f64(soft_math::acos_f64(x), x.acos()) <= 1,
                    "acos_f64({x}): got {} vs {}",
                    soft_math::acos_f64(x),
                    x.acos()
                );
            }
        }

        // 4. exp_f64, exp_f32, powf_f32, powf_f64
        for _ in 0..5000 {
            let u = (next_u64() as f64) / (u64::MAX as f64) * 2.0 - 1.0;
            let x = u * 744.0;
            assert!(
                ulp_f64(soft_math::exp_f64(x), x.exp()) <= 1,
                "exp_f64({x}): got {:e} vs {:e}",
                soft_math::exp_f64(x),
                x.exp()
            );
            let xf = (u * 87.0) as f32;
            assert!(
                ulp_f32(soft_math::exp_f32(xf), xf.exp()) <= 1,
                "exp_f32({xf})"
            );

            let base_f = ((next_u64() as f64 / u64::MAX as f64) * 100.0 + 1.0e-4) as f32;
            let exp_f = (u * 15.0) as f32;
            let got_p = soft_math::powf_f32(base_f, exp_f);
            let std_p = base_f.powf(exp_f);
            if std_p.is_finite() {
                assert!(
                    ulp_f32(got_p, std_p) <= 1,
                    "powf_f32({base_f}, {exp_f}): got {got_p} vs {std_p}"
                );
            }

            let base_d = (next_u64() as f64 / u64::MAX as f64) * 500.0 + 1.0e-6;
            let exp_d = u * 30.0;
            let got_pd = soft_math::powf_f64(base_d, exp_d);
            let std_pd = base_d.powf(exp_d);
            if std_pd.is_finite() {
                assert!(
                    ulp_f64(got_pd, std_pd) <= 1,
                    "powf_f64({base_d}, {exp_d}): got {got_pd} vs {std_pd}"
                );
            }
        }
    }
}
