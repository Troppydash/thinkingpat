pub fn pext(x: u64, mut mask: u64) -> u64 {
    #[cfg(target_feature = "bmi2")]
    {
        unsafe { core::arch::x86_64::_pext_u64(x, mask) }
    }

    #[cfg(not(target_feature = "bmi2"))]
    {
        let mut out = 0;
        let mut i = 0;
        while mask > 0 {
            let bit = mask.isolate_lowest_one();
            if (x & bit) > 0 {
                out |= 1 << i;
            }
            mask &= !bit;
            i += 1;
        }

        out
    }
}

pub fn pdep(x: u64, mask: u64) -> u64 {
    #[cfg(target_feature = "bmi2")]
    {
        unsafe { core::arch::x86_64::_pdep_u64(x, mask) }
    }

    #[cfg(not(target_feature = "bmi2"))]
    {
        let mut source = x;
        let mut available = mask;
        let mut out = 0;
        while source != 0 {
            let lowest = available.isolate_lowest_one();
            if source & 1 != 0 {
                out |= lowest;
            }
            source >>= 1;
            available ^= lowest;
        }
        out
    }
}

/// one suit of a [CardSet]
const STRIDE4_13: u64 = 0x0001_1111_1111_1111;

/// `pext(x, STRIDE4_13 << shift)`
#[inline]
pub fn pext_stride4(x: u64, shift: u32) -> u16 {
    #[cfg(not(target_feature = "bmi2"))]
    {
        // Pack bits at 4i into consecutive positions by doubling the group width each step.
        let mut x = (x >> shift) & STRIDE4_13;
        x = (x | (x >> 3)) & 0x0303_0303_0303_0303;
        x = (x | (x >> 6)) & 0x000F_000F_000F_000F;
        x = (x | (x >> 12)) & 0x0000_00FF_0000_00FF;
        x = (x | (x >> 24)) & 0x0000_0000_0000_FFFF;
        x as u16
    }

    #[cfg(target_feature = "bmi2")]
    {
        pext(x, STRIDE4_13 << shift) as u16
    }
}

/// `pdep(x, STRIDE4_13 << shift)`
#[inline]
pub fn pdep_stride4(x: u16, shift: u32) -> u64 {
    #[cfg(not(target_feature = "bmi2"))]
    {
        let mut x = x as u64 & 0x1FFF;
        x = (x | (x << 24)) & 0x0000_00FF_0000_00FF;
        x = (x | (x << 12)) & 0x000F_000F_000F_000F;
        x = (x | (x << 6)) & 0x0303_0303_0303_0303;
        x = (x | (x << 3)) & STRIDE4_13;
        x << shift
    }

    #[cfg(target_feature = "bmi2")]
    {
        pdep(x as u64, STRIDE4_13 << shift)
    }
}

/// `pext(x, 0x1FFF & !holes)` for 13-bit values: delete the bits at `holes`
#[inline]
pub fn pext_holes13(x: u16, holes: u16) -> u16 {
    #[cfg(not(target_feature = "bmi2"))]
    {
        let mut x = x & 0x1FFF & !holes;
        let mut h = holes & 0x1FFF;
        // Highest hole first so lower hole positions stay valid.
        while h != 0 {
            let bit = 15 - h.leading_zeros();
            let low = (1u16 << bit) - 1;
            x = (x & low) | ((x >> 1) & !low);
            h &= !(1 << bit);
        }
        x
    }

    #[cfg(target_feature = "bmi2")]
    {
        pext(x as u64, (0x1FFF & !holes) as u64) as u16
    }
}

/// `pdep(x, 0x1FFF & !holes)` for 13-bit values: open a zero at each bit of `holes`.
#[inline]
pub fn pdep_holes13(x: u16, holes: u16) -> u16 {
    #[cfg(not(target_feature = "bmi2"))]
    {
        let available = 0x1FFF & !holes as u32;
        let mut x = x as u32;
        let mut h = holes as u32 & 0x1FFF;
        // Lowest hole first: each hole is in final coordinates.
        while h != 0 {
            let low = (h & h.wrapping_neg()) - 1;
            x = (x & low) | ((x & !low) << 1);
            h &= h - 1;
        }
        (x & available) as u16
    }

    #[cfg(target_feature = "bmi2")]
    {
        pdep(x as u64, (0x1FFF & !holes) as u64) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn stride4_matches_generic() {
        let mut s = 1;
        for _ in 0..100_000 {
            let x = lcg(&mut s);
            for shift in 0..4 {
                let mask = STRIDE4_13 << shift;
                assert_eq!(pext_stride4(x, shift) as u64, pext(x, mask));
                let r = (x >> 20) as u16 & 0x1FFF;
                assert_eq!(pdep_stride4(r, shift), pdep(r as u64, mask));
            }
        }
    }

    #[test]
    fn holes13_matches_generic() {
        let mut s = 7;
        for _ in 0..100_000 {
            let r = lcg(&mut s);
            let holes = (r as u16) & (r >> 16) as u16 & 0x1FFF;
            let x = (r >> 32) as u16 & 0x1FFF;
            let mask = (0x1FFF & !holes) as u64;
            assert_eq!(pext_holes13(x, holes) as u64, pext(x as u64, mask));
            assert_eq!(pdep_holes13(x, holes) as u64, pdep(x as u64, mask));
        }
    }
}
