use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::solver::engine::{Actions, MAX_ACTIONS};

const REGRET_UNIT_LOG2: u64 = 6; // 1/64
const STRATEGY_UNIT_LOG2: u64 = 10; // 1/1024

/// 16-bit block floating point: value = mantissa * UNIT * 2^shift
#[repr(C, align(16))]
#[derive(Default, Clone, Copy, Serialize, Deserialize)]
pub struct InfosetData {
    regret: [i16; MAX_ACTIONS],
    strategy: [u16; MAX_ACTIONS],
    regret_shift: u8,
    strategy_shift: u8,
}

pub const INFOSET_DATA_UNALIGNED: usize = std::mem::offset_of!(InfosetData, strategy_shift);

/// Adds `delta` (true units) to mantissas sharing exponent `shift`, with stochastic rounding
/// so small increments survive in expectation. Rescales so the largest |mantissa| stays
/// within (limit / 4, limit], keeping precision without overflowing.
#[inline]
fn block_add(
    mantissas: [i32; MAX_ACTIONS],
    shift: &mut u8,
    delta: &[f64; MAX_ACTIONS],
    actions: usize,
    unit_log2: u64,
    limit: f64,
    rng: &mut impl Rng,
) -> [i32; MAX_ACTIONS] {
    // 1 / (unit * 2^shift) = 2^(unit_log2 - shift), exact
    let inv_scale = f64::from_bits((1023 + unit_log2 - u64::from(*shift)) << 52);
    let mut values: [f64; MAX_ACTIONS] = std::array::from_fn(|i| {
        if i < actions {
            mantissas[i] as f64 + delta[i] * inv_scale
        } else {
            0.0
        }
    });

    // branch-free rescale black magic using f64 exponents
    const MANTISSA: u64 = (1 << 52) - 1;
    let largest = values
        .iter()
        .fold(0u64, |m, v| m.max(v.to_bits() & !(1 << 63)));

    let limit = limit.to_bits();
    let (e_largest, e_limit) = ((largest >> 52) as i64, (limit >> 52) as i64);
    let (m_largest, m_limit) = (largest & MANTISSA, limit & MANTISSA);

    // fewest halvings k with largest * 2^-k <= limit
    let halve = (e_largest - e_limit + i64::from(m_largest > m_limit)).max(0);
    // fewest doublings j with largest * 2^j * 4 >= limit, capped by the shift (0 if halving)
    let double =
        (e_limit - e_largest - 2 + i64::from(m_largest < m_limit)).clamp(0, i64::from(*shift));

    let steps = double - halve;
    *shift = (i64::from(*shift) - steps) as u8;

    let factor = f64::from_bits(((1023 + steps) as u64) << 52);
    values = values.map(|v| v * factor);

    // one draw, 21 random bits per lane
    let bits = rng.next_u64();
    std::array::from_fn(|i| {
        let u = ((bits >> (21 * i)) & 0x1F_FFFF) as f64 * (1.0 / (1u64 << 21) as f64);
        (values[i] + u).floor() as i32
    })
}

impl InfosetData {
    /// Regrets up to a common positive factor (only ratios and signs are meaningful).
    #[inline]
    pub fn regrets(&self) -> Actions {
        self.regret.map(|m| m as f32)
    }

    /// Strategy sums up to a common positive factor.
    #[inline]
    pub fn strategies(&self) -> Actions {
        self.strategy.map(|m| m as f32)
    }

    #[inline]
    pub fn add_regret(&mut self, delta: &[f64; MAX_ACTIONS], actions: usize, rng: &mut impl Rng) {
        let m = block_add(
            self.regret.map(i32::from),
            &mut self.regret_shift,
            delta,
            actions,
            REGRET_UNIT_LOG2,
            32000.0,
            rng,
        );
        self.regret = m.map(|x| x.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }

    #[inline]
    pub fn add_strategy(&mut self, delta: &[f64; MAX_ACTIONS], actions: usize, rng: &mut impl Rng) {
        let m = block_add(
            self.strategy.map(i32::from),
            &mut self.strategy_shift,
            delta,
            actions,
            STRATEGY_UNIT_LOG2,
            65000.0,
            rng,
        );
        self.strategy = m.map(|x| x.clamp(0, u16::MAX as i32) as u16);
    }

    #[inline]
    pub fn sample_regrets(&self, actions: usize, bits: u32) -> usize {
        const _: () = assert!(MAX_ACTIONS == 3);

        // unrolled for actions
        let w = self.regret.map(|r| i32::from(r).max(0) as u64);
        let sum = w[0] + w[1] + w[2];

        let (total, c0, c1) = if sum == 0 {
            (actions as u64, 1, 2)
        } else {
            (sum, w[0], w[0] + w[1])
        };

        let draw = (u64::from(bits) * total) >> 32;

        if draw < c0 {
            0
        } else if draw < c1 {
            1
        } else {
            actions - 1
        }
    }

    #[inline]
    pub fn regret_matching(&self, actions: usize) -> Actions {
        let positive = self.regret.map(|r| i32::from(r).max(0));
        let sum = positive.iter().sum::<i32>();

        // branch free uniform sampling
        let uniform = -i32::from(sum == 0);
        let total = (sum & !uniform) | (actions as i32 & uniform);

        let mut lane = 0;
        let weights = positive.map(|p| {
            let w = (p & !uniform) | (i32::from(lane < actions) & uniform);
            lane += 1;
            w
        });

        let total = total as f32;
        weights.map(|w| w as f32 / total)
    }

    #[inline]
    pub fn average_strategy(&self, actions: usize) -> Actions {
        let strategies = self.strategies();
        let total: f64 = strategies[..actions].iter().map(|x| *x as f64).sum();
        let mut strategy = [0.0; MAX_ACTIONS];
        if total < f64::EPSILON {
            strategy[..actions].fill(1.0 / actions as f32);
        } else {
            for i in 0..actions {
                strategy[i] = (strategies[i] as f64 / total) as f32;
            }
        }
        strategy
    }
}
