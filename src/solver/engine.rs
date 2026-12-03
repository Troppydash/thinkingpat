use std::{
    collections::VecDeque,
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    time::Instant,
};

use rand::{
    Rng, RngExt, SeedableRng,
    distr::{Distribution, weighted::WeightedIndex},
    rngs::SmallRng,
};
use serde::{Deserialize, Serialize};

use crate::{
    bot::bot::Bot,
    game::board::{
        Action, Board,
        Outcome::{self},
        Player, Street,
    },
    solver::group::{EngineGroupCache, EngineGroups},
};

const ITER_PRINT: usize = 1_000_000;

/// aim for per 4 min
const ITER_SAVE: usize = 72_000_000;

/// aim for per 2 min
const ITER_RESPONSE: usize = 30_000_000;

const DISCOUNT_NODES_PER_PERIOD: u64 = 20_000_000;

/// DCFR, at period p:
/// - regrets discounted by PI_1^p p^a / (p^a + 1)
/// - the average strategy weighted by p^gamma
const DCFR_ALPHA: f64 = 1.5;
const DCFR_GAMMA: f64 = 2.0;

const BOARD_REUSE_ITERS: usize = 2;

const EXPLORE_EPS: f64 = 0.04;
const EXPLORE_EPS_U32: u64 = (EXPLORE_EPS * (u32::MAX as f64 + 1.0)) as u64;

pub const MAX_ACTIONS: usize = 3;
pub type Actions = [f32; MAX_ACTIONS];

fn sep(mut n: u64) -> String {
    let mut out = vec![];
    while n > 0 {
        out.push(format!("{:0>3}", (n % 1000)));
        n /= 1000;
    }

    let len = out.len();
    out[len - 1] = out[len - 1].trim_start_matches("0").to_string();

    out.into_iter().rev().collect::<Vec<String>>().join("'")
}

pub const DEFAULT_PLAY_THRESHOLD: f32 = 0.15;

pub fn purify(mut strategy: Actions, actions: usize, threshold: f32) -> Actions {
    let best = (0..actions).fold(0, |b, i| if strategy[i] > strategy[b] { i } else { b });
    for p in &mut strategy[..actions] {
        if *p < threshold {
            *p = 0.0;
        }
    }

    let total: f32 = strategy[..actions].iter().sum();
    if total <= 0.0 {
        strategy[best] = 1.0;
        return strategy;
    }
    strategy[..actions].iter_mut().for_each(|p| *p /= total);
    strategy
}

pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, size_of::<T>()) }
}

/// 16-bit block floating point: value = mantissa * UNIT * 2^shift
#[repr(C, align(16))]
#[derive(Default, Clone, Copy, Serialize, Deserialize)]
pub struct InfosetData {
    regret: [i16; MAX_ACTIONS],
    strategy: [u16; MAX_ACTIONS],
    regret_shift: u8,
    strategy_shift: u8,
}

const REGRET_UNIT_LOG2: u64 = 6; // 1/64
const STRATEGY_UNIT_LOG2: u64 = 10; // 1/1024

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
    fn regrets(&self) -> Actions {
        self.regret.map(|m| m as f32)
    }

    /// Strategy sums up to a common positive factor.
    #[inline]
    pub fn strategies(&self) -> Actions {
        self.strategy.map(|m| m as f32)
    }

    #[inline]
    fn add_regret(&mut self, delta: &[f64; MAX_ACTIONS], actions: usize, rng: &mut impl Rng) {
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
    fn add_strategy(&mut self, delta: &[f64; MAX_ACTIONS], actions: usize, rng: &mut impl Rng) {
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
}

fn adjust_sign(x: f64, stm: Player, child_stm: Player) -> f64 {
    if stm != child_stm { -x } else { x }
}

pub fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

#[inline]
fn sample_regrets(data: &InfosetData, actions: usize, bits: u32) -> usize {
    const _: () = assert!(MAX_ACTIONS == 3);

    // unrolled for actions
    let w = data.regret.map(|r| i32::from(r).max(0) as u64);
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

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, PartialOrd)]
enum Winnings {
    None,
    Value([i16; Player::COUNT]),
    BBValue([i16; Player::COUNT]),
}

/// Note that the history is encapsulated in the children *pointers
#[derive(Copy, Clone, Serialize, Deserialize)]
pub struct BettingNode {
    /// indices of action childs
    pub(crate) children: [usize; MAX_ACTIONS],
    /// base index into policies. add `group * street_stride[street]` (group-major per street).
    pub(crate) policy_offset: usize,
    // metadata //
    winnings: Winnings,
    stm: Player,
    pub(crate) street: Street,
    actions: usize,
}

impl BettingNode {
    pub fn is_terminal(&self) -> bool {
        self.winnings != Winnings::None
    }
}

/// L2 prefetches of the next deal's slabs per visited node
const LOOKAHEAD_PER_NODE: usize = 8;
const LOOKAHEAD_RANGES: usize = Player::COUNT * (Street::COUNT - 1);

#[derive(Clone, Copy, Default)]
#[repr(C, align(8))]
struct HotNode {
    /// children 1 and 2 because child 0 is always `index + 1`
    right: [u16; MAX_ACTIONS - 1],
    /// if non-terminal: local policy id within its street. if terminal: BB winnings (SB = -BB)
    data: u16,
    /// HOT_* kind | actions << 2
    kind_actions: u8,
    /// stm * Street::COUNT + street the flattened `EngineGroupCache` index
    slot: u8,
}

const HOT_INNER: u8 = 0;
const HOT_VALUE: u8 = 1;
const HOT_BB_VALUE: u8 = 2;

impl HotNode {
    fn new(index: usize, node: &BettingNode, street_base: &[usize; Street::COUNT]) -> Self {
        let zero_sum = |w: [i16; 2]| {
            assert_eq!(w[0], -w[1]);
            w[0] as u16
        };

        let (kind, data) = match node.winnings {
            Winnings::None => (
                HOT_INNER,
                u16::try_from(node.policy_offset - street_base[node.street as usize]).unwrap(),
            ),
            Winnings::Value(w) => (HOT_VALUE, zero_sum(w)),
            Winnings::BBValue(w) => (HOT_BB_VALUE, zero_sum(w)),
        };

        let mut right = [u16::MAX; MAX_ACTIONS - 1];
        if node.actions > 0 {
            assert_eq!(node.children[0], index + 1);
        }
        for i in 1..node.actions {
            right[i - 1] = u16::try_from(node.children[i]).unwrap();
        }

        Self {
            right,
            data,
            kind_actions: kind | (node.actions as u8) << 2,
            slot: (node.stm as usize * Street::COUNT + node.street as usize) as u8,
        }
    }

    #[inline]
    fn kind(&self) -> u8 {
        self.kind_actions & 0b11
    }

    #[inline]
    fn actions(&self) -> usize {
        usize::from(self.kind_actions >> 2)
    }

    #[inline]
    fn street(&self) -> usize {
        usize::from(self.slot) % Street::COUNT
    }

    #[inline]
    fn stm(&self) -> usize {
        usize::from(self.slot) / Street::COUNT
    }

    #[inline]
    fn winnings(&self) -> [i16; 2] {
        debug_assert!(self.kind() != HOT_INNER);

        let bb = self.data as i16;
        [bb, -bb]
    }
}

pub struct Solver {
    pub(crate) nodes: Vec<BettingNode>,
    pub(crate) policies: Vec<InfosetData>,
    groups: EngineGroups,
    /// non-terminal nodes per street
    street_stride: [usize; Street::COUNT],
    iters: usize,
    nodes_touched: u64,
    discount_period: u32,
    /// increment weights for the current period, see `set_period`
    regret_weight: f64,
    strategy_weight: f64,
    pub play_threshold: f32,
    /// first policy index of each street
    street_base: [usize; Street::COUNT],
    hot: Vec<HotNode>,
    update_strategy: bool,
    /// byte ranges of the next deal's policy slabs still to prefetch
    lookahead: [(usize, usize); LOOKAHEAD_RANGES],
    lookahead_index: usize,
}

impl Solver {
    pub fn new(groups: EngineGroups) -> Self {
        Self {
            nodes: vec![],
            policies: vec![],
            groups,
            street_stride: [0; Street::COUNT],
            iters: 0,
            nodes_touched: 0,
            discount_period: 1,
            regret_weight: 1.0,
            strategy_weight: 1.0,
            play_threshold: DEFAULT_PLAY_THRESHOLD,
            street_base: [0; Street::COUNT],
            hot: vec![],
            update_strategy: true,
            lookahead: [(0, 0); LOOKAHEAD_RANGES],
            lookahead_index: LOOKAHEAD_RANGES,
        }
    }

    fn set_period(&mut self, period: u32) {
        if period == self.discount_period {
            return;
        }

        self.discount_period = period;
        self.regret_weight = (1..period)
            .map(|k| {
                let k = (k as f64).powf(DCFR_ALPHA);
                (k + 1.0) / k
            })
            .product();
        self.strategy_weight = (period as f64).powf(DCFR_GAMMA);
    }

    fn estimate_memory(&self) -> usize {
        let nodes = 3200;
        let groups = self.groups.size();

        nodes * size_of::<BettingNode>() + nodes * groups * size_of::<InfosetData>() / 2
    }

    fn traverse(&mut self, board: &Board, prev_action: Option<&Action>) -> usize {
        if let Outcome::Winnings(winnings) = board.outcome() {
            let winnings = match prev_action {
                None | Some(Action::Fold) => Winnings::Value(winnings),
                _ => Winnings::BBValue([board.pot() / 2, -board.pot() / 2]),
            };

            // only winnings is important
            self.nodes.push(BettingNode {
                children: [usize::MAX; MAX_ACTIONS],
                policy_offset: usize::MAX,
                winnings,
                stm: Player::BB,
                street: Street::Preflop,
                actions: 0,
            });

            return self.nodes.len() - 1;
        }

        let actions = board.get_actions();
        let node_id = self.nodes.len();
        self.nodes.push(BettingNode {
            children: [usize::MAX; MAX_ACTIONS],
            policy_offset: usize::MAX, // assigned by layout_policies
            winnings: Winnings::None,
            stm: board.stm(),
            street: board.street(),
            actions: actions.len(),
        });

        for (i, action) in actions.iter().enumerate() {
            let mut new_board = board.clone();
            new_board.play(*action);
            self.nodes[node_id].children[i] = self.traverse(&new_board, Some(action));
        }

        node_id
    }

    fn make_betting_tree(&mut self) {
        self.nodes.clear();
        self.traverse(&Board::new(), None);
        let policy_len = self.layout_policies();
        self.policies = Self::make_policies(policy_len);
    }

    /// Group-major layout within each street, index = street_base + group * stride + local
    fn layout_policies(&mut self) -> usize {
        let mut local = vec![usize::MAX; self.nodes.len()];
        let mut stride = [0; Street::COUNT];
        let mut queue = VecDeque::from([0usize]);
        while let Some(id) = queue.pop_front() {
            let node = &self.nodes[id];
            if node.is_terminal() {
                continue;
            }
            let street = node.street as usize;
            local[id] = stride[street];
            stride[street] += 1;
            queue.extend(node.children[..node.actions].iter().copied());
        }

        let mut base = 0;
        let mut street_base = [0; Street::COUNT];
        for street in Street::ALL {
            street_base[street as usize] = base;
            base += stride[street as usize] * self.groups.street_size(street);
        }

        for (node, &local) in self.nodes.iter_mut().zip(&local) {
            if !node.is_terminal() {
                node.policy_offset = street_base[node.street as usize] + local;
            }
        }
        self.street_stride = stride;
        self.street_base = street_base;
        self.hot = (self.nodes.iter().enumerate())
            .map(|(i, node)| HotNode::new(i, node, &street_base))
            .collect();
        base
    }

    pub fn street_stride(&self, street: Street) -> usize {
        self.street_stride[street as usize]
    }

    #[inline]
    fn policy_index(&self, node: usize, group: usize) -> usize {
        let node = &self.nodes[node];
        node.policy_offset + group * self.street_stride[node.street as usize]
    }

    fn make_policies(n: usize) -> Vec<InfosetData> {
        let mut v = Vec::<InfosetData>::with_capacity(n);
        #[cfg(target_os = "linux")]
        unsafe {
            const HUGE: usize = 2 * 1024 * 1024;
            let start = v.as_mut_ptr() as usize;
            let end = start + n * size_of::<InfosetData>();
            let a = (start + HUGE - 1) & !(HUGE - 1);
            let b = end & !(HUGE - 1);
            if b > a {
                let r = libc::madvise(a as *mut libc::c_void, b - a, libc::MADV_HUGEPAGE);
                assert_eq!(r, 0, "{}", std::io::Error::last_os_error());
            }
        }
        v.resize(n, InfosetData::default());
        v
    }

    #[inline]
    fn regret_matching(
        &mut self,
        data: &InfosetData,
        actions: usize,
        _rng: &mut impl Rng,
    ) -> Actions {
        let positive = data.regret.map(|r| i32::from(r).max(0));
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
    fn average_strategy(&self, data: &InfosetData, actions: usize) -> Actions {
        let strategies = data.strategies();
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

    #[inline]
    fn policy(&self, node: usize, group: usize) -> &InfosetData {
        &self.policies[self.policy_index(node, group)]
    }

    #[inline]
    fn policy_mut(&mut self, node: usize, group: usize) -> &mut InfosetData {
        let index = self.policy_index(node, group);
        &mut self.policies[index]
    }

    #[inline]
    fn prefetch(&self, child_node: usize, group_cache: &EngineGroupCache) {
        let node = &self.hot[child_node];
        if node.kind() == HOT_INNER {
            let street = node.street();
            let child_group = group_cache.get_slot(usize::from(node.slot));
            let policy_offset = self.street_base[street]
                + usize::from(node.data)
                + child_group * self.street_stride[street];

            #[cfg(target_arch = "x86_64")]
            {
                unsafe {
                    use std::arch::x86_64::{_MM_HINT_ET0, _mm_prefetch};
                    _mm_prefetch(
                        self.policies.as_ptr().add(policy_offset) as *const i8,
                        _MM_HINT_ET0,
                    );
                }
            }

            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    use core::arch::aarch64::{_PREFETCH_LOCALITY3, _PREFETCH_WRITE, _prefetch};
                    _prefetch::<_PREFETCH_WRITE, _PREFETCH_LOCALITY3>(
                        self.policies.as_ptr().add(policy_offset) as *const i8,
                    );
                }
            }
        }
    }

    fn queue_lookahead(&mut self, group_cache: &EngineGroupCache) {
        let base = self.policies.as_ptr() as usize;
        let mut i = 0;
        for street in [Street::Flop, Street::Turn, Street::River] {
            for player in Player::ALL {
                let stride = self.street_stride[street as usize];
                let start =
                    self.street_base[street as usize] + group_cache.get(player, street) * stride;

                let bytes = base + start * size_of::<InfosetData>();
                self.lookahead[i] = (
                    bytes & !63,
                    (bytes & !63) + stride * size_of::<InfosetData>(),
                );
                i += 1;
            }
        }

        self.lookahead_index = 0;
    }

    #[inline]
    fn prefetch_ahead(&mut self) {
        let Some((cur, end)) = self.lookahead.get_mut(self.lookahead_index) else {
            return;
        };

        for line in 0..LOOKAHEAD_PER_NODE {
            let addr = (*cur + line * 64) as *const i8;

            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::{_PREFETCH_LOCALITY2, _PREFETCH_WRITE, _prefetch};
                _prefetch::<_PREFETCH_WRITE, _PREFETCH_LOCALITY2>(addr);
            }

            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};
                _mm_prefetch(addr, _MM_HINT_T1);
            }
        }

        *cur += LOOKAHEAD_PER_NODE * 64;
        if *cur >= *end {
            self.lookahead_index += 1;
        }
    }

    #[inline(always)]
    fn mc_cfr(
        &mut self,
        responder: Player,
        base_board: &Board,
        node_index: usize,
        group_cache: &EngineGroupCache,
        rng: &mut impl Rng,
    ) -> f64 {
        self.nodes_touched += 1;

        let node = self.hot[node_index];

        // terminal
        if node.kind() != HOT_INNER {
            let winnings = node.winnings();
            let winnings = if node.kind() == HOT_VALUE {
                winnings
            } else {
                match base_board.expert_showdown() {
                    None => [0, 0],
                    Some(Player::BB) => winnings,
                    Some(Player::SB) => [winnings[1], winnings[0]],
                }
            };

            return winnings[responder as usize] as f64;
        }

        self.mc_cfr_nonterminal(responder, base_board, node_index, node, group_cache, rng)
    }

    #[inline(never)]
    fn mc_cfr_nonterminal(
        &mut self,
        responder: Player,
        base_board: &Board,
        node_index: usize,
        node: HotNode,
        group_cache: &EngineGroupCache,
        rng: &mut impl Rng,
    ) -> f64 {
        self.prefetch_ahead();

        let stm = Player::ALL[node.stm()];
        let street = node.street();
        let actions = node.actions();
        let children = [
            node_index + 1,
            usize::from(node.right[0]),
            usize::from(node.right[1]),
        ];

        // prefetch early, also for sampled path
        for &child in &children[..actions] {
            self.prefetch(child, group_cache);
        }

        let group = group_cache.get_slot(usize::from(node.slot));
        let policy_index =
            self.street_base[street] + usize::from(node.data) + group * self.street_stride[street];

        let data = self.policies[policy_index];
        let strategy = self.regret_matching(&data, actions, rng);

        let value: f64;
        if stm != responder {
            // lower for eps upper for rng
            let bits = rng.next_u64();
            let sampled = if (bits as u32 as u64) < EXPLORE_EPS_U32 {
                (((bits >> 32) * actions as u64) >> 32) as usize
            } else {
                sample_regrets(&data, actions, (bits >> 32) as u32)
            };
            value = self.mc_cfr(responder, base_board, children[sampled], group_cache, rng);

            if self.update_strategy {
                let delta = strategy.map(|s| s as f64 * self.strategy_weight);
                self.policies[policy_index].add_strategy(&delta, actions, rng);
            }
        } else {
            let mut counterfactual_value = [0.0_f64; MAX_ACTIONS];

            for i in 0..actions {
                counterfactual_value[i] =
                    self.mc_cfr(responder, base_board, children[i], group_cache, rng);
            }

            value = counterfactual_value
                .iter()
                .enumerate()
                .map(|(i, v)| strategy[i] as f64 * v)
                .sum();

            // regret sum update
            let delta = counterfactual_value.map(|v| (v - value) * self.regret_weight);
            self.policies[policy_index].add_regret(&delta, actions, rng);
        }

        value
    }

    pub fn solve(&mut self, filename: &str, iters: usize, mut eval: impl FnMut(&mut Self)) {
        if iters == 0 {
            return;
        }

        std::fs::create_dir_all(filename).unwrap();
        println!(
            "info cfr estimate_memory {}mb",
            self.estimate_memory() / 1024 / 1024
        );

        if self.nodes.is_empty() {
            println!("info cfr making betting tree");
            self.make_betting_tree();
        }

        let mut rng = SmallRng::seed_from_u64(42);

        let initial_iters = self.iters;
        let target = self.iters.saturating_add(iters);
        let start = Instant::now();

        let mut deal_rng = SmallRng::seed_from_u64(42 ^ 0x5EED_DEA1);
        let mut deal = |solver: &Self| {
            let board = Board::new_rng(&mut deal_rng);
            let group_cache = solver.groups.to_cache(&board);
            (board, group_cache)
        };

        let mut next = deal(self);
        let mut dealt: Option<(Board, EngineGroupCache)> = None;
        while self.iters < target {
            if (self.iters - initial_iters) % BOARD_REUSE_ITERS == 0 {
                let following = deal(self);
                dealt = Some(std::mem::replace(&mut next, following));
                self.queue_lookahead(&next.1);
                self.update_strategy = true;
            } else {
                self.update_strategy = false;
            }

            self.iters += 1;

            if self.iters % ITER_PRINT == 0 {
                println!(
                    "info cfr iter {} period {} iter/s {}",
                    sep(self.iters as u64),
                    self.discount_period,
                    sep((self.iters - initial_iters) as u64 * 1000
                        / (start.elapsed().as_millis() as u64).max(1))
                );
            }

            let (board, group_cache) = dealt.as_ref().unwrap();
            for player in Player::ALL {
                self.mc_cfr(player, board, 0, group_cache, &mut rng);
                self.set_period((self.nodes_touched / DISCOUNT_NODES_PER_PERIOD + 1) as u32);
            }

            if self.iters % ITER_SAVE == 0 || self.iters == target {
                self.save(&format!("{filename}/iter_{}.bin", self.iters));
            }

            if self.iters % ITER_RESPONSE == 0 {
                eval(self);
            }
        }
    }

    const CHECKPOINT_BUFFER_SIZE: usize = 64 * 1024;

    // do this because `InfosetData` is 16 byte padded
    const CHECKPOINT_ENTRY_BYTES: usize = std::mem::offset_of!(InfosetData, strategy_shift) + 1;

    fn save(&self, filename: &str) {
        let writer = BufWriter::with_capacity(
            Self::CHECKPOINT_BUFFER_SIZE,
            File::create(filename).unwrap(),
        );
        Self::write_checkpoint(
            &self.nodes,
            &self.policies,
            self.iters,
            self.nodes_touched,
            writer,
        )
        .unwrap();
    }

    fn write_checkpoint(
        nodes: &[BettingNode],
        policies: &[InfosetData],
        iters: usize,
        nodes_touched: u64,
        writer: impl Write,
    ) -> io::Result<()> {
        let mut encoder = zstd::stream::write::Encoder::new(writer, 1)?;
        encoder.write_all(&(nodes.len() as u64).to_le_bytes())?;
        encoder.write_all(&(policies.len() as u64).to_le_bytes())?;
        encoder.write_all(&(iters as u64).to_le_bytes())?;
        encoder.write_all(&nodes_touched.to_le_bytes())?;

        let mut buf = Vec::with_capacity(
            Self::CHECKPOINT_BUFFER_SIZE + 8 + 64 * Self::CHECKPOINT_ENTRY_BYTES,
        );
        for chunk in policies.chunks(64) {
            let mask = chunk.iter().enumerate().fold(0u64, |m, (i, p)| {
                m | (as_bytes(p)[..Self::CHECKPOINT_ENTRY_BYTES]
                    .iter()
                    .any(|&b| b != 0) as u64)
                    << i
            });
            buf.extend_from_slice(&mask.to_le_bytes());
            for (i, p) in chunk.iter().enumerate() {
                if mask >> i & 1 != 0 {
                    buf.extend_from_slice(&as_bytes(p)[..Self::CHECKPOINT_ENTRY_BYTES]);
                }
            }
            if buf.len() >= Self::CHECKPOINT_BUFFER_SIZE {
                encoder.write_all(&buf)?;
                buf.clear();
            }
        }
        encoder.write_all(&buf)?;

        encoder.finish()?.flush()
    }

    pub fn load(filename: &str, groups: EngineGroups) -> Self {
        let mut reader = BufReader::with_capacity(
            Self::CHECKPOINT_BUFFER_SIZE,
            zstd::stream::read::Decoder::new(File::open(filename).unwrap()).unwrap(),
        );

        let mut solver = Self::new(groups);
        solver.make_betting_tree();

        let num_nodes = read_u64(&mut reader).unwrap() as usize;
        assert_eq!(solver.nodes.len(), num_nodes);

        let num_policies = read_u64(&mut reader).unwrap() as usize;
        assert_eq!(solver.policies.len(), num_policies);

        solver.iters = read_u64(&mut reader).unwrap() as usize;
        solver.nodes_touched = read_u64(&mut reader).unwrap();
        solver.set_period(
            u32::try_from(solver.nodes_touched / DISCOUNT_NODES_PER_PERIOD + 1).unwrap(),
        );

        for chunk in solver.policies.chunks_mut(64) {
            let mask = read_u64(&mut reader).unwrap();
            for (i, p) in chunk.iter_mut().enumerate() {
                if mask >> i & 1 != 0 {
                    reader
                        .read_exact(unsafe {
                            std::slice::from_raw_parts_mut(
                                p as *mut InfosetData as *mut u8,
                                Self::CHECKPOINT_ENTRY_BYTES,
                            )
                        })
                        .unwrap();
                }
            }
        }

        solver
    }

    pub fn lookup(&self, board: &Board, history: &[Action]) -> Actions {
        let mut node = 0;

        for action in history.iter() {
            // a bit hacky but whatever
            let index = match *action {
                Action::Fold => 0,
                Action::Call => 1,
                Action::Raise(_) => 2,
            };

            node = self.nodes[node].children[index];
            assert!(!self.nodes[node].is_terminal());
        }

        let group = self
            .groups
            .get(board.stm(), board.street(), &board.card_state_full());

        let actions = board.get_actions().len();
        purify(
            self.average_strategy(self.policy(node, group), actions),
            actions,
            self.play_threshold,
        )
    }
}

impl Bot for &mut Solver {
    fn name(&self) -> String {
        "train".to_string()
    }

    fn newgame(&mut self) {}

    fn play(&mut self, board: &Board, history: &[Action]) -> Action {
        let actions = board.get_actions();
        let strategy = self.lookup(board, history);
        let i = WeightedIndex::new(&strategy[..actions.len()])
            .unwrap()
            .sample(&mut rand::rng());
        actions[i]
    }
}
