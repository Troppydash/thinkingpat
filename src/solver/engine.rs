use core::panic;
use std::{
    collections::VecDeque, fs::File, io::{self, BufReader, BufWriter, Read, Write}, time::Instant,
};

use fxhash::FxHashMap;
use rand::{
    Rng, RngExt, SeedableRng,
    distr::{Distribution, weighted::WeightedIndex},
};
use serde::{Deserialize, Serialize};

use crate::{
    bot::bot::Bot,
    game::board::{
        Action, Board, CardState,
        Outcome::{self},
        Player, Street,
    },
    solver::group::{EngineGroupCache, EngineGroups},
};

const ITER_PRINT: usize = 100_000;

/// aim for per 5 min
const ITER_SAVE: usize = 20_000_000;

/// aim for per 5 min
const ITER_RESPONSE: usize = 5_000_000;

const DISCOUNT_NODES_PER_PERIOD: u64 = 20_000_000;

pub const MAX_ACTIONS: usize = 3;
pub type Actions = [f32; MAX_ACTIONS];

pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, size_of::<T>()) }
}

#[repr(C)]
#[derive(Default, Clone, Copy, Serialize, Deserialize)]
pub struct InfosetData {
    // TODO: consider fixed point
    regret_sum: Actions,
    pub strategy_sum: Actions,
    discount_period: u32,
}

impl InfosetData {
    fn discount_to(&mut self, period: u32) {
        let previous = self.discount_period.max(1);
        debug_assert!(period >= previous);
        if previous != period {
            // Product of k/(k+1) over skipped boundaries telescopes.
            let factor = previous as f64 / period as f64;
            for x in &mut self.regret_sum {
                *x = (*x as f64 * factor) as f32;
            }
            for x in &mut self.strategy_sum {
                *x = (*x as f64 * factor) as f32;
            }
        }
        self.discount_period = period;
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

fn sample_strategy(strategy: &Actions, actions: usize, rng: &mut impl Rng) -> usize {
    let weights = &strategy[..actions];
    let total: f64 = weights.iter().map(|&x| x as f64).sum();
    let draw = rng.random::<f64>() * total;

    let mut cumulative = 0.0;
    for i in 0..actions {
        cumulative += strategy[i] as f64;
        if draw < cumulative {
            return i;
        }
    }

    actions - 1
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

pub struct Solver {
    pub(crate) nodes: Vec<BettingNode>,
    pub(crate) policies: Vec<InfosetData>,
    groups: EngineGroups,
    /// non-terminal nodes per street
    street_stride: [usize; Street::COUNT],
    iters: usize,
    nodes_touched: u64,
    discount_period: u32,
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
        }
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
        let regrets = &data.regret_sum;
        let total: f64 = regrets[..actions].iter().map(|x| x.max(0.0) as f64).sum();
        let mut strategy = [0.0; MAX_ACTIONS];
        if total < f64::EPSILON {
            strategy[..actions].fill(1.0 / actions as f32);
        } else {
            for i in 0..actions {
                strategy[i] = (regrets[i].max(0.0) as f64 / total) as f32;
            }
        }
        strategy
    }

    #[inline]
    fn average_strategy(&self, data: &InfosetData, actions: usize) -> Actions {
        let strategies = &data.strategy_sum;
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
        let node = &self.nodes[child_node];
        if !node.is_terminal() {
            let child_group = group_cache.get(node.stm, node.street);
            let policy_offset = self.policy_index(child_node, child_group);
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

    fn mc_cfr(
        &mut self,
        responder: Player,
        base_board: &Board,
        node_index: usize,
        group_cache: &EngineGroupCache,
        rng: &mut impl Rng,
    ) -> f64 {
        self.nodes_touched += 1;

        // terminal
        if self.nodes[node_index].is_terminal() {
            let winnings = match self.nodes[node_index].winnings {
                Winnings::None => panic!(),
                Winnings::Value(winnings) => winnings,
                Winnings::BBValue(winnings) => match base_board.expert_showdown() {
                    None => [0, 0],
                    Some(Player::BB) => winnings,
                    Some(Player::SB) => [winnings[1], winnings[0]],
                },
            };

            return winnings[responder as usize] as f64;
        }

        let node = &self.nodes[node_index];
        let stm = node.stm;
        let street = node.street;
        let actions = node.actions;

        // prefetch early, also for sampled path
        for i in 0..actions {
            self.prefetch(self.nodes[node_index].children[i], group_cache);
        }

        let group = group_cache.get(stm, street);

        let discount_period = self.discount_period;
        self.policy_mut(node_index, group)
            .discount_to(discount_period);

        let data = *self.policy(node_index, group);
        let strategy = self.regret_matching(&data, actions, rng);

        let value: f64;
        if stm != responder {
            let sampled = sample_strategy(&strategy, actions, rng);
            let child_node = self.nodes[node_index].children[sampled];
            value = self.mc_cfr(responder, base_board, child_node, group_cache, rng);

            let data = self.policy_mut(node_index, group);
            for i in 0..actions {
                data.strategy_sum[i] += strategy[i];
            }
        } else {
            let mut counterfactual_value = [0.0_f64; MAX_ACTIONS];

            for i in 0..actions {
                let child_node = self.nodes[node_index].children[i];
                counterfactual_value[i] =
                    self.mc_cfr(responder, base_board, child_node, group_cache, rng);
            }

            value = counterfactual_value
                .iter()
                .enumerate()
                .map(|(i, v)| strategy[i] as f64 * v)
                .sum();

            // regret sum update
            let data = self.policy_mut(node_index, group);
            for i in 0..actions {
                data.regret_sum[i] += (counterfactual_value[i] - value) as f32;
            }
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

        let mut rng = rand::rngs::SmallRng::seed_from_u64(42);

        let initial_iters = self.iters;
        let target = self.iters.saturating_add(iters);
        let start = Instant::now();
        while self.iters < target {
            self.iters += 1;

            if self.iters % ITER_PRINT == 0 {
                println!(
                    "info cfr iter {} period {} iter/s {}",
                    self.iters,
                    self.discount_period,
                    (self.iters - initial_iters) as u64 * 1000
                        / (start.elapsed().as_millis() as u64).max(1)
                );
            }

            for player in Player::ALL {
                let board = Board::new_rng(&mut rng);
                let group_cache = self.groups.to_cache(&board);
                self.mc_cfr(player, &board, 0, &group_cache, &mut rng);
                self.discount_period = (self.nodes_touched / DISCOUNT_NODES_PER_PERIOD + 1) as u32;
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
        let mut encoder = zstd::stream::write::Encoder::new(writer, 7)?;
        encoder.write_all(&(nodes.len() as u64).to_le_bytes())?;
        encoder.write_all(&(policies.len() as u64).to_le_bytes())?;
        encoder.write_all(&(iters as u64).to_le_bytes())?;
        encoder.write_all(&nodes_touched.to_le_bytes())?;

        encoder.write_all(unsafe {
            std::slice::from_raw_parts(policies.as_ptr() as *const u8, size_of_val(policies))
        })?;

        encoder.finish()?.flush()
    }

    pub fn load(filename: &str, groups: EngineGroups) -> Self {
        let mut reader = zstd::stream::read::Decoder::new(BufReader::with_capacity(
            Self::CHECKPOINT_BUFFER_SIZE,
            File::open(filename).unwrap(),
        ))
        .unwrap();

        let mut solver = Self::new(groups);
        solver.make_betting_tree();

        let num_nodes = read_u64(&mut reader).unwrap() as usize;
        assert_eq!(solver.nodes.len(), num_nodes);

        let num_policies = read_u64(&mut reader).unwrap() as usize;
        assert_eq!(solver.policies.len(), num_policies);

        solver.iters = read_u64(&mut reader).unwrap() as usize;
        solver.nodes_touched = read_u64(&mut reader).unwrap();
        solver.discount_period =
            u32::try_from(solver.nodes_touched / DISCOUNT_NODES_PER_PERIOD + 1).unwrap();

        reader
            .read_exact(unsafe {
                std::slice::from_raw_parts_mut(
                    solver.policies.as_mut_ptr() as *mut u8,
                    size_of_val(&solver.policies[..]),
                )
            })
            .unwrap();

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

        self.average_strategy(self.policy(node, group), board.get_actions().len())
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
