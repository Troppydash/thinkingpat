use std::{
    fs::File,
    io::{BufWriter, Write},
};

use rand::distr::{Distribution, weighted::WeightedIndex};
use serde::{Deserialize, Serialize};

use crate::{
    bot::bot::Bot,
    game::board::{Action, Board},
    solver::{
        engine::{Actions, DEFAULT_PLAY_THRESHOLD, MAX_ACTIONS, Solver, as_bytes, purify},
        group::EngineGroups,
    },
};

type Policy = [f32; MAX_ACTIONS];

#[repr(C)]
#[derive(Clone, Copy, Deserialize, Serialize)]
struct InferenceNode {
    children: [usize; MAX_ACTIONS],
    policy_start: usize, // byte offset of this node's group 0
    policy_stride: usize, // bytes between consecutive groups (group-major layout)
}

pub struct InferenceSolver {
    mmap: memmap2::Mmap,
    groups: EngineGroups,
    pub play_threshold: f32,
}

impl InferenceSolver {
    fn get_node(&self, node: usize) -> &InferenceNode {
        unsafe {
            &*(self.mmap.as_ptr().add(node * size_of::<InferenceNode>()) as *const InferenceNode)
        }
    }

    fn get_strategy(&self, node: &InferenceNode, group: usize) -> Policy {
        unsafe {
            *(self
                .mmap
                .as_ptr()
                .add(node.policy_start + group * node.policy_stride)
                as *const Policy)
        }
    }

    const BUFFER_SIZE: usize = 64 * 1024;

    /// Writes mmap-able file to disk
    pub fn write_mmap(filename: &str, out: &str, groups: EngineGroups) {
        println!("info writing mmap to {}", out);
        let mut writer =
            BufWriter::with_capacity(Self::BUFFER_SIZE, File::create_new(out).unwrap());
        let solver = Solver::load(filename, groups);

        let nodes = solver.nodes.len();
        for node in solver.nodes.iter() {
            if node.is_terminal() {
                writer
                    .write_all(as_bytes(&InferenceNode {
                        children: [usize::MAX; MAX_ACTIONS],
                        policy_start: usize::MAX,
                        policy_stride: 0,
                    }))
                    .unwrap();
                continue;
            }

            let policy_start =
                nodes * size_of::<InferenceNode>() + node.policy_offset * size_of::<Policy>();
            let policy_stride = solver.street_stride(node.street) * size_of::<Policy>();

            let inference_node = InferenceNode {
                children: node.children.to_vec().try_into().unwrap(),
                policy_start,
                policy_stride,
            };

            writer.write_all(as_bytes(&inference_node)).unwrap();
        }

        for policy in solver.policies.iter() {
            writer.write_all(as_bytes(&policy.strategies())).unwrap();
        }
    }

    pub fn load(filename: &str, groups: EngineGroups) -> Self {
        let mmap = unsafe { memmap2::Mmap::map(&File::open(filename).unwrap()).unwrap() };
        Self {
            mmap,
            groups,
            play_threshold: DEFAULT_PLAY_THRESHOLD,
        }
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

            node = self.get_node(node).children[index];
            assert!(node != usize::MAX);
            assert!(self.get_node(node).policy_start != usize::MAX);
        }

        let group = self
            .groups
            .get(board.stm(), board.street(), &board.card_state_full());

        let actions = board.get_actions().len();
        let strategies = self.get_strategy(self.get_node(node), group);
        let total: f64 = strategies[..actions].iter().map(|x| *x as f64).sum();
        let mut strategy = [0.0; MAX_ACTIONS];
        if total < f64::EPSILON {
            strategy[..actions].fill(1.0 / actions as f32);
        } else {
            for i in 0..actions {
                strategy[i] = (strategies[i] as f64 / total) as f32;
            }
        }
        purify(strategy, actions, self.play_threshold)
    }
}

impl Bot for InferenceSolver {
    fn name(&self) -> String {
        "inference".to_string()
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
