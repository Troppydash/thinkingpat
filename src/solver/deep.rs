// use crate::solver::{
//     engine::{BettingNode, InfosetData, Solver},
//     group::EngineGroups,
//     inference::InferenceSolver,
// };

// pub enum BaseSolver {
//     Train(Solver),
//     Inference(InferenceSolver),
// }

// pub struct DeepCfr {
//     engine_groups: EngineGroups,
//     base: BaseSolver,
//     // TODO: uhh do we have more groups here or more iterations (??), I feel like we are group constrained
// }

// impl DeepCfr {
//     pub fn new(engine_groups: EngineGroups, base: BaseSolver) -> Self {
//         Self {
//             engine_groups,
//             base,
//         }
//     }
// }
