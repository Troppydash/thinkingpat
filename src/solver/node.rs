use serde::{Deserialize, Serialize};

use crate::{
    game::board::{Player, Street},
    solver::engine::MAX_ACTIONS,
};

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, PartialOrd)]
pub enum Winnings {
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
    pub(crate) actions: usize,
}

impl BettingNode {
    pub fn new(
        children: [usize; MAX_ACTIONS],
        policy_offset: usize,
        winnings: Winnings,
        stm: Player,
        street: Street,
        actions: usize,
    ) -> Self {
        Self {
            children,
            policy_offset,
            winnings,
            stm,
            street,
            actions,
        }
    }

    pub fn is_terminal(&self) -> bool {
        self.winnings != Winnings::None
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(8))]
pub struct HotNode {
    /// children 1 and 2 because child 0 is always `index + 1`
    right: [u16; MAX_ACTIONS - 1],
    /// if non-terminal: local policy id within its street. if terminal: BB winnings (SB = -BB)
    data: u16,
    /// HOT_* kind | actions << 2
    kind_actions: u8,
    /// stm * Street::COUNT + street the flattened `EngineGroupCache` index
    pub(crate) slot: u8,
}

pub const HOT_INNER: u8 = 0;
pub const HOT_VALUE: u8 = 1;
pub const HOT_BB_VALUE: u8 = 2;

impl HotNode {
    pub fn new(index: usize, node: &BettingNode, street_base: &[usize; Street::COUNT]) -> Self {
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
    pub fn kind(&self) -> u8 {
        self.kind_actions & 0b11
    }

    #[inline]
    pub fn actions(&self) -> usize {
        usize::from(self.kind_actions >> 2)
    }

    #[inline]
    pub fn street(&self) -> usize {
        usize::from(self.slot) % Street::COUNT
    }

    #[inline]
    pub fn stm(&self) -> usize {
        usize::from(self.slot) / Street::COUNT
    }

    #[inline]
    pub fn winnings(&self) -> [i16; 2] {
        debug_assert!(self.kind() != HOT_INNER);

        let bb = self.data as i16;
        [bb, -bb]
    }

    #[inline]
    pub fn children(&self, node_index: usize) -> [usize; MAX_ACTIONS] {
        [
            node_index + 1,
            usize::from(self.right[0]),
            usize::from(self.right[1]),
        ]
    }

    #[inline]
    pub fn policy(&self) -> usize {
        debug_assert!(self.kind() == HOT_INNER);

        usize::from(self.data)
    }
}
