use std::rc::Rc;

use crate::{
    bot::bot::Bot,
    dist::{
        sample::{Preflop, SamplePreflopVersions},
        texture::{BINS, Flop, River, TextureFlopVersions, TextureRiverVersions, TextureTurnVersions, Turn},
    },
    game::{
        board::{Action, Board, Street},
        card::CardSet,
    },
    group::index::SuitIndex,
    ver::try_load,
};

struct Tables {
    preflop: Preflop,
    flop: Flop,
    turn: Turn,
    river: River,
    indices: [SuitIndex; Street::COUNT],
}

/// Plays the action with the best EV against a random hand
#[derive(Clone)]
pub struct Equity(Rc<Tables>);

impl Equity {
    pub fn new(path: &str) -> Self {
        Self(Rc::new(Tables {
            preflop: try_load(&SamplePreflopVersions::V2, path),
            flop: try_load(&TextureFlopVersions::V2, path),
            turn: try_load(&TextureTurnVersions::V2, path),
            river: try_load(&TextureRiverVersions::V2, path),
            indices: Street::ALL.map(|street| SuitIndex::new(2, street.visible_community())),
        }))
    }

    fn equity(&self, hand: CardSet, community: CardSet, street: Street) -> f32 {
        let tables = &*self.0;
        let index = &tables.indices[street as usize];
        let mean = |bins: [f32; BINS]| -> f32 {
            bins.iter()
                .enumerate()
                .map(|(i, p)| p * (i as f32 + 0.5) / BINS as f32)
                .sum()
        };
        
        match street {
            Street::Preflop => mean(tables.preflop.equity(hand, index)),
            Street::Flop => mean(tables.flop.equity(hand, community, index)),
            Street::Turn => mean(tables.turn.equity(hand, community, index)),
            Street::River => tables.river.equity(hand, community, index),
        }
    }
}

impl Bot for Equity {
    fn play(&mut self, board: &Board, history: &[Action]) -> Action {
        let card = board.card_state();
        let hand = card.hands[board.stm() as usize];
        let community = card.community[..board.street().visible_community()]
            .iter()
            .cloned()
            .collect();
        let equity = self.equity(hand, community, board.street());

        let raises = history
            .iter()
            .filter(|x| match *x {
                Action::Fold => false,
                Action::Call => false,
                Action::Raise(_) => true,
            })
            .cloned()
            .collect::<Vec<Action>>()
            .len();

        let fade = 0.9 * raises as f32;

        let pot = board.pot();
        let mut best = f32::NEG_INFINITY;
        let mut best_i = 0;
        for (i, action) in board.get_actions().iter().enumerate() {
            let ev = if *action == Action::Fold {
                0.0
            } else {
                // Assume the opponent calls our extra raise.
                let matching_bet = match *action {
                    Action::Raise(amount) => amount as f32,
                    _ => 0.0,
                };
                equity * (pot as f32 + matching_bet)
                    - (1.0 - equity) * board.cost(*action) as f32
                    - fade
            };
            if ev > best {
                best_i = i;
                best = ev;
            }
        }

        board.get_actions()[best_i]
    }

    fn name(&self) -> String {
        "equity".to_string()
    }

    fn newgame(&mut self) {}
}
