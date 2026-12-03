use arrayvec::ArrayVec;

use crate::{
    game::{
        board::{Board, CardState, Player, Street},
        card::CardSet,
    },
    group::{
        equity::{
            FlopGroup, FlopGroupVersions, PreflopExactGroup, PreflopGroup, PreflopGroupVersions,
            RiverGroup, RiverGroupVersions, TurnGroup, TurnGroupVersions, UnitGroup,
        },
        group::Group,
        index::SuitIndex,
    },
    ver::{Versioned, try_load},
    versions,
};

use std::assert_matches;

pub struct EngineGroupCache {
    /// Per board cache[side][street] = group
    cache: [[usize; Street::COUNT]; Player::COUNT],
}

impl EngineGroupCache {
    pub fn get(&self, stm: Player, street: Street) -> usize {
        self.cache[stm as usize][street as usize]
    }

    #[inline]
    pub fn get_raw(&self, stm: usize, street: usize) -> usize {
        self.cache[stm][street]
    }

    #[inline]
    pub fn get_slot(&self, slot: usize) -> usize {
        self.cache.as_flattened()[slot]
    }
}

pub struct EngineGroups {
    /// groups[street][by_street_radix]
    groups: [Vec<Box<dyn Group>>; Street::COUNT],
    suit_indices: [SuitIndex; Street::COUNT],
}

fn mixed_radix(sizes: &[usize], values: &[usize]) -> usize {
    sizes
        .iter()
        .zip(values)
        .fold(0, |acc, (&s, &v)| acc * s + v)
}

versions!(EngineGroupsVersions, V6);

impl Versioned<EngineGroupsVersions> for EngineGroups {
    fn build(version: &EngineGroupsVersions, path: &str) -> Self {
        assert_matches!(*version, EngineGroupsVersions::V6);

        let groups = Street::ALL.map(|street| -> Vec<Box<dyn Group>> {
            match street {
                Street::Preflop => {
                    vec![Box::new(PreflopExactGroup::new())]
                }
                Street::Flop => {
                    vec![
                        Box::new(try_load::<PreflopGroupVersions, PreflopGroup>(
                            &PreflopGroupVersions::V6Flop,
                            path,
                        )),
                        Box::new(try_load::<FlopGroupVersions, FlopGroup>(
                            &FlopGroupVersions::V6Flop,
                            path,
                        )),
                    ]
                }
                Street::Turn => {
                    vec![
                        Box::new(UnitGroup),
                        Box::new(try_load::<FlopGroupVersions, FlopGroup>(
                            &FlopGroupVersions::V6Turn,
                            path,
                        )),
                        Box::new(try_load::<TurnGroupVersions, TurnGroup>(
                            &TurnGroupVersions::V6Turn,
                            path,
                        )),
                    ]
                }
                Street::River => {
                    vec![
                        Box::new(UnitGroup),
                        Box::new(try_load::<FlopGroupVersions, FlopGroup>(
                            &FlopGroupVersions::V6River,
                            path,
                        )),
                        Box::new(try_load::<TurnGroupVersions, TurnGroup>(
                            &TurnGroupVersions::V6River,
                            path,
                        )),
                        Box::new(try_load::<RiverGroupVersions, RiverGroup>(
                            &RiverGroupVersions::V6River,
                            path,
                        )),
                    ]
                }
            }
        });

        let suit_indices = Street::ALL.map(|street| SuitIndex::new(2, street.visible_community()));
        Self {
            groups,
            suit_indices,
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        unimplemented!()
    }

    fn from_bytes(_version: &EngineGroupsVersions, _path: &str, _bytes: &[u8]) -> Self {
        unimplemented!()
    }

    fn should_cache(_version: &EngineGroupsVersions) -> bool {
        false
    }
}

impl EngineGroups {
    pub fn to_cache(&self, board: &Board) -> EngineGroupCache {
        let mut group_cache = [[0; Street::COUNT]; Player::COUNT];
        let cards = board.card_state_full();

        // here because we use it twice
        let communities: ArrayVec<CardSet, { Street::COUNT }> = Street::ALL
            .into_iter()
            .map(|street| {
                cards.community[..street.visible_community()]
                    .iter()
                    .copied()
                    .collect()
            })
            .collect();

        for player in Player::ALL {
            let hand = cards.hands[player as usize];
            let indices = Street::ALL.map(|substreet| {
                self.suit_indices[substreet as usize].map(hand, communities[substreet as usize])
            });

            for street in Street::ALL {
                let group_sizes: ArrayVec<usize, { Street::COUNT }> = self.groups[street as usize]
                    .iter()
                    .map(|g| g.size())
                    .collect();

                let groups: ArrayVec<usize, { Street::COUNT }> = Street::ALL
                    .into_iter()
                    .zip(self.groups[street as usize].iter())
                    .map(|(substreet, g)| {
                        g.from_index(indices[substreet as usize])
                            .unwrap_or_else(|| g.map(hand, communities[substreet as usize]))
                    })
                    .collect();

                let group = mixed_radix(&group_sizes, &groups);
                group_cache[player as usize][street as usize] = group;
            }
        }

        EngineGroupCache { cache: group_cache }
    }

    pub fn get(&self, player: Player, street: Street, cards: &CardState) -> usize {
        let hand = cards.hands[player as usize];
        let group_sizes: ArrayVec<usize, { Street::COUNT }> = self.groups[street as usize]
            .iter()
            .map(|g| g.size())
            .collect();
        let groups: ArrayVec<usize, { Street::COUNT }> = Street::ALL
            .into_iter()
            .zip(self.groups[street as usize].iter())
            .map(|(substreet, g)| {
                g.map(
                    hand,
                    cards.community[..substreet.visible_community()]
                        .iter()
                        .copied()
                        .collect(),
                )
            })
            .collect();

        mixed_radix(&group_sizes, &groups)
    }

    pub fn size(&self) -> usize {
        self.groups
            .iter()
            .map(|groups| groups.iter().map(|g| g.size()).product::<usize>())
            .sum()
    }

    pub fn street_size(&self, street: Street) -> usize {
        self.groups[street as usize]
            .iter()
            .map(|g| g.size())
            .product()
    }

    pub fn iter_groups(&self, mut f: impl FnMut(Street, Street, &Box<dyn Group>)) {
        for (street, groups) in Street::ALL.into_iter().zip(self.groups.iter()) {
            for (substreet, group) in Street::ALL.into_iter().zip(groups) {
                f(street, substreet, group);
            }
        }
    }
}
