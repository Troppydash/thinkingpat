use arrayvec::ArrayVec;

use crate::{
    game::{
        board::{Board, CardState, Player, Street},
        card::CardSet,
    },
    group::{
        equity::{
            FlopGroup, FlopGroupVersions, PreflopExactGroup, PreflopGroup, PreflopGroupVersions,
            RiverGroup, RiverGroupVersions, TurnGroup, TurnGroupVersions,
        },
        group::Group,
    },
    ver::{Versioned, try_load},
    versions,
};

pub struct EngineGroupCache {
    /// Per board cache[side][street] = group
    cache: [[usize; Street::COUNT]; Player::COUNT],
}

impl EngineGroupCache {
    pub fn get(&self, stm: Player, street: Street) -> usize {
        self.cache[stm as usize][street as usize]
    }
}

pub struct EngineGroups {
    /// groups[street][by_street_radix]
    groups: [Vec<Box<dyn Group>>; Street::COUNT],
}

fn mixed_radix(sizes: &[usize], values: &[usize]) -> usize {
    sizes
        .iter()
        .zip(values)
        .fold(0, |acc, (&s, &v)| acc * s + v)
}

versions!(EngineGroupsVersions, V1, V2, V3, V4, V5);

impl Versioned<EngineGroupsVersions> for EngineGroups {
    fn build(version: &EngineGroupsVersions, path: &str) -> Self {
        match *version {
            EngineGroupsVersions::V1
            | EngineGroupsVersions::V2
            | EngineGroupsVersions::V3
            | EngineGroupsVersions::V4 => unimplemented!(),
            EngineGroupsVersions::V5 => Self {
                groups: Street::ALL.map(|street| -> Vec<Box<dyn Group>> {
                    match street {
                        Street::Preflop => {
                            vec![Box::new(PreflopExactGroup::new())]
                        }
                        Street::Flop => {
                            vec![
                                Box::new(PreflopExactGroup::new()),
                                Box::new(try_load::<FlopGroupVersions, FlopGroup>(
                                    &FlopGroupVersions::V5Flop,
                                    path,
                                )),
                            ]
                        }
                        Street::Turn => {
                            vec![
                                Box::new(try_load::<PreflopGroupVersions, PreflopGroup>(
                                    &PreflopGroupVersions::V5Turn,
                                    path,
                                )),
                                Box::new(try_load::<FlopGroupVersions, FlopGroup>(
                                    &FlopGroupVersions::V5Turn,
                                    path,
                                )),
                                Box::new(try_load::<TurnGroupVersions, TurnGroup>(
                                    &TurnGroupVersions::V5Turn,
                                    path,
                                )),
                            ]
                        }
                        Street::River => {
                            vec![
                                Box::new(try_load::<PreflopGroupVersions, PreflopGroup>(
                                    &PreflopGroupVersions::V5River,
                                    path,
                                )),
                                Box::new(try_load::<FlopGroupVersions, FlopGroup>(
                                    &FlopGroupVersions::V5River,
                                    path,
                                )),
                                Box::new(try_load::<TurnGroupVersions, TurnGroup>(
                                    &TurnGroupVersions::V5River,
                                    path,
                                )),
                                Box::new(try_load::<RiverGroupVersions, RiverGroup>(
                                    &RiverGroupVersions::V5River,
                                    path,
                                )),
                            ]
                        }
                    }
                }),
            },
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
            for street in Street::ALL {
                let hand = cards.hands[player as usize];

                let group_sizes: ArrayVec<usize, { Street::COUNT }> = self.groups[street as usize]
                    .iter()
                    .map(|g| g.size())
                    .collect();
                let groups: ArrayVec<usize, { Street::COUNT }> = Street::ALL
                    .into_iter()
                    .zip(self.groups[street as usize].iter())
                    .map(|(substreet, g)| g.map(hand, communities[substreet as usize]))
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
