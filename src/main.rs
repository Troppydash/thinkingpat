#![cfg_attr(target_arch = "aarch64", feature(stdarch_aarch64_prefetch))]
#![feature(step_trait)]

use core::panic;
use std::str::FromStr;

use rustyline::DefaultEditor;

use crate::{
    arena::{
        simple::Arena,
        ui::{BinaryProgram, ProgramArena, SolverProgram},
    },
    bot::{
        bot::Bot,
        cfr::{Cfr, CfrSolver},
        random::Random,
    },
    game::{
        board::{Action, Board, Player, Street},
        card::{Card, CardSet},
    },
    group::equity::to_pdf,
    solver::{
        engine::Solver,
        group::{EngineGroups, EngineGroupsVersions},
        inference::InferenceSolver,
    },
    ver::try_load,
};

mod arena;
mod bits;
mod bot;
mod dist;
mod game;
mod group;
mod solver;
mod ver;

const LATEST: EngineGroupsVersions = EngineGroupsVersions::V6;

fn visualize_groups(samples: usize, path: &str) {
    let rng = &mut rand::rng();
    let engine_groups = try_load::<EngineGroupsVersions, EngineGroups>(&LATEST, path);

    // engine_groups.iter_groups(|street, substreet, group| {
    //     println!(
    //         "info street {} substreet {}",
    //         street.to_string(),
    //         substreet.to_string()
    //     );
    //     let mut table = vec![vec![]; group.size()];
    //     for _ in 0..samples {
    //         let (hand, community) = CardSet::sample2(rng, 2, substreet.visible_community());
    //         let group = group.map(hand, community);
    //         table[group].push((hand, community));
    //     }

    //     for (i, entries) in table.iter().enumerate() {
    //         println!("info group {} entries {}", i, entries.len());
    //     }

    //     for (i, entries) in table.iter().enumerate() {
    //         println!("info group {}", i);
    //         if let Some(repr) = group.repr(i) {
    //             println!("info {:?}", to_pdf(&repr));
    //         }
    //         for (hand, community) in entries {
    //             println!("info {} | {}", hand.to_string(), community.to_string());
    //         }
    //     }
    // });
}

fn cfr_solve(filename: &str, path: &str, reference: Option<(&str, &str)>, iters: usize) {
    let mut reference_program = reference.map(|(reference_binary, reference_inference_bin)| {
        let mut reference_program = BinaryProgram::new(reference_binary);
        reference_program.load(path, reference_inference_bin);
        reference_program
    });

    let groups = try_load(&LATEST, path);
    let mut solver = Solver::new(groups);
    solver.solve(filename, iters, |solver| match &mut reference_program {
        None => println!("warn skipping eval"),
        Some(reference_program) => {
            let engines: Vec<Box<dyn SolverProgram>> =
                vec![Box::new(solver), Box::new(reference_program)];
            let mut arena = ProgramArena::new(engines);
            arena.play(10000);
        }
    });
}

fn test_random(filename: &str, path: &str, iters: usize) {
    let groups = try_load(&LATEST, path);
    let solver = Solver::load(filename, groups);
    let cfr = Cfr::new(CfrSolver::Train(solver));
    let mut arena = Arena::new([Box::new(cfr), Box::new(Random)]);
    arena.play(iters);
}

fn test_equity(filename: &str, path: &str, iters: usize) {
    let groups = try_load(&LATEST, path);
    let solver = Solver::load(filename, groups);
    let cfr = Cfr::new(CfrSolver::Train(solver));
    let mut arena = Arena::new([Box::new(cfr), Box::new(bot::equity::Equity)]);
    arena.play(iters);
}

fn ui(args: Vec<String>) {
    let mut engine: Option<Cfr> = None;

    let mut process_line = |line: &String| -> bool {
        let parts: Vec<_> = line.split_whitespace().collect();
        let command = parts[0];
        let parts = &parts[1..];

        match command {
            "hi" => {
                println!("info Hello");
            }
            "quit" => {
                return true;
            }
            "group" => match parts[0] {
                "equity" => {
                    let path: &str = parts[1];
                    let samples: usize = parts[2].parse().unwrap();
                    visualize_groups(samples, path);
                }
                _ => {
                    println!("warn unknown group command {}", parts[0]);
                }
            },
            "cfr" => match parts[0] {
                "solve" => {
                    let path = parts[1];
                    let filename = parts[2];

                    let reference = if parts.len() < 4 {
                        None
                    } else {
                        let [a, b] = parts[3]
                            .split(":")
                            .collect::<Vec<&str>>()
                            .try_into()
                            .unwrap();
                        Some((a, b))
                    };

                    cfr_solve(filename, path, reference, usize::MAX);
                }
                "export" => {
                    let path = parts[1];
                    let filename = parts[2];
                    let out = parts[3];
                    InferenceSolver::write_mmap(filename, out, try_load(&LATEST, path));
                }
                _ => {
                    println!("warn unknown cfr command {}", parts[0]);
                }
            },
            "test" => match parts[0] {
                "random" => {
                    let path = parts[1];
                    let filename = parts[2];
                    let iters: usize = parts[3].parse().unwrap();

                    test_random(filename, path, iters);
                }
                "equity" => {
                    let path = parts[1];
                    let filename = parts[2];
                    let iters: usize = parts[3].parse().unwrap();

                    test_equity(filename, path, iters);
                }
                _ => {
                    panic!("");
                }
            },
            "play" => match parts[0] {
                "load" => {
                    std::mem::drop(engine.take());

                    let path = parts[1];
                    let filename = parts[2];

                    println!("info loading {} with {}", filename, path);
                    let groups = try_load(&LATEST, path);
                    let solver = InferenceSolver::load(filename, groups);
                    engine = Some(Cfr::new(CfrSolver::Inference(solver)));
                    println!("info done");
                }
                "newgame" => {}
                "go" => {
                    // format: side, street, hole card, community cards, actions

                    let (board, history) = {
                        let mut ptr = 1;

                        let side = Player::from_str(parts[ptr]).unwrap();
                        ptr += 1;

                        let street = Street::from_str(parts[ptr]).unwrap();
                        ptr += 1;

                        let hand: CardSet = parts[ptr..ptr + 2]
                            .iter()
                            .map(|&card| Card::parse_card(card))
                            .collect();
                        ptr += 2;

                        let mut community = vec![];
                        for &card in &parts[ptr..ptr + street.visible_community()] {
                            community.push(Card::parse_card(card));
                            ptr += 1;
                        }

                        let mut board = Board::new_with_public(side, hand, &community);
                        let mut actions = vec![];
                        for &action in &parts[ptr..] {
                            actions.push(Action::from_str(action).unwrap());
                        }

                        for action in actions.iter() {
                            board.play(*action);
                        }

                        assert!(board.street() == street);
                        assert!(board.stm() == side);

                        (board, actions)
                    };

                    match &mut engine {
                        None => println!("warn no engine configured"),
                        Some(engine) => {
                            let out = engine.play(&board, &history);
                            println!("info bestmove {}", out.to_string());
                        }
                    }
                }
                _ => {
                    println!("warn unknown play command {}", parts[0]);
                }
            },
            "arena" => {
                // arena path iters engine1_program:engine1_file engine2_program:engine2_file ...
                let path = parts[0];
                let iters: usize = parts[1].parse().unwrap();

                let engines: Vec<Box<dyn SolverProgram>> = parts[2..]
                    .iter()
                    .map(|&joined| {
                        let [binary, filename] =
                            joined.split(":").collect::<Vec<&str>>().try_into().unwrap();
                        let mut program = Box::new(BinaryProgram::new(binary));
                        program.load(path, filename);
                        program as Box<dyn SolverProgram>
                    })
                    .collect();

                let mut arena = ProgramArena::new(engines);
                arena.play(iters);
            }
            _ => {
                println!("warn unknown command {}", command);
            }
        }

        false
    };

    for arg in args.iter().skip(1) {
        if process_line(arg) {
            return;
        }
    }

    let mut rl = DefaultEditor::new().unwrap();
    loop {
        let line = rl.readline("");
        let line = match line {
            Err(_) => {
                break;
            }
            Ok(line) => line,
        };

        rl.add_history_entry(&line).unwrap();
        if process_line(&line) {
            break;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    ui(args);
}
