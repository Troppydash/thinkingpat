use crate::{
    bot::bot::Bot,
    game::board::{Action, Board},
};

pub struct Human;

impl Bot for Human {
    fn name(&self) -> String {
        "human".to_string()
    }

    fn newgame(&mut self) {}

    fn play(&mut self, board: &Board, history: &[Action]) -> Action {
        println!("info human board\n{}", board.info());
        println!("info last {}", history.iter().map(Action::to_string).collect::<Vec<String>>().join(" "));

        loop {
            let mut input = String::new();
            std::io::stdin().read_line(&mut input).unwrap();

            input = input.trim().to_ascii_lowercase();

            for action in board.get_actions() {
                if action.to_string() == input {
                    return action;
                }
            }

            println!("warn human invalid action {}", input);
        }
    }
}
