use crate::game::board::{Action, Board};

pub trait Bot {
    fn name(&self) -> String;
    fn newgame(&mut self);
    fn play(&mut self, board: &Board, history: &[Action]) -> Action;
}
