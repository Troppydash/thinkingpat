use crate::game::card::CardSet;

pub trait Group {
    fn map(&self, hand: CardSet, community: CardSet) -> usize;
    fn size(&self) -> usize;

    /// Representative vector for group `i`, if the group has one (exact groups don't).
    fn repr(&self, i: usize) -> Option<Vec<f32>>;
}
