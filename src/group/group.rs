use crate::game::card::CardSet;

pub trait Group {
    fn map(&self, hand: CardSet, community: CardSet) -> usize;
    fn size(&self) -> usize;

    /// Representative vector for group `i`, if the group has one (exact groups don't).
    fn repr(&self, i: usize) -> Option<Vec<f32>>;

    /// For groups of the form `f(SuitIndex::new(2, community).map(hand, community))`, returns
    /// `f(index)`, so callers can compute the index once and share it across groups.
    fn from_index(&self, _index: usize) -> Option<usize> {
        None
    }
}
