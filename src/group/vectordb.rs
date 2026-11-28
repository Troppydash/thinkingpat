pub struct Linear<const BINS: usize> {
    data: Vec<(u64, [f32; BINS])>,
}

impl<const BINS: usize> Linear<BINS> {
    pub fn new() -> Self {
        Self { data: vec![] }
    }

    pub fn reserve(&mut self, size: usize) {
        self.data.reserve_exact(size);
    }

    pub fn store(&mut self, key: u64, x: &[f32; BINS]) {
        self.data.push((key, x.clone()));
    }

    pub fn query(&self, x: &[f32]) -> (u64, f32) {
        let mut best_distance = f32::MAX;
        let mut best = 0;

        for (key, data) in self.data.iter() {
            let distance: f32 = x.iter().zip(data).map(|(a, b)| (a - b).abs()).sum();
            if distance < best_distance {
                best_distance = distance;
                best = *key;
            }
        }

        (best, best_distance)
    }

    pub fn reset(&mut self) {
        self.data.clear();
    }
}

pub struct Bsearch {
    data: Vec<(u64, f32)>,
}

impl Bsearch {
    pub fn new() -> Self {
        Self { data: vec![] }
    }

    pub fn reserve(&mut self, size: usize) {
        self.data.reserve_exact(size);
    }

    pub fn store(&mut self, key: u64, x: f32) {
        self.data.push((key, x.clone()));
        self.data.sort_by(|a, b| a.1.total_cmp(&b.1));
    }

    pub fn query(&self, x: f32) -> (u64, f32) {
        assert!(!self.data.is_empty());

        match self.data.binary_search_by(|a| a.1.total_cmp(&x)) {
            Ok(index) => (self.data[index].0, 0.0),
            Err(insertion_index) => {
                if insertion_index == 0 {
                    (self.data[0].0, self.data[0].1 - x)
                } else if insertion_index == self.data.len() {
                    (self.data.last().unwrap().0, x - self.data.last().unwrap().1)
                } else {
                    let d0 = (x - self.data[insertion_index - 1].1).abs();
                    let d1 = (x - self.data[insertion_index].1).abs();
                    if d0 < d1 {
                        (self.data[insertion_index - 1].0, d0)
                    } else {
                        (self.data[insertion_index].0, d1)
                    }
                }
            }
        }
    }

    pub fn reset(&mut self) {
        self.data.clear();
    }
}
