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

    pub fn query(&self, x: &[f32; BINS]) -> (u64, f32) {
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
