use rand::{
    Rng, RngExt,
    distr::{Distribution, weighted::WeightedIndex},
    seq::SliceRandom,
};
use serde::{Deserialize, Serialize};

use crate::{
    dist::{sample, texture},
    game::{board::Street, card::CardSet},
    group::{group::Group, index::SuitIndex, vectordb::Linear},
    ver::{Versioned, try_load},
    versions,
};

pub fn to_cdf(pdf: &[f32]) -> Vec<f32> {
    let mut cumul = 0.0;
    let mut out = vec![0.0; pdf.len()];
    for (i, x) in pdf.iter().enumerate() {
        cumul += x;
        out[i] = cumul;
    }

    out
}

pub fn to_pdf(cdf: &[f32]) -> Vec<f32> {
    let mut delta = vec![0.0; cdf.len()];
    for (i, x) in cdf.iter().enumerate() {
        let prev = if i == 0 { 0.0 } else { cdf[i - 1] };
        delta[i] = x - prev;
    }

    delta
}

const EMEANS_EPOCHS: usize = 30;
const EMEANS_EPS: f32 = 1e-4;

/// e-means (https://e-means.github.io/) for L1 minimization (k-median)
///
/// Main difference is e-means keeps EMA per centroid using c = S / N, while we use
/// weiszfeld weighted sums:
/// wi = 1 / max(|xi - c|, eps), S <- (1-a) S + a sum(wi xi), N <- (1-a) N + a sum(wi).
///
/// Note that weiszfeld's fixed point is the median: c = sum(wi xi) / sum(wi)
fn emeans<const BINS: usize>(
    samples: usize,
    num_centroids: usize,
    street: Street,
    rng: &mut impl Rng,
    get_equity: impl Fn(CardSet, CardSet) -> [f32; BINS],
) -> Vec<[f32; BINS]> {
    println!(
        "info emeans street {} samples {} centroids {} bins {} estimated memory {}KB",
        street.to_string(),
        samples,
        num_centroids,
        BINS,
        3 * BINS * size_of::<f32>() * num_centroids / 1024
    );

    // sample points
    let mut points: Vec<[f32; BINS]> = vec![];
    points.reserve_exact(samples);
    for _i in 0..samples {
        let (hand, community) = CardSet::sample2(rng, 2, street.visible_community());
        let equity = to_cdf(&get_equity(hand, community)).try_into().unwrap();
        points.push(equity);
    }

    // dedup
    // points.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // points.dedup();
    let n = points.len();
    let k = num_centroids;
    assert!(n >= k);

    // hyperparameters from the e-means scaling laws
    let epochs = EMEANS_EPOCHS;
    let (kf, nf, tf) = (k as f64, n as f64, epochs as f64);
    let batch = (0.035 * kf.powf(0.13) * nf.powf(0.88) * tf.powf(0.81) / 2.0) as usize;
    let batch = batch.clamp(n.min(256), n);
    let alpha0 =
        (0.824 * kf.powf(-0.46) * (batch as f64).powf(0.90) * nf.powf(-0.45) * tf.powf(-0.11))
            .min(1.0);
    let batches_per_epoch = n.div_ceil(batch);
    let total_steps = epochs * batches_per_epoch;
    println!(
        "info emeans n {} batch {} alpha0 {:.4} epochs {} steps {}",
        n, batch, alpha0, epochs, total_steps
    );

    let mut centroids: Vec<[f32; BINS]> = rand::seq::index::sample(rng, n, k)
        .into_iter()
        .map(|i| points[i].clone())
        .collect();

    // ema state, (S, N)
    let mut sums: Vec<[f32; BINS]> = vec![[0.0; BINS]; k];
    let mut weights: Vec<[f32; BINS]> = vec![[0.0; BINS]; k];

    // per-batch accumulators
    let mut batch_sums: Vec<[f32; BINS]> = vec![[0.0; BINS]; k];
    let mut batch_weights: Vec<[f32; BINS]> = vec![[0.0; BINS]; k];
    let mut batch_touched: Vec<bool> = vec![false; k];

    let mut order: Vec<usize> = (0..n).collect();
    let mut db: Linear<BINS> = Linear::new();
    let mut step = 0;

    for epoch in 0..epochs {
        order.shuffle(rng);

        let mut epoch_counts = vec![0usize; k];
        let mut epoch_cost = 0.0f64;

        // minibatching
        for chunk in order.chunks(batch) {
            // cosine decay alpha0 -> 0.1 alpha0
            let progress = step as f64 / (total_steps.max(2) - 1) as f64;
            let alpha =
                alpha0 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));
            let alpha = alpha as f32;
            step += 1;

            db.reset();
            db.reserve(k);
            for (i, centroid) in centroids.iter().enumerate() {
                db.store(i as u64, centroid);
            }

            for j in 0..k {
                if batch_touched[j] {
                    batch_sums[j].fill(0.0);
                    batch_weights[j].fill(0.0);
                    batch_touched[j] = false;
                }
            }

            // aggregate batch S, N
            for &p in chunk {
                let point = &points[p];
                let (c, distance) = db.query(point);
                let c = c as usize;
                epoch_counts[c] += 1;
                epoch_cost += distance.abs() as f64;
                batch_touched[c] = true;

                let centroid = &centroids[c];
                let (bs, bw) = (&mut batch_sums[c], &mut batch_weights[c]);
                for d in 0..BINS {
                    let w = 1.0 / (point[d] - centroid[d]).abs().max(EMEANS_EPS);
                    bs[d] += w * point[d];
                    bw[d] += w;
                }
            }

            // ema update. untouched clusters decay S and N equally, so c is unchanged
            // and we can skip them.
            for j in 0..k {
                if !batch_touched[j] {
                    continue;
                }

                let (s, w, c) = (&mut sums[j], &mut weights[j], &mut centroids[j]);
                for d in 0..BINS {
                    s[d] = (1.0 - alpha) * s[d] + alpha * batch_sums[j][d];
                    w[d] = (1.0 - alpha) * w[d] + alpha * batch_weights[j][d];
                    if w[d] > 0.0 {
                        c[d] = s[d] / w[d];
                    }
                }
            }
        }

        println!(
            "info emeans epoch {} within_cluster_l1 {} (during epoch)",
            epoch, epoch_cost as f32
        );

        // dead cluster revival: split an active cluster chosen proportional to size
        let parents = WeightedIndex::new(&epoch_counts).unwrap();
        let mut revived = 0;
        for dead in 0..k {
            if epoch_counts[dead] > 0 {
                continue;
            }

            let parent = parents.sample(rng);

            let mut child = centroids[parent].clone();
            for d in 0..BINS {
                child[d] += rng.random_range(-1e-3..1e-3);
            }

            centroids[dead] = child;
            sums[dead].fill(0.0);
            weights[dead].fill(0.0);
            revived += 1;
        }

        if revived > 0 {
            println!(
                "info emeans epoch {} revived {} dead clusters",
                epoch, revived
            );
        }
    }

    // exact median of each cluster
    db.reset();
    db.reserve(k);
    for (i, centroid) in centroids.iter().enumerate() {
        db.store(i as u64, centroid);
    }

    let mut members: Vec<Vec<usize>> = vec![vec![]; k];
    for (i, point) in points.iter().enumerate() {
        let (c, _distance) = db.query(point);
        members[c as usize].push(i);
    }

    let mut dead = 0;
    for (j, close_points) in members.iter().enumerate() {
        if close_points.is_empty() {
            dead += 1;
            continue;
        }

        // this is just to prevent allocating
        let mut values: Vec<f32> = Vec::with_capacity(close_points.len());
        for d in 0..BINS {
            values.clear();
            values.extend(close_points.iter().map(|&p| points[p][d]));

            let middle = values.len() / 2;
            values.select_nth_unstable_by(middle, f32::total_cmp);

            centroids[j][d] = values[middle];
        }
    }

    db.reset();
    db.reserve(k);
    for (i, centroid) in centroids.iter().enumerate() {
        db.store(i as u64, centroid);
    }

    let mut cost = 0.0f64;
    for point in points.iter() {
        let (_c, distance) = db.query(point);
        cost += distance.abs() as f64;
    }
    println!(
        "info emeans final within_cluster_l1 {} dead {}",
        cost as f32, dead
    );

    centroids
}

pub struct PreflopExactGroup {
    index: SuitIndex,
}

impl PreflopExactGroup {
    pub fn new() -> Self {
        Self {
            index: SuitIndex::new(2, 0),
        }
    }
}

impl Group for PreflopExactGroup {
    fn map(&self, hand: CardSet, community: CardSet) -> usize {
        self.index.map(hand, community)
    }

    fn size(&self) -> usize {
        self.index.size()
    }

    fn repr(&self, _i: usize) -> Option<Vec<f32>> {
        None
    }
}

pub struct UnitGroup;

impl Group for UnitGroup {
    fn map(&self, _hand: CardSet, _community: CardSet) -> usize {
        0
    }

    fn size(&self) -> usize {
        1
    }

    fn repr(&self, _i: usize) -> Option<Vec<f32>> {
        None
    }
}

pub struct PreflopGroup {
    cards_to_groups: Vec<u16>,
    equity: sample::Preflop,
    index: SuitIndex,
}

versions!(
    PreflopGroupVersions,
    V1,
    V2,
    V3,
    V4,
    Elbow,
    V5Turn,
    V5River,
    V6Flop
);

impl Versioned<PreflopGroupVersions> for PreflopGroup {
    fn build(version: &PreflopGroupVersions, path: &str) -> Self {
        let samples = 10000;
        match version {
            PreflopGroupVersions::V1
            | PreflopGroupVersions::V2
            | PreflopGroupVersions::V3
            | PreflopGroupVersions::V4
            | PreflopGroupVersions::V5Turn
            | PreflopGroupVersions::V5River
            | PreflopGroupVersions::Elbow => unimplemented!(),
            PreflopGroupVersions::V6Flop => {
                let groups = 50;

                let equity = try_load(&sample::SamplePreflopVersions::V2, path);
                let index = SuitIndex::new(2, 0);
                const BINS: usize = sample::BINS;

                let centroids = emeans(
                    1_000_000,
                    groups,
                    Street::Preflop,
                    &mut rand::rng(),
                    |hand, _community| equity.equity(hand, &index),
                );

                let db: Linear<BINS> = Linear::new();
                db.reset();
                db.reserve(centroids.len());
                for (i, centroid) in centroids.iter().enumerate() {
                    db.store(i as u64, centroid);
                }

                let mut cards_to_groups = vec![0; index.size()];
                // TODO: loop through all 

                Self {}
            }
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let data = EquityData {
            centroids: self.centroids.clone(),
        };
        postcard::to_allocvec(&data).unwrap()
    }

    fn from_bytes(version: &PreflopGroupVersions, path: &str, bytes: &[u8]) -> Self {
        let data: EquityData = postcard::from_bytes(bytes).unwrap();
        let equity: sample::Preflop = try_load(&sample::SamplePreflopVersions::V1, path);
        let index = SuitIndex::new(2, 0);

        match *version {
            PreflopGroupVersions::V1 | PreflopGroupVersions::V2 => Self {
                db: make_db(&data.centroids, sample::BINS),
                centroids: data.centroids,
                equity,
                index,
            },
            PreflopGroupVersions::V3
            | PreflopGroupVersions::V4
            | PreflopGroupVersions::V5Turn
            | PreflopGroupVersions::V5River => Self {
                db: make_linear_db(&data.centroids),
                centroids: data.centroids,
                equity,
                index,
            },
            PreflopGroupVersions::Elbow => {
                unimplemented!()
            }
        }
    }

    fn should_cache(version: &PreflopGroupVersions) -> bool {
        match *version {
            PreflopGroupVersions::V1
            | PreflopGroupVersions::V2
            | PreflopGroupVersions::V3
            | PreflopGroupVersions::V4
            | PreflopGroupVersions::V5Turn
            | PreflopGroupVersions::V5River => true,
            PreflopGroupVersions::Elbow => false,
        }
    }
}

impl Group for PreflopGroup {
    fn map(&self, hand: CardSet, _community: CardSet) -> usize {
        let equity = to_cdf(&self.equity.equity(hand, &self.index));
        let (i, _distance) = self.db.query(&equity);
        i as usize
    }

    fn size(&self) -> usize {
        self.centroids.len()
    }

    fn repr(&self, i: usize) -> Option<Vec<f32>> {
        Some(self.centroids[i].clone())
    }
}

pub struct FlopGroup {
    db: Box<dyn Vectordb>,
    centroids: Vec<EquityVector>,
    equity: texture::Flop,
    index: SuitIndex,
}

versions!(
    FlopGroupVersions,
    V1,
    V2,
    V3,
    V4,
    Elbow,
    V5Flop,
    V5Turn,
    V5River
);

impl Versioned<FlopGroupVersions> for FlopGroup {
    fn build(version: &FlopGroupVersions, path: &str) -> Self {
        let make_u = |samples, num_centroids| {
            let rng = &mut rand::rng();
            let equity: texture::Flop = try_load(&texture::TextureFlopVersions::V1, path);
            let index = SuitIndex::new(2, 3);

            let centroids = emeans(
                samples,
                num_centroids,
                texture::BINS,
                Street::Flop,
                rng,
                |hand, community| equity.equity(hand, community, &index).to_vec(),
            );

            Self {
                db: make_db(&centroids, texture::BINS),
                centroids,
                equity,
                index,
            }
        };

        let make_linear = |samples, num_centroids| {
            let rng = &mut rand::rng();
            let equity: texture::Flop = try_load(&texture::TextureFlopVersions::V1, path);
            let index = SuitIndex::new(2, 3);

            let centroids = emeans(
                samples,
                num_centroids,
                texture::BINS,
                Street::Flop,
                rng,
                |hand, community| equity.equity(hand, community, &index).to_vec(),
            );

            Self {
                db: make_linear_db(&centroids),
                centroids,
                equity,
                index,
            }
        };

        let samples = 10000;
        match version {
            FlopGroupVersions::V1 => make_u(samples, 10),
            FlopGroupVersions::V2 => make_u(samples, 30),
            FlopGroupVersions::V3 => make_linear(samples, 30),
            FlopGroupVersions::V4 => make_linear(samples, 200),
            FlopGroupVersions::V5Flop => make_linear(1_000_000, 600),
            FlopGroupVersions::V5Turn => make_linear(samples, 20),
            FlopGroupVersions::V5River => make_linear(samples, 10),
            FlopGroupVersions::Elbow => {
                let rng = &mut rand::rng();
                let equity: texture::Flop = try_load(&texture::TextureFlopVersions::V1, path);
                let index = SuitIndex::new(2, 3);

                for groups in [1, 2, 4, 8, 16, 32, 64, 128] {
                    println!("info flop elbow {}", groups);
                    _ = kmeans(
                        10000,
                        groups,
                        texture::BINS,
                        Street::Flop,
                        rng,
                        |hand, community| equity.equity(hand, community, &index).to_vec(),
                    );
                }

                let groups = 1;
                let centroids = kmeans(
                    10000,
                    groups,
                    texture::BINS,
                    Street::Flop,
                    rng,
                    |hand, community| equity.equity(hand, community, &index).to_vec(),
                );

                Self {
                    db: make_db(&centroids, texture::BINS),
                    centroids,
                    equity,
                    index,
                }
            }
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let data = EquityData {
            centroids: self.centroids.clone(),
        };
        postcard::to_allocvec(&data).unwrap()
    }

    fn from_bytes(version: &FlopGroupVersions, path: &str, bytes: &[u8]) -> Self {
        let data: EquityData = postcard::from_bytes(bytes).unwrap();
        let equity: texture::Flop = try_load(&texture::TextureFlopVersions::V1, path);
        let index = SuitIndex::new(2, 3);

        match *version {
            FlopGroupVersions::V1 | FlopGroupVersions::V2 => Self {
                db: make_db(&data.centroids, texture::BINS),
                centroids: data.centroids,
                equity,
                index,
            },
            FlopGroupVersions::V3
            | FlopGroupVersions::V4
            | FlopGroupVersions::V5Flop
            | FlopGroupVersions::V5Turn
            | FlopGroupVersions::V5River => Self {
                db: make_linear_db(&data.centroids),
                centroids: data.centroids,
                equity,
                index,
            },
            FlopGroupVersions::Elbow => unimplemented!(),
        }
    }

    fn should_cache(version: &FlopGroupVersions) -> bool {
        match *version {
            FlopGroupVersions::V1
            | FlopGroupVersions::V2
            | FlopGroupVersions::V3
            | FlopGroupVersions::V4
            | FlopGroupVersions::V5Flop
            | FlopGroupVersions::V5Turn
            | FlopGroupVersions::V5River => true,
            FlopGroupVersions::Elbow => false,
        }
    }
}

impl Group for FlopGroup {
    fn map(&self, hand: CardSet, community: CardSet) -> usize {
        let equity = to_cdf(&self.equity.equity(hand, community, &self.index));
        let (i, _distance) = self.db.query(&equity);
        i as usize
    }

    fn size(&self) -> usize {
        self.centroids.len()
    }

    fn repr(&self, i: usize) -> Option<Vec<f32>> {
        Some(self.centroids[i].clone())
    }
}

pub struct TurnGroup {
    db: Box<dyn Vectordb>,
    centroids: Vec<EquityVector>,
    equity: texture::Turn,
    index: SuitIndex,
}

versions!(TurnGroupVersions, V1, V2, V3, V4, Elbow, V5Turn, V5River);

impl Versioned<TurnGroupVersions> for TurnGroup {
    fn build(version: &TurnGroupVersions, path: &str) -> Self {
        let make_u = |samples, num_centroids| {
            let rng = &mut rand::rng();
            let equity: texture::Turn = try_load(&texture::TextureTurnVersions::V1, path);
            let index = SuitIndex::new(2, 4);

            let centroids = emeans(
                samples,
                num_centroids,
                texture::BINS,
                Street::Turn,
                rng,
                |hand, community| equity.equity(hand, community, &index).to_vec(),
            );

            Self {
                db: make_db(&centroids, texture::BINS),
                centroids,
                equity,
                index,
            }
        };

        let make_linear = |samples, num_centroids| {
            let rng = &mut rand::rng();
            let equity: texture::Turn = try_load(&texture::TextureTurnVersions::V1, path);
            let index = SuitIndex::new(2, 4);

            let centroids = emeans(
                samples,
                num_centroids,
                texture::BINS,
                Street::Turn,
                rng,
                |hand, community| equity.equity(hand, community, &index).to_vec(),
            );

            Self {
                db: make_linear_db(&centroids),
                centroids,
                equity,
                index,
            }
        };

        let samples = 10000;
        match version {
            TurnGroupVersions::V1 => make_u(samples, 8),
            TurnGroupVersions::V2 => make_u(samples, 30),
            TurnGroupVersions::V3 => make_linear(samples, 30),
            TurnGroupVersions::V4 => make_linear(samples, 200),
            TurnGroupVersions::V5Turn => make_linear(1_000_000, 600),
            TurnGroupVersions::V5River => make_linear(1_000_000, 20),
            TurnGroupVersions::Elbow => {
                let rng = &mut rand::rng();
                let equity: texture::Turn = try_load(&texture::TextureTurnVersions::V1, path);
                let index = SuitIndex::new(2, 4);

                for groups in [1, 2, 4, 8, 16, 32, 64, 128] {
                    println!("info turn elbow {}", groups);
                    _ = kmeans(
                        10000,
                        groups,
                        texture::BINS,
                        Street::Turn,
                        rng,
                        |hand, community| equity.equity(hand, community, &index).to_vec(),
                    );
                }

                let groups = 1;
                let centroids = kmeans(
                    10000,
                    groups,
                    texture::BINS,
                    Street::Turn,
                    rng,
                    |hand, community| equity.equity(hand, community, &index).to_vec(),
                );

                Self {
                    db: make_db(&centroids, texture::BINS),
                    centroids,
                    equity,
                    index,
                }
            }
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let data = EquityData {
            centroids: self.centroids.clone(),
        };
        postcard::to_allocvec(&data).unwrap()
    }

    fn from_bytes(version: &TurnGroupVersions, path: &str, bytes: &[u8]) -> Self {
        let data: EquityData = postcard::from_bytes(bytes).unwrap();
        let equity: texture::Turn = try_load(&texture::TextureTurnVersions::V1, path);
        let index = SuitIndex::new(2, 4);

        match *version {
            TurnGroupVersions::V1 | TurnGroupVersions::V2 => Self {
                db: make_db(&data.centroids, texture::BINS),
                centroids: data.centroids,
                equity,
                index,
            },
            TurnGroupVersions::V3
            | TurnGroupVersions::V4
            | TurnGroupVersions::V5Turn
            | TurnGroupVersions::V5River => Self {
                db: make_linear_db(&data.centroids),
                centroids: data.centroids,
                equity,
                index,
            },
            TurnGroupVersions::Elbow => unimplemented!(),
        }
    }

    fn should_cache(version: &TurnGroupVersions) -> bool {
        match *version {
            TurnGroupVersions::V1
            | TurnGroupVersions::V2
            | TurnGroupVersions::V3
            | TurnGroupVersions::V4
            | TurnGroupVersions::V5Turn
            | TurnGroupVersions::V5River => true,
            TurnGroupVersions::Elbow => false,
        }
    }
}

impl Group for TurnGroup {
    fn map(&self, hand: CardSet, community: CardSet) -> usize {
        let equity = to_cdf(&self.equity.equity(hand, community, &self.index));
        let (i, _distance) = self.db.query(&equity);
        i as usize
    }

    fn size(&self) -> usize {
        self.centroids.len()
    }

    fn repr(&self, i: usize) -> Option<Vec<f32>> {
        Some(self.centroids[i].clone())
    }
}

// TODO: consider better textures (distribution like)
pub struct RiverGroup {
    db: Box<dyn Vectordb>,
    centroids: Vec<EquityVector>,
    equity: texture::River,
    index: SuitIndex,
}

versions!(RiverGroupVersions, V1, V2, V3, V4, Elbow, V5River);

impl Versioned<RiverGroupVersions> for RiverGroup {
    fn build(version: &RiverGroupVersions, path: &str) -> Self {
        let make_u = |samples, num_centroids| {
            let rng = &mut rand::rng();
            let equity: texture::River = try_load(&texture::TextureRiverVersions::V1, path);
            let index = SuitIndex::new(2, 5);

            let centroids = emeans(
                samples,
                num_centroids,
                1,
                Street::River,
                rng,
                |hand, community| vec![equity.equity(hand, community, &index)],
            );

            Self {
                db: make_db(&centroids, 1),
                centroids,
                equity,
                index,
            }
        };

        let make_linear = |samples, num_centroids| {
            let rng = &mut rand::rng();
            let equity: texture::River = try_load(&texture::TextureRiverVersions::V1, path);
            let index = SuitIndex::new(2, 5);

            let centroids = emeans(
                samples,
                num_centroids,
                1,
                Street::River,
                rng,
                |hand, community| vec![equity.equity(hand, community, &index)],
            );

            Self {
                db: make_linear_db(&centroids),
                centroids,
                equity,
                index,
            }
        };

        let samples = 10000;
        match *version {
            RiverGroupVersions::V1 => make_u(samples, 8),
            RiverGroupVersions::V2 => make_u(samples, 10),
            RiverGroupVersions::V3 => make_linear(samples, 10),
            RiverGroupVersions::V4 => make_linear(samples, 100),
            RiverGroupVersions::V5River => make_linear(1_000_000, 200),
            RiverGroupVersions::Elbow => {
                let rng = &mut rand::rng();
                let equity: texture::River = try_load(&texture::TextureRiverVersions::V1, path);
                let index = SuitIndex::new(2, 5);

                for groups in [1, 2, 4, 8, 16, 32, 64, 128] {
                    println!("info river elbow {}", groups);
                    _ = kmeans(10000, groups, 1, Street::River, rng, |hand, community| {
                        vec![equity.equity(hand, community, &index)]
                    });
                }

                let groups = 1;
                let centroids = kmeans(10000, groups, 1, Street::River, rng, |hand, community| {
                    vec![equity.equity(hand, community, &index)]
                });

                Self {
                    db: make_db(&centroids, 1),
                    centroids,
                    equity,
                    index,
                }
            }
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let data = EquityData {
            centroids: self.centroids.clone(),
        };
        postcard::to_allocvec(&data).unwrap()
    }

    fn from_bytes(version: &RiverGroupVersions, path: &str, bytes: &[u8]) -> Self {
        let data: EquityData = postcard::from_bytes(bytes).unwrap();
        let equity: texture::River = try_load(&texture::TextureRiverVersions::V1, path);
        let index = SuitIndex::new(2, 5);

        match *version {
            RiverGroupVersions::V1 | RiverGroupVersions::V2 => Self {
                db: make_db(&data.centroids, 1),
                centroids: data.centroids,
                equity,
                index,
            },
            RiverGroupVersions::V3 | RiverGroupVersions::V4 | RiverGroupVersions::V5River => Self {
                db: make_linear_db(&data.centroids),
                centroids: data.centroids,
                equity,
                index,
            },
            RiverGroupVersions::Elbow => unimplemented!(),
        }
    }

    fn should_cache(version: &RiverGroupVersions) -> bool {
        match *version {
            RiverGroupVersions::V1
            | RiverGroupVersions::V2
            | RiverGroupVersions::V3
            | RiverGroupVersions::V4
            | RiverGroupVersions::V5River => true,
            RiverGroupVersions::Elbow => false,
        }
    }
}

impl Group for RiverGroup {
    fn map(&self, hand: CardSet, community: CardSet) -> usize {
        let equity = vec![self.equity.equity(hand, community, &self.index)];
        let (i, _distance) = self.db.query(&equity);
        i as usize
    }

    fn size(&self) -> usize {
        self.centroids.len()
    }

    fn repr(&self, i: usize) -> Option<Vec<f32>> {
        Some(self.centroids[i].clone())
    }
}
