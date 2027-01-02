#[derive(Debug, Clone)]
pub struct Normalizer {
    /// Per column mean
    pub mean: Vec<f32>,
    /// Per column standard deviation
    pub std: Vec<f32>,
}

impl Normalizer {
    pub fn build(items: Vec<f32>, elem_dim: usize) -> Self {
        let mut count = 0u64;
        let mut mean = vec![0f64; elem_dim];
        for row in items.chunks_exact(elem_dim) {
            if row.iter().any(|v| v.is_nan()) {
                continue;
            }
            count += 1;
            for (i, value) in row.into_iter().enumerate() {
                mean[i] += *value as f64;
            }
        }
        mean.iter_mut().for_each(|i| *i /= count as f64);

        let mut std = vec![0f64; elem_dim];
        for row in items.chunks_exact(elem_dim) {
            if row.iter().any(|v| v.is_nan()) {
                continue;
            }
            for (i, value) in row.into_iter().enumerate() {
                std[i] += (*value as f64 - mean[i]).powi(2);
            }
        }
        std.iter_mut()
            .for_each(|i| *i = (*i / (count - 1) as f64).sqrt());

        Self {
            mean: mean.into_iter().map(|e| e as f32).collect(),
            std: std.into_iter().map(|e| e as f32).collect(),
        }
    }

    pub fn apply(&self, col: usize, value: f32) -> f32 {
        if value.is_nan() {
            0.0
        } else {
            (value - self.mean[col]) / self.std[col]
        }
    }
}
