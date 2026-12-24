use burn::{
    config::Config,
    module::Module,
    tensor::{Device, Distribution, Tensor, debug_assert_shape},
};

/// Sample M random directions of dimentionality d, as a [M, d] tensor.
fn random_directions(d: usize, m: usize, device: &Device) -> Tensor<2> {
    let distribution = Distribution::Normal(0.0, 1.0); // A uniform distribution wouldn't be uniform projected on a circle
    let tensor = Tensor::<2>::random([m, d], distribution, device);

    let lengths = tensor.clone().square().sum_dim(1).sqrt();
    tensor.div(lengths)
}

/// Project a batch of latent-embeddings z with shape [B, d] along M normalized directions : [M, d].
/// Returns a [B, M] tensor.
fn project(z: Tensor<2>, directions: Tensor<2>) -> Tensor<2> {
    z.matmul(directions.t())
}

#[derive(Config, Debug)]
pub struct SIGRegConfig {
    #[config(default = 192)]
    pub embedding_size: usize,
    /// Number of random directions to project embeddings on.
    #[config(default = 1024)]
    pub num_proj: usize,
    /// Number of integration points.
    #[config(default = 17)]
    pub num_sample_points: usize,
}

/// Simplified SIGReg loss implementation
#[derive(Module, Debug)]
pub struct SIGReg {
    embedding_size: usize,
    num_proj: usize,
    /// Integration points
    t: Tensor<1>,
    /// Integration weights
    weights: Tensor<1>,
}

impl SIGRegConfig {
    /// Create a module on the given device.
    pub fn init(&self, device: &Device) -> SIGReg {
        const T_START: f32 = 0.0;
        const T_END: f32 = 3.0;

        let mut t = Vec::<f32>::with_capacity(self.num_sample_points);
        for i in 0..self.num_sample_points {
            let frac = i as f32 / (self.num_sample_points - 1) as f32;
            t.push(T_START + (T_END - T_START) * frac);
        }
        let t = Tensor::from_floats(t.as_slice(), device);

        let dt = (T_END - T_START) / (self.num_sample_points - 1) as f32;
        let window = (t.clone().square().neg() / 2.0).exp();
        let weights = Tensor::full([self.num_sample_points], dt * 2.0, device)
            .slice_fill([0], dt)
            .slice_fill([-1], dt)
            * window;

        SIGReg {
            embedding_size: self.embedding_size,
            num_proj: self.num_proj,
            t,
            weights,
        }
    }
}

impl SIGReg {
    /// # Shapes
    ///
    /// - emb: `[batch_size, num_timesteps, embedding_size]`
    ///
    /// # Returns
    ///
    /// SIGReg loss of shape `[1]`.
    pub fn forward(&self, emb: Tensor<3>) -> Tensor<1> {
        debug_assert_shape!(emb, [_, _, self.embedding_size]);

        let directions = random_directions(self.embedding_size, self.num_proj, &self.t.device());

        let losses = emb
            .iter_dim(1) // Iterate over the same timestep index for each batch
            .map(|timesteps| self.inner(timesteps.squeeze_dim(1), directions.clone()))
            .collect::<Vec<_>>();

        Tensor::<1>::cat(losses, 0).mean()
    }

    /// Simple timestep agnostic implementation
    ///
    /// # Shapes
    ///
    /// - z: [batch_size, embedding_size]
    /// - projections: [nom_proj, embedding_size]
    /// - t: [T]
    fn inner(&self, z: Tensor<2>, directions: Tensor<2>) -> Tensor<1> {
        let [batch_size, _] = z.dims();

        // 1. Project latent-embeddings along the randomly sampled directions
        let h = project(z, directions); // [B, M]

        // 2. Compute empirical cos and sin means of h*t
        let t_3 = self.t.clone().unsqueeze::<3>(); // [1, 1, T]
        let h = h.unsqueeze_dim::<3>(-1); // [B, M, 1]

        let ht = h.matmul(t_3); // [B, M, T]
        let cos_mean = ht.clone().cos().mean_dim(0).squeeze_dim::<2>(0); // [M, T]
        let sin_mean = ht.sin().mean_dim(0).squeeze_dim::<2>(0); // [M, T]

        // 3. Compute epps-pulley test
        let t_2 = self.t.clone().unsqueeze::<2>(); // [1, T]

        let epps_pulley =
            (cos_mean - (-t_2.square() / 2.0).exp()).square() + (sin_mean - 0.0).square(); // [M, T]

        // 4. Compute integral
        let weights = self.weights.clone().unsqueeze::<2>(); // [1, T]
        let direction_score = (epps_pulley * weights).sum_dim(1); // [M]

        direction_score.mean() * batch_size as f32 // [1]
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Device, Distribution, assert_shape},
    };

    use super::{SIGRegConfig, project, random_directions};

    #[test]
    fn random_directions_are_normalized() {
        let device = Device::default();

        let directions = random_directions(192, 1024, &device);

        assert_shape!(directions, [1024, 192]);

        for d in directions.iter_dim(0) {
            let length = d.square().sum().sqrt().try_into_scalar::<f32>().unwrap();

            assert!(
                (length - 1.0).abs() < 0.00001,
                "Direction length should be approx equal to 1.0"
            );
        }
    }

    #[test]
    fn project_simple() {
        let device = Device::default();

        let z = Tensor::<2>::from_floats(
            [[-2.0, 2.0], [-1.0, 1.0], [1.0, -1.0], [2.0, -2.0]],
            &device,
        );
        let directions = Tensor::<2>::from_floats([[1, 1]], &device);

        let proj = project(z, directions);
        assert_shape!(proj, [4, 1]);

        let proj = proj.reshape([4]).try_into_vec_as::<f32>().unwrap();
        assert_eq!(proj, vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn project_asymetric() {
        let device = Device::default();

        let z =
            Tensor::<2>::from_floats([[-2.0, 2.0], [-1.0, 1.0], [1.0, 2.0], [2.0, 3.0]], &device);
        let directions = Tensor::<2>::from_floats([[1, 0], [1, 1]], &device);

        let proj = project(z, directions);
        assert_shape!(proj, [4, 2]);

        let proj = proj.reshape([8]).try_into_vec_as::<f32>().unwrap();
        assert_eq!(proj, vec![-2.0, 0.0, -1.0, 0.0, 1.0, 3.0, 2.0, 5.0]);
    }

    #[test]
    fn weight_init() {
        let device = Device::default();

        let sigreg = SIGRegConfig::new().with_embedding_size(192).init(&device);
        let sum = sigreg.weights.sum().try_into_scalar::<f32>().unwrap();

        let sum = (sum * 100.0).round() / 100.0;

        assert_eq!(sum, 2.50);
    }

    #[test]
    fn find_cheater() {
        let device = Device::default();

        let d = 2;
        let b = 1000;
        let m = 256;

        let sigreg = SIGRegConfig::new().with_embedding_size(m).init(&device);
        let directions = random_directions(d, m, &device);

        // Cheater reuses embeddings from previous episode
        let cheater_z1 = Tensor::<2>::random([b, d / 2], Distribution::Normal(0.0, 1.0), &device);
        let cheater_z2 = (cheater_z1.clone().square() - 1.0) / 2.0f32.sqrt();
        let cheater_z = Tensor::cat(vec![cheater_z1, cheater_z2], 1);

        let normal_z1 = Tensor::<2>::random([b, d / 2], Distribution::Normal(0.0, 1.0), &device);
        let normal_z2 = Tensor::<2>::random([b, d / 2], Distribution::Normal(0.0, 1.0), &device);
        let normal_z = Tensor::cat(vec![normal_z1, normal_z2], 1);

        let cheater_loss = sigreg
            .inner(cheater_z, directions.clone())
            .try_into_scalar::<f32>()
            .unwrap();
        let uniform_loss = sigreg
            .inner(normal_z, directions)
            .try_into_scalar::<f32>()
            .unwrap();

        assert!(
            cheater_loss > uniform_loss * 20.0,
            "Cheater was not caught (cl: {}, ul: {})",
            cheater_loss,
            uniform_loss
        );
    }

    #[test]
    fn batch_size_has_no_impact() {
        let device = Device::default();

        let sigreg = SIGRegConfig::new().with_embedding_size(192).init(&device);

        let small_batch =
            Tensor::<3>::random([128, 1, 192], Distribution::Normal(0.0, 1.0), &device);
        let big_batch =
            Tensor::<3>::random([1024, 1, 192], Distribution::Normal(0.0, 1.0), &device);

        let small_batch_score = sigreg
            .forward(small_batch)
            .try_into_scalar::<f32>()
            .unwrap();
        let big_batch_score = sigreg.forward(big_batch).try_into_scalar::<f32>().unwrap();

        assert_eq!(small_batch_score.round(), 1.0);
        assert_eq!(big_batch_score.round(), 1.0);
    }
}
