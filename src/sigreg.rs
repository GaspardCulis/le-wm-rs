use burn::tensor::{Device, Distribution, Tensor};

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

/// Compute the mean of cos(h * t) and sin(h * t), where product by t is elementwise.
fn empirical_cos_and_sin_mean(h: Tensor<1>, t: Tensor<1>) -> (Tensor<1>, Tensor<1>) {
    let h_len = h.dims()[0];
    let h = h.reshape([h_len, 1]);

    let t_len = t.dims()[0];
    let t = t.reshape([1, t_len]);

    let cos_mean = h.clone().matmul(t.clone()).cos().mean_dim(0).flatten(0, 1);
    let sin_mean = h.matmul(t).sin().mean_dim(0).flatten(0, 1);

    (cos_mean, sin_mean)
}

fn column_score(h: Tensor<1>, t: Tensor<1>) -> Tensor<1> {
    let (cos_mean, sin_mean) = empirical_cos_and_sin_mean(h.clone(), t.clone());

    let space = (cos_mean - (-t.square() / 2.0).exp()).square() + (sin_mean - 0.0).square();
    space.mean()
}

/// Simplified SIGReg loss implementation
///
/// Takes :
/// - z: B batch of latent embeddings [B, d]
/// - directions: M random directions of dims [M, d]
/// - t: fixed grid of T evaluation points of shape [T] (the paper uses values uniformely distributed in [0.2, 4])
///
/// Returns a sigreg loss [1].
pub fn sigreg(z: Tensor<2>, directions: Tensor<2>, t: Tensor<1>) -> Tensor<1> {
    // 1. Project latent-embeddings along the randomly sampled directions
    let h = project(z, directions); // [B, M]

    // 2. Compute empirical cos and sin means of h*t
    let t_3 = t.clone().unsqueeze::<3>(); // [1, 1, T]
    let h = h.unsqueeze_dim::<3>(-1); // [B, M, 1]

    let ht = h.matmul(t_3); // [B, M, T]
    let cos_mean = ht.clone().cos().mean_dim(0).squeeze_dim::<2>(0); // [M, T]
    let sin_mean = ht.sin().mean_dim(0).squeeze_dim::<2>(0); // [M, T]

    // 3. Compute epps-pulley test
    let t_2 = t.unsqueeze::<2>(); // [1, T]

    let epps_pulley = (cos_mean - (-t_2.square() / 2.0).exp()).square() + (sin_mean - 0.0).square(); // [M, T]

    // 4. Compute mean along the remaining dimensions
    let direction_score = epps_pulley.mean_dim(1).squeeze_dim::<1>(1); // [M]

    direction_score.mean() // [1]
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Device, Distribution, assert_shape},
    };

    use super::{column_score, empirical_cos_and_sin_mean, project, random_directions};

    #[test]
    fn random_directions_normalized() {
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
    fn empirical_cos_mean_simple() {
        let device = Device::default();

        let h = Tensor::from_floats([-2.0, -1.0, 1.0, 2.0], &device);
        let t = Tensor::from_floats([0.5, 1.0, 2.0], &device);

        let (mean, _) = empirical_cos_and_sin_mean(h, t);
        assert_shape!(mean, [3]);

        let mean = mean.try_into_vec_as::<f32>().unwrap();
        // Round to 3rd decimal
        let mean = mean
            .into_iter()
            .map(|x| (x * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>();
        assert_eq!(mean, vec![0.709, 0.062, -0.535]);
    }

    #[test]
    fn empirical_sin_mean_simple() {
        let device = Device::default();

        let h = Tensor::from_floats([-1.0, -1.0, -1.0, 3.0], &device);
        let t = Tensor::from_floats([1.0], &device);

        let (_, mean) = empirical_cos_and_sin_mean(h, t);
        assert_shape!(mean, [1]);

        let mean = mean.try_into_scalar::<f32>().unwrap();
        // Round to 3rd decimal
        let mean = (mean * 1000.0).round() / 1000.0;
        assert_eq!(mean, -0.596);
    }

    #[test]
    fn column_score_zeros() {
        let device = Device::default();

        let h = Tensor::zeros([192], &device);
        let t = Tensor::from_floats([1.0], &device);

        let score = column_score(h, t);
        assert_shape!(score, [1]);

        let score = score.try_into_scalar::<f32>().unwrap();
        // Round to 3rd decimal
        let score = (score * 1000.0).round() / 1000.0;
        assert_eq!(score, 0.155);
    }

    #[test]
    fn column_score_normal_distribution() {
        let device = Device::default();

        let h = Tensor::random([1000], Distribution::Normal(0.0, 1.0), &device);
        let t = Tensor::from_floats([1.0], &device);

        let score = column_score(h, t);
        assert_shape!(score, [1]);

        let score = score.try_into_scalar::<f32>().unwrap();
        // Round to 2nd decimal
        let score = (score * 100.0).round() / 100.0;
        // Score is rating wether we are looking at a normal distribution, lower is better so here it should be close to 0.0
        assert_eq!(score, 0.0);
    }

    #[test]
    fn column_score_one_neg_one() {
        let device = Device::default();

        let h = Tensor::cat(
            vec![
                Tensor::full([500], -1.0, &device),
                Tensor::full([500], 1.0, &device),
            ],
            0,
        );
        let t = Tensor::from_floats([0.5, 1.0, 2.0, 3.0], &device);

        let score = column_score(h, t);
        assert_shape!(score, [1]);

        let score = score.try_into_scalar::<f32>().unwrap();
        // Round to 2nd decimal
        let score = (score * 100.0).round() / 100.0;
        // Score is rating wether we are looking at a normal distribution, lower is better so here it should be close to 0.0
        assert_eq!(score, 0.33);
    }
}
