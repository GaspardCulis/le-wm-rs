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

    use super::{project, random_directions, sigreg};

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
}
