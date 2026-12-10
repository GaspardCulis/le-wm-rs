use burn::tensor::{Device, Distribution, Tensor};

/// Sample M random directions of dimentionality d, as a [M, d] tensor.
fn random_directions(d: usize, m: usize, device: &Device) -> Tensor<2> {
    let distribution = Distribution::Normal(0.0, 1.0); // A uniform distribution wouldn't be uniform projected on a circle
    let tensor = Tensor::<2>::random([m, d], distribution, device);

    let lengths = tensor.clone().square().sum_dim(1).sqrt();
    tensor.div(lengths)
}

/// Project a batch of latent-embeddings z with shape [B, d] along M normalized directions : [M, d].
/// Returns a [B, M] tensor
fn project(z: Tensor<2>, directions: Tensor<2>) -> Tensor<2> {
    z.matmul(directions.t())
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        tensor::{Device, assert_shape},
    };

    use super::{project, random_directions};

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
