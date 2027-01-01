use burn::{
    module::{Module, Param},
    nn::{Initializer, Linear, LinearConfig},
    tensor::{Device, Tensor, TensorData},
};

/// Where the networks run: on a GPU with `--features cuda` or `--features vulkan`, and else on the CPU.
///
/// With `vulkan`, it only takes a graphics card of its own. Otherwise, it could end up on the slow one inside the CPU, and nobody would notice.
#[must_use]
pub fn device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::cuda(0);
    #[cfg(all(feature = "vulkan", not(feature = "cuda")))]
    return Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0));
    #[cfg(not(any(feature = "cuda", feature = "vulkan")))]
    return Device::flex();
}

/// Some layers in a row, with a smooth bend (ELU) after each but the last one.
#[derive(Module, Debug)]
pub(crate) struct Layers {
    pub(crate) layers: Vec<Linear>,
}

impl Layers {
    /// `last` says how large the numbers of the last layer are at first.
    fn new(sizes: &[usize], last: f64, device: &Device) -> Self {
        let count = sizes.len() - 1;
        let layers = (0..count)
            .map(|i| {
                let gain = if i + 1 == count { last } else { f64::sqrt(2.0) };
                let mut layer = LinearConfig::new(sizes[i], sizes[i + 1])
                    .with_bias(false)
                    .with_initializer(Initializer::Orthogonal { gain })
                    .init(device);
                // Orthogonal numbers make no sense for an offset, so these begin at 0.
                let offsets = Tensor::zeros([sizes[i + 1]], device);
                layer.bias = Some(Param::from_tensor(offsets));
                layer
            })
            .collect();
        Self { layers }
    }

    fn forward(&self, mut x: Tensor<2>) -> Tensor<2> {
        let count = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(x);
            if i + 1 < count {
                x = bend(x);
            }
        }
        x
    }
}

/// x above 0, and exp(x) − 1 below. (Exponential linear unit, ELU.)
///
/// That of Burn 0.22 also takes the exponential of large numbers above 0 and throws it away afterwards. It is infinite from 89 on, and then the gradient is no number any more.
pub(crate) fn bend(x: Tensor<2>) -> Tensor<2> {
    x.clone().clamp_min(0.0) + x.clamp_max(0.0).exp() - 1.0
}

/// Two networks: one decides what to do, and one guesses how well it will go from here. (Actor and critic.)
#[derive(Module, Debug)]
pub struct Nets {
    pub(crate) actor: Layers,
    critic: Layers,
    /// The logarithm of how much it tries around what it thinks is best, for each number of its answer.
    tries: Param<Tensor<1>>,
}

impl Nets {
    /// New ones that know nothing. The first one sees `sees` numbers, and the second one `knows`. `hidden` are the sizes of the layers in between, and `tries` is how far it tries at first.
    #[must_use]
    pub fn new(
        [sees, knows, does]: [usize; 3],
        hidden: &[usize],
        tries: f32,
        device: &Device,
    ) -> Self {
        let sizes = |first, last| {
            [first]
                .into_iter()
                .chain(hidden.iter().copied())
                .chain([last])
                .collect::<Vec<_>>()
        };
        Self {
            // At first, it does nearly nothing, whatever it sees.
            actor: Layers::new(&sizes(sees, does), 0.01, device),
            critic: Layers::new(&sizes(knows, 1), 1.0, device),
            tries: Param::from_tensor(Tensor::full([does], tries.ln(), device)),
        }
    }

    /// The same, and it also sees some more numbers after the others. At first, they change nothing.
    pub(crate) fn more(mut self, more: usize) -> Self {
        let first = &mut self.actor.layers[0];
        let ([_, out], device) = (first.weight.dims(), first.weight.device());
        let mut weights = numbers(first.weight.val());
        weights.extend(std::iter::repeat_n(0.0, more * out));
        first.weight = Param::from_tensor(rows(weights, out, &device));
        self
    }

    /// What it would do, for each row of `seen`.
    #[must_use]
    pub fn does(&self, seen: Tensor<2>) -> Tensor<2> {
        self.actor.forward(seen)
    }

    /// How much good it still expects, for each row of `known`.
    #[must_use]
    pub fn expects(&self, known: Tensor<2>) -> Tensor<2> {
        self.critic.forward(known)
    }

    /// The logarithm of how far it tries around what it would do.
    #[must_use]
    pub fn tries(&self) -> Tensor<1> {
        self.tries.val()
    }
}

/// Rows of numbers on the device.
pub(crate) fn rows(numbers: Vec<f32>, width: usize, device: &Device) -> Tensor<2> {
    let count = numbers.len() / width;
    Tensor::from_data(TensorData::new(numbers, [count, width]), device)
}

/// All numbers, back from the device.
pub(crate) fn numbers<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().iter::<f32>().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_numbers_have_a_gradient() {
        let device = device().autodiff();
        let x = rows(vec![-200.0, -1.0, 0.5, 200.0], 4, &device).require_grad();
        let y = bend(x.clone());
        let slopes = numbers(x.grad(&y.clone().sum().backward()).unwrap());
        let small = f32::exp(-1.0);
        for (found, right) in numbers(y).iter().zip([-1.0, small - 1.0, 0.5, 200.0]) {
            assert!((found - right).abs() < 1e-6, "{found} {right}");
        }
        for (found, right) in slopes.iter().zip([0.0, small, 1.0, 1.0]) {
            assert!((found - right).abs() < 1e-6, "{found} {right}");
        }
        // If this fails, Burn has a better one now, and ours can go.
        let y = burn::tensor::activation::elu(x.clone(), 1.0);
        let slopes = numbers(x.grad(&y.sum().backward()).unwrap());
        assert!(slopes[3].is_nan(), "{slopes:?}");
    }
}
