# Deep Learning — Zero to Hero

Neural networks from a single neuron to transformers — built from scratch first, then with PyTorch. Every concept is grounded in the linear algebra, statistics, and optimization you've already learned.

## Structure

```
10 - deep-learning/
├── intro/          ← Videos + vocabulary + PyTorch sanity check
├── zero-to-hero/   ← 8 notebooks: perceptron → backprop → MLP → PyTorch → CNN → tricks → transformers → reproducibility
└── project/        ← Learned feature matching, SuperPoint-style (extends the Track A VO pipeline)
```

## Learning Path

1. **`intro/`** — watch the paired videos, run the sanity check
2. **`zero-to-hero/`** notebooks 01–08 in order — each one builds on the previous
3. **`project/`** — train a feature detector/descriptor and swap it into the module 4 VO pipeline

This module is **Track E — Deep Learning for Perception**. Track A is recommended before the project (it builds on the VO pipeline).

## Topics Covered

| Topic | Notebook |
|---|---|
| Perceptron, activation functions, forward pass | 01 |
| Backpropagation from scratch — manual chain rule | 02 |
| MLP in pure NumPy — no autograd | 03 |
| PyTorch fundamentals: tensors, autograd, nn.Module, training loop | 04 |
| Convolutional neural networks — convolution, pooling, receptive field | 05 |
| Modern training tricks — batch norm, dropout, Adam, LR scheduling | 06 |
| Attention mechanism and transformers — self-attention, positional encoding | 07 |
| Experiment reproducibility — seeds, logging, ablations, experiment hygiene | 08 |

## Dependencies

```bash
pip install torch torchvision numpy matplotlib scikit-learn jupyter
```

## What's Next — Connection to Module 6

The Kalman filter (module 6) and deep learning are not separate worlds. Once you finish this module, you'll recognize:

| Deep learning concept | Kalman filter equivalent |
|---|---|
| Hidden state in an RNN | State vector `x` in the Kalman filter |
| RNN transition: `hₜ = f(hₜ₋₁, uₜ)` | KF predict step: `x̂⁻ = F·x̂ + B·u` |
| Attention weights (softmax over keys) | Kalman gain `K` (how much to trust each measurement) |
| Training loss (MSE over sequence) | Kalman cost (sum of squared innovations) |
| Learned dynamics model | Neural ODE / learned state transition |

The core insight: **a Kalman filter is an optimal linear RNN**. When the transition and observation models are nonlinear and you don't know the noise statistics, you train a neural network instead. Module 6 makes this concrete.
