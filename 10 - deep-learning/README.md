# Deep Learning — Zero to Hero

Neural networks from a single neuron to transformers — built from scratch first, then with PyTorch. Every concept is grounded in the linear algebra, statistics, and optimization you've already learned.

## Structure

```
10 - deep-learning/
├── intro/          ← Videos + vocabulary + PyTorch sanity check
├── zero-to-hero/   ← 8 notebooks: perceptron → backprop → MLP → PyTorch → CNN → tricks → transformers → reproducibility
└── project/        ← Learned feature matching, SuperPoint-style (extends the Track A VO pipeline)
```

## How to Work This Module

*Track E — Deep Learning for Perception*

1. **`SKIP_TEST.md`** — its decision table says which notebooks you may skip.
2. **`intro/`** — videos paired with each notebook.
3. **`zero-to-hero/`** NB01–08, in order (NB01–03 are NumPy from scratch; PyTorch from NB04).
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
4. **`SELF_TEST.md`** — closed book.
5. **`project/`** — SuperPoint-style learned feature matching (Phase 3 plugs into Track A's VO, or use the core-only two-view substitute).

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

## Dependencies and hardware

Everything is in the repo's `requirements.txt` (`torch`, `torchvision`, …), installed into the venv your Jupyter kernel uses.

**No GPU needed.** NB04–07 detect the device and, on CPU, train on smaller subsets for fewer epochs; the lessons stay the same. Measured on a laptop CPU: NB04 ≈ 25 min, NB05 ≈ 10 min, NB06 ≈ 20 min, NB07 ≈ 20 min (mostly training loops, so start them and read ahead). With a CUDA GPU (or Google Colab) they run the full-size versions automatically. MNIST, CIFAR-10 (≈ 170 MB) and tiny-Shakespeare download on first use into git-ignored folders — never commit them.

## Looking Back — Connection to Module 6

The Kalman filter (module 6) and deep learning are not separate worlds. Once you finish this module, you'll recognize:

| Deep learning concept | Kalman filter equivalent |
|---|---|
| Hidden state in an RNN | State vector `x` in the Kalman filter |
| RNN transition: `hₜ = f(hₜ₋₁, uₜ)` | KF predict step: `x̂⁻ = F·x̂ + B·u` |
| Attention weights (softmax over keys) | Kalman gain `K` (how much to trust each measurement) |
| Training loss (MSE over sequence) | Kalman cost (sum of squared innovations) |
| Learned dynamics model | Neural ODE / learned state transition |

The core insight: **a Kalman filter is an optimal linear RNN**. When the transition and observation models are nonlinear and you don't know the noise statistics, you train a neural network instead.
