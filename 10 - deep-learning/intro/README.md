# Deep Learning — Intro

## What is Deep Learning?

Deep learning is function approximation with neural networks trained by gradient descent. Every concept in this module builds directly on what you've already learned:

| You learned | Now it becomes |
|---|---|
| Linear LS `y = Xw` | One linear layer of a neural network |
| Gradient descent (stats NB 06) | The training algorithm for every network |
| Chain rule / partial derivatives (stats NB 03) | Backpropagation |
| MLE / cross-entropy (stats NB 04) | The loss functions for classification |
| Jacobian matrix (lin. alg. NB 04) | Gradients flowing through layers |
| SVD / low-rank (lin. alg. NB 06) | Why overparameterized networks generalize |

If any row above is unfamiliar, go back and review those notebooks before starting here.

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## Background Videos — Mapped to Notebooks

Watch each video **before** opening the corresponding notebook.

| Watch first | Then open |
|---|---|
| [3Blue1Brown — But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk) (19 min) + [StatQuest — Neural Networks Pt.1](https://www.youtube.com/watch?v=CqOfi41LfDw) (20 min) | `01_perceptron_and_activations.ipynb` |
| [3Blue1Brown — Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w) (21 min) | `02_backpropagation.ipynb` |
| [3Blue1Brown — What is backpropagation really doing?](https://www.youtube.com/watch?v=Ilg3gGewQ5U) (14 min) + [Backprop calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8) (10 min) | `02_backpropagation.ipynb` |
| [Andrej Karpathy — micrograd from scratch](https://www.youtube.com/watch?v=VMj-3S1tku0) (2h 25min — watch the first hour before NB 03) | `03_mlp_from_scratch.ipynb` |
| [PyTorch in 25 minutes — Aladdin Persson](https://www.youtube.com/watch?v=7R52wiUgxOI) (25 min) | `04_pytorch_and_training_loop.ipynb` |
| [CS231n — Convolutional Neural Networks (Stanford)](https://www.youtube.com/watch?v=bNb2fEVKeEo) (57 min) | `05_cnns.ipynb` |
| [StatQuest — Regularization in Neural Networks](https://www.youtube.com/watch?v=iuJgyiS7BKM) (6 min) + [Batch Normalization explained](https://www.youtube.com/watch?v=DtEq44FTPM4) (10 min) | `06_training_tricks.ipynb` |
| [3Blue1Brown — Attention in transformers, visually explained](https://www.youtube.com/watch?v=eMlx5fFNoYc) (27 min) + [Andrej Karpathy — GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) (2h — watch first 45 min) | `07_attention_and_transformers.ipynb` |

**Full playlist for binge-watching**: [3Blue1Brown — Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — 4 videos, covers the foundations beautifully.

**For hands-on practice alongside the notebooks**: [fast.ai Practical Deep Learning](https://course.fast.ai/) — free, practical, top-down approach that complements our bottom-up notebooks.

---

## Core Vocabulary

| Term | Plain English | Connection to prior modules |
|---|---|---|
| Neuron | A weighted sum + activation: `a = f(wᵀx + b)` | One row of a linear system |
| Layer | A matrix multiply + activation applied to a vector | Linear transform (lin. alg. NB 02) |
| Activation function | Nonlinearity that allows the network to learn curves | Necessary to go beyond linear regression |
| Loss function | The cost we minimize — negative log-likelihood | MLE (stats NB 04) |
| Forward pass | Compute predictions from input to output | Evaluating the model |
| Backward pass | Compute gradients from output to input | Chain rule (stats NB 03) |
| Gradient descent | Update weights by `w ← w - η∇L` | Used in LS (stats NB 06) |
| Epoch | One full pass over the training dataset | — |
| Batch | A subset of the dataset used for one gradient step | Mini-batch SGD |
| Overfitting | Model memorizes training data, fails on test data | Bias-variance (stats NB 05) |
| Regularization | Adding a penalty on weights to prevent overfitting | Ridge/Lasso (LS NB 01) |

---

## Getting Started: Sanity Check

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# A neural network is a function approximator
# This one learns y = sin(x) from noisy samples

x = torch.linspace(-np.pi, np.pi, 200).unsqueeze(1)
y = torch.sin(x) + 0.1 * torch.randn_like(x)

model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(),
                       nn.Linear(32, 32), nn.Tanh(),
                       nn.Linear(32, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for step in range(2000):
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()

print(f'Final loss: {loss.item():.6f}')

with torch.no_grad():
    plt.plot(x, y, '.', alpha=0.3, label='Noisy data')
    plt.plot(x, model(x), 'r-', lw=2, label='Network fit')
    plt.plot(x, torch.sin(x), 'g--', lw=1.5, label='True sin(x)')
    plt.legend(); plt.title('Sanity check: neural net fitting sin(x)')
    plt.show()
```

If this runs, you are ready.

---

## Dependencies

```bash
pip install torch torchvision numpy matplotlib scikit-learn jupyter
```
