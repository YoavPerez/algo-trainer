# Module 10 Skip Test — Deep Learning for Perception (Track E)

**Purpose**: decide whether you can skip this track's notebooks. Take it **before** NB01: closed-book, ~40 min. Assumes the core (Module 2's MLE view of losses is used throughout).

**Skipping does not skip the project**: the SuperPoint-style project is still required for Track E.

---

## Part 1 — Concepts

**Q1** *(NB01)* Why does a network need nonlinear activations at all? What would 10 stacked linear layers be equivalent to?

<details><summary>Must contain</summary>A composition of linear maps is a single linear map (W₁₀…W₁ = W), so depth adds nothing without nonlinearity; nonlinear activations let the network represent curved decision boundaries / arbitrary functions.</details>

**Q2** *(NB02–03)* Backpropagation is "just the chain rule". Why is it computed backwards from the loss rather than forwards from the inputs?

<details><summary>Must contain</summary>The loss is one scalar and there are millions of parameters. Reverse mode computes the gradient w.r.t. all parameters in one backward pass (cost ≈ one forward pass), reusing intermediate values; forward mode would need one pass per parameter.</details>

**Q3** *(NB05)* What three properties make convolutions a better fit for images than fully connected layers?

<details><summary>Must contain</summary>Locality (nearby pixels matter together), weight sharing (the same feature detector everywhere → far fewer parameters), translation equivariance (a shifted input gives a shifted feature map). Stacking grows the receptive field hierarchically.</details>

**Q4** *(NB04, NB06)* Batch norm, dropout, a learning-rate schedule, and Adam: what problem does each one address?

<details><summary>Must contain</summary>Batch norm: stabilizes activation scales → faster, more stable training, higher LRs. Dropout: regularization against co-adaptation/overfitting. LR schedule: large steps early to explore, small steps late to settle. Adam: per-parameter adaptive step sizes (momentum + scaling by gradient magnitude) for poorly scaled problems.</details>

**Q5** *(NB07)* What does attention let a model do that a convolution cannot, and what does it cost?

<details><summary>Must contain</summary>Every element can directly use information from every other element, with weights computed from the content itself (data-dependent, global, not a fixed local kernel). Cost: O(n²) in sequence/token count in time and memory.</details>

**Q6** *(NB06, NB08)* Training loss keeps falling while validation loss rises. What is happening, what do you try first, and what has to be true of your setup before you trust any comparison between two runs?

<details><summary>Must contain</summary>Overfitting. Try more/augmented data, stronger regularization, early stopping, a smaller model. Before trusting comparisons: fixed seeds and logged configs, a clean train/val/test split without leakage, and ideally several seeds — otherwise differences may be noise.</details>

---

## Part 2 — Prove it in code (from memory, ≤ 30 min)

In **NumPy only**, implement `forward_backward(W1, b1, W2, b2, X, y)` for a 2-layer net (ReLU hidden layer, linear output, loss = mean squared error ½·mean‖ŷ − y‖²). Return `(loss, grads)` with `grads = (dW1, db1, dW2, db2)`.

```python
import numpy as np
rng = np.random.default_rng(0)
X, y = rng.normal(size=(16, 3)), rng.normal(size=(16, 2))
params = [rng.normal(size=(3, 5)), rng.normal(size=5), rng.normal(size=(5, 2)), rng.normal(size=2)]
loss, grads = forward_backward(*params, X, y)
eps = 1e-6
for p, g in zip(params, grads):
    for idx in np.ndindex(p.shape):
        old = p[idx]
        p[idx] = old + eps; lp = forward_backward(*params, X, y)[0]
        p[idx] = old - eps; lm = forward_backward(*params, X, y)[0]
        p[idx] = old
        assert abs((lp - lm) / (2 * eps) - g[idx]) < 1e-5, f"gradient mismatch at {idx}"
print("Module 10 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q6 **and** Part 2 pass | Skip NB01–06; still do NB08 (reproducibility — the project is graded on it), then the project. |
| Missed 1–2 | Do only the notebooks named next to them, plus NB08. |
| Otherwise | Start at NB01. |
