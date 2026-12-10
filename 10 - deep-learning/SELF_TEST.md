# Module 10 Self-Test — Deep Learning (Track E)

Take **after NB01–08, before the SuperPoint-style project**. Closed-book. Passing bar: 7/8.

---

**Q1.** Why does stacking linear layers without activations collapse to a single linear layer? Prove it in one line.

<details><summary>Solution</summary>

`W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)` — still affine. Nonlinear activations between layers are what buy expressive power (universal approximation).
</details>

**Q2.** Backpropagation is "just the chain rule". So why is it a big deal — why compute gradients backwards from the loss rather than forwards from the inputs, and what has to be stored during the forward pass to make that possible?

<details><summary>Solution</summary>

The loss is one scalar and there are millions of parameters. Reverse mode gets the gradient w.r.t. *all* parameters in one backward sweep (≈ cost of one forward pass); forward mode would need one sweep per parameter. It needs the intermediate activations (and ReLU masks etc.) from the forward pass — that stored state is why training uses far more memory than inference.
</details>

**Q3.** What is a dead ReLU and what causes it? Why do deep sigmoid networks fail to train — and what quantity from this course explains both problems?

<details><summary>Solution</summary>

Dead ReLU: a unit whose pre-activation is negative for all inputs → gradient exactly 0 forever (caused by a large negative bias drift, often from a too-high LR). Sigmoid: derivative ≤ 0.25, so through many layers the gradient shrinks like 0.25ᴸ — vanishing gradients. Both are statements about the **Jacobian** of the network (Module 1 NB04): zero or tiny singular values → no information flows back.
</details>

**Q4.** A conv layer: 3×3 kernels, 16 input channels, 32 output channels, with bias. How many parameters? Why so few compared to a fully-connected layer on a 64×64 image?

<details><summary>Solution</summary>

`3·3·16·32 + 32 = 4640`. FC equivalent would be `(64·64·16)·(64·64·32) ≈ 8.6 billion`. Convolutions exploit two priors: **locality** (pixels relate to neighbors) and **translation equivariance** (the same filter everywhere) — weight sharing is a structural prior baked into the architecture.
</details>

**Q5.** Batch norm and dropout both behave differently at train vs eval time. State each difference and the classic bug it causes.

<details><summary>Solution</summary>

BatchNorm: train uses batch statistics, eval uses running averages. Dropout: train zeroes random units (scaling by 1/(1−p)), eval is identity. Classic bug: forgetting `model.eval()` at inference — predictions become stochastic and BN uses the (possibly size-1) batch's statistics, giving garbage validation numbers. The reverse (`model.train()` missing) silently disables regularization.
</details>

**Q6.** Adam vs plain SGD: what two quantities does Adam track per-parameter and what does each do? Why can SGD + momentum still generalize better?

<details><summary>Solution</summary>

First moment (EMA of gradient — momentum/direction smoothing) and second moment (EMA of squared gradient — per-parameter LR scaling, shrinking steps for high-variance coordinates). It's a cheap diagonal approximation of curvature — a distant cousin of `JᵀJ` (Module 3). SGD's noisier, larger steps can find flatter minima that generalize better; Adam is the safe default, SGD+momentum the tuned classic for vision.
</details>

**Q7.** Write the attention formula. What do Q, K, V represent, why divide by √d_k, and what is the complexity in sequence length n?

<details><summary>Solution</summary>

`Attention(Q,K,V) = softmax(QKᵀ/√d_k)V`. Each token asks a **query**, is indexed by a **key**, and delivers a **value**; softmax over query-key dot products yields a weighted average of values — content-based, position-independent lookup (hence positional encodings). `√d_k` keeps dot-product variance ~1 so softmax doesn't saturate (vanishing gradients again). Cost: O(n²) in sequence length — the transformer's scaling bottleneck. In feature matching (your project's world), attention is soft correspondence — SuperGlue is exactly this.
</details>

**Q8.** Training loss decreases; validation loss decreases then climbs. Diagnose, and name three remedies in the order you'd try them. What must be true of your setup before any of this is trustworthy?

<details><summary>Solution</summary>

Overfitting: the model memorizes training data past the point of generalizing. In order: (1) more/augmented data, (2) regularization — weight decay, dropout, (3) early stopping on validation / smaller model. Trustworthiness first (NB08): fixed seeds, deterministic data splits with no leakage, and one-change-at-a-time ablations — otherwise you're tuning noise. Reproducibility is criterion E-3 in the final assessment.
</details>
