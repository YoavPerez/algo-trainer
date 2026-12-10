# Deep Learning — Zero to Hero

Work through in order. Watch the paired video before each notebook.

| Notebook | Topic | Key tools |
|---|---|---|
| `01_perceptron_and_activations.ipynb` | Single neuron, activation functions, decision boundaries | numpy |
| `02_backpropagation.ipynb` | Chain rule, manual gradient computation, computational graph | numpy |
| `03_mlp_from_scratch.ipynb` | Full MLP, forward + backward in pure numpy, MNIST | numpy only |
| `04_pytorch_and_training_loop.ipynb` | Tensors, autograd, nn.Module, training/validation loop | PyTorch |
| `05_cnns.ipynb` | Convolution, pooling, receptive field, image classification | PyTorch |
| `06_training_tricks.ipynb` | Batch norm, dropout, Adam, learning rate schedule, early stopping | PyTorch |
| `07_attention_and_transformers.ipynb` | Self-attention, multi-head attention, transformer block | PyTorch |
| `08_experiment_reproducibility.ipynb` | Seeds, configs, checkpointing, logging, seed-to-seed variance | PyTorch |

> **RNNs/sequence models** removed — not used in the SLAM/3D imaging track. If you need them for a specific project, study them separately after completing this module.

## Dependency Graph

```
01 (single neuron)
 └→ 02 (backprop from scratch — chain rule through a neuron)
      └→ 03 (MLP in numpy — you build the full thing)
           └→ 04 (same MLP, now in PyTorch — understand what autograd does)
                ├→ 05 (add convolutions for images)
                ├→ 06 (add tricks to make training reliable)
                ├→ 07 (replace MLP layers with attention)
                └→ 08 (reproducibility — required before the project)
```
