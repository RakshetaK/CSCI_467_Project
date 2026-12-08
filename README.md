# CSCI 467: Handwritten Digit Recognition

**Chloe Chang, Raksheta Kulkarni, Jasmine Liu**

We compare handwritten-digit classifiers using two input representations:

- **Optical:** an image of the completed digit.
- **Pen-based:** the stylus trajectory recorded while writing.

Our experiments compare softmax regression, an MLP with two hidden layers, and an MLP with three hidden layers and dropout. We also investigate data augmentation and evaluate generalization using a custom test dataset.

## Datasets

| Dataset | Input | Official training examples | Official test examples |
|---|---|---:|---:|
| OptDigits | 64 features: 8 × 8 pixel-block counts | 3,823 | 1,797 |
| PenDigits | 16 features: eight ordered (x, y) points | 7,494 | 3,498 |

Both official datasets come from the UCI Machine Learning Repository. Their test sets contain writers excluded from their training files.

Our custom dataset contains paired optical and pen-based representations of the same handwritten examples, allowing both systems to be evaluated on shared test examples.


## Models

| Model | Architecture | Training |
|---|---|---|
| Softmax regression | Input → 10 classes | Full-batch gradient descent |
| Original MLP | Input → 128 → 64 → 10 | Full-batch Adam |
| Deeper MLP with dropout | Input → 128 → 64 → 32 → 10 | Full-batch Adam |

MLPs use ReLU activations. L2 regularization is applied to weights, excluding biases. The deeper MLP applies configurable dropout after each hidden layer.


## Evaluation

Hyperparameters and augmentation configurations are selected using development data. Final models are retrained on the complete official training file before test evaluation.

- **PenDigits development split:** 24 training writers and six held-out validation writers.
- **OptDigits development split:** the authors’ original training and validation subsets. These share writers, which is a known limitation.
- **Official and custom test sets:** reserved for evaluation.
- **Metrics:** overall accuracy, per-digit recall, confusion matrices, and per-writer accuracy where writer IDs are available.
- **Repeated experiments:** multiple seeds measure variation between training runs.

## Setup

Run commands from the repository root:

```bash
pip install -r requirements.txt
```
See [AUGMENTATION](AUGMENTATION.md) for running instructions.

See [generate_dataset](generate_dataset/README.md) for how the custom dataset was collected and processed