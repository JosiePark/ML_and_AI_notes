# Neural networks

From the perceptron to transformers: how deep networks are built, trained and
adapted.

**Prerequisites:** [Optimisation](../optimisation/index.md),
[Supervised learning](../supervised_learning/index.md),
[Model evaluation](../model_evaluation/index.md).

```{toctree}
:maxdepth: 1

```

## Planned

### Fundamentals

1. Perceptron and MLP (`perceptron_and_mlp.ipynb`): universal approximation
2. Autodiff and backpropagation (`autodiff_and_backprop.ipynb`): computational graphs, reverse-mode autodiff
3. Activation functions (`activation_functions.ipynb`): sigmoid, tanh, ReLU family, GELU
4. Initialisation (`initialisation.ipynb`): Xavier/He, vanishing and exploding gradients

### Training

5. Regularisation (`regularisation.ipynb`): weight decay, dropout, early stopping, data augmentation
6. Normalisation (`normalisation.ipynb`): batch norm, layer norm
7. Training in practice (`training_in_practice.ipynb`): learning-rate schedules, debugging, loss curves

### Architectures

8. Convolutional networks (`convolutional_networks.ipynb`): convolution, pooling, receptive fields
9. CNN architectures (`cnn_architectures.ipynb`): LeNet to ResNet, residual connections
10. Recurrent networks (`recurrent_networks.ipynb`): RNNs, backpropagation through time
11. LSTM and GRU (`lstm_and_gru.ipynb`): gating and why it fixes vanishing gradients
12. Embeddings (`embeddings.ipynb`): word2vec, learned embeddings
13. Attention (`attention.ipynb`): seq2seq, additive and dot-product attention
14. Transformers (`transformers.ipynb`): self-attention, multi-head, positional encoding

### Beyond

15. Transfer learning (`transfer_learning.ipynb`): pretrained backbones, fine-tuning
16. Graph neural networks (`graph_neural_networks.ipynb`, optional): message passing, GCN
