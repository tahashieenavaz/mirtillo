# Mirtillo

Hugging face datasets wrapper to load datasets easier and match the style of `torchvision` default PyTorch datasets.

## Installation

Use PyPI:

```bash
pip install mirtillo
```

## Usage

Make sure you import PyTorch before mirtillo:

```py
import torch
from mirtillo import mirtillo

# cifar is an alias for cifar10
dataset = mirtillo("cifar") 

# get the test split on cifar10 dataset
dataset = mirtillo("cifar10", split="test") 

# get the list of splits
cifar_splits = mirtillo("cifar10").get_splits()

# get normalized cifar images
normalized_cifar = mirtillo("cifar10", transforms=["totensor", "normalize-rgb-imagenet"])

# get the list of available splits
cifar_splits = mirtillo("cifar10").get_splits()
```

## Dataset Mappings

| Dataset Alias | Hugging Face Dataset ID | Dataset Family | Task Type | Classes | Image Size | Channels | Description |
|:---|:---|:---|:---|---:|:---:|---:|:---|
| `cifar` | `uoft-cs/cifar10` | CIFAR-10 | Image Classification | 10 | 32×32 | 3 (RGB) | Natural object images |
| `cifar10` | `uoft-cs/cifar10` | CIFAR-10 | Image Classification | 10 | 32×32 | 3 (RGB) | Natural object images |
| `cifar100` | `uoft-cs/cifar100` | CIFAR-100 | Image Classification | 100 | 32×32 | 3 (RGB) | Fine-grained object categories |
| `mnist` | `ylecun/mnist` | MNIST | Image Classification | 10 | 28×28 | 1 (Grayscale) | Handwritten digits |
| `fashionmnist` | `zalando-datasets/fashion_mnist` | Fashion-MNIST | Image Classification | 10 | 28×28 | 1 (Grayscale) | Clothing and fashion items |
| `fashion-mnist` | `zalando-datasets/fashion_mnist` | Fashion-MNIST | Image Classification | 10 | 28×28 | 1 (Grayscale) | Clothing and fashion items |
| `fashion_mnist` | `zalando-datasets/fashion_mnist` | Fashion-MNIST | Image Classification | 10 | 28×28 | 1 (Grayscale) | Clothing and fashion items |
| `tinyimagenet` | `zh-plus/tiny-imagenet` | Tiny ImageNet | Image Classification | 200 | 64×64 | 3 (RGB) | Diverse natural object images |
| `tiny-imagenet` | `zh-plus/tiny-imagenet` | Tiny ImageNet | Image Classification | 200 | 64×64 | 3 (RGB) | Diverse natural object images |
| `tiny_imagenet` | `zh-plus/tiny-imagenet` | Tiny ImageNet | Image Classification | 200 | 64×64 | 3 (RGB) | Diverse natural object images |

## Blocked Datasets

The following datasets are explicitly blocked and should not be loaded or used.

| Dataset ID | Status | Description |
|:---|:---:|:---|
| `frgfm/imagenette` | 🔴 Blocked | Dataset access is restricted. |
