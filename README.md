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

- cifar: uoft-cs/cifar10
- cifar10: uoft-cs/cifar10
- cifar100: uoft-cs/cifar100
- mnist: ylecun/mnist
- fashionmnist: zalando-datasets/fashion_mnist
- fashion-mnist: zalando-datasets/fashion_mnist
- fashion_mnist: zalando-datasets/fashion_mnist
- tinyimagenet: zh-plus/tiny-imagenet
- tiny-imagenet: zh-plus/tiny-imagenet
- tiny_imagenet: zh-plus/tiny-imagenet

### Blocked Mappings

- normalize_gray_transform