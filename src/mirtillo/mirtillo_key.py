class MirtilloKey:
    def __init__(self, key: str):
        self.key = key
        self.banned = {
            "frgfm/imagenette": "frgfm/imagenette dataset contains a dataset-script as of December 5th, 2026."
        }

        self.replacements = {
            "cifar": "uoft-cs/cifar10",
            "cifar10": "uoft-cs/cifar10",
            "cifar100": "uoft-cs/cifar100",
            "mnist": "ylecun/mnist",
            "fashionmnist": "zalando-datasets/fashion_mnist",
            "fashion-mnist": "zalando-datasets/fashion_mnist",
            "fashion_nmnist": "zalando-datasets/fashion_mnist",
            "tinyimagenet": "zh-plus/tiny-imagenet",
            "tiny-imagenet": "zh-plus/tiny-imagenet",
            "tiny_imagenet": "zh-plus/tiny-imagenet",
        }

    def process(self):
        if self.key in self.banned:
            raise Exception(self.banned[self.key])

        if self.key in self.replacements and not self.key.startswith("raw:"):
            return self.replacements[self.key]

        # did not find the key
        return self.key
