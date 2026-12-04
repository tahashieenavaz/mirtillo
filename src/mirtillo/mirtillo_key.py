class MirtilloKey:
    def __init__(self, key: str):
        self.key = key
        self.replacements = {
            "cifar": "uoft-cs/cifar10",
            "cifar10": "uoft-cs/cifar10",
            "cifar100": "uoft-cs/cifar100",
            "mnist": "ylecun/mnist",
            "fashionmnist": "zalando-datasets/fashion_mnist",
            "fashion-mnist": "zalando-datasets/fashion_mnist",
            "fashion_nmnist": "zalando-datasets/fashion_mnist",
            "imagenette": "frgfm/imagenette",
        }

    def process(self):
        if self.key in self.replacements:
            return self.replacements[self.key]

        # did not find the key
        return self.key
