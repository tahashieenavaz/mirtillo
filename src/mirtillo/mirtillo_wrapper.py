import torch
import torchvision
from typing import Optional
from functools import cache
from torchvision.transforms import v2
from datasets.dataset_dict import DatasetDict
from mirtillo.transforms import normalize_rgb_clip_transform
from mirtillo.transforms import to_tensor_transform
from mirtillo.transforms import normalize_gray_transform
from mirtillo.transforms import normalize_rgb_imagenet_transform


class MirtilloWrapper(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset: DatasetDict,
        split: str = None,
        transforms: Optional[any] = None,
    ):
        self.dataset = dataset
        self.split = self._process_split(split=split, dataset=dataset)
        self.type_key = self._determine_type_key(dataset=dataset)
        self.transforms = self._process_transforms(transforms=transforms)

    def _process_transforms(self, transforms: Optional[list]):
        if transforms is None:
            return None

        for index, transform in enumerate(transforms):
            if isinstance(transform, str):
                if transform in {"totensor", "tensor", "to-tensor", "to_tensor"}:
                    transforms[index] = to_tensor_transform()
                elif transform in {"normalize-gray"}:
                    transforms[index] = normalize_gray_transform(mean=0.5, std=0.5)
                elif transform in {"normalize-rgb"}:
                    transforms[index] = v2.Normalize(
                        mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
                    )
                elif transform.startswith("resize:"):
                    if "|" in transform:
                        width, height = (
                            transform.replace("resize:", "").strip().split("|")
                        )
                        width, height = float(width), float(height)
                    else:
                        size = float(transform.replace("resize:", "").strip())
                        width, height = size, size

                    transforms[index] = v2.Resize(size=[height, width])
                elif transform in {"normalize-rgb-imagenet"}:
                    transforms[index] = normalize_rgb_imagenet_transform()
                elif transform in {"normalize-rgb-clip"}:
                    transforms[index] = normalize_rgb_clip_transform()

            elif isinstance(transform, torchvision.transforms.v2._transform.Transform):
                continue
            elif issubclass(transform, torchvision.transforms.v2._transform.Transform):
                transforms[index] = transform()

        return v2.Compose(transforms)

    def _process_split(self, split: str, dataset: DatasetDict):
        if split is None:
            if "train" in dataset:
                return "train"
            else:
                return dataset.keys()[0]
        return split

    def _determine_type_key(self, dataset):
        if self.split is None:
            raise Exception(
                "Calling MirtilloWrapper._determine_type before _process_split is not possible"
            )

        instance = dataset[self.split][0]

        if "text" in instance:
            return "text"

        if "img" in instance:
            return "img"

        if "image" in instance:
            return "image"

    def set_split(self, split: str):
        if split not in self.get_splits():
            raise Exception(
                f"Unknown split was passed. The split must be in {self.get_splits()}."
            )

        self.split = split

    @cache
    def get_length(self):
        return len(self.dataset)

    @cache
    def get_splits(self):
        return self.dataset.keys()

    def __len__(self):
        return self.get_length()

    def __getitem__(self, key: any):
        item = self.dataset[self.split][key]

        x = item[self.type_key]
        if self.transforms:
            x = self.transforms(x)
        return (
            x,
            torch.tensor(item["label"], dtype=torch.long),
        )
