import torch
import torchvision
from torchvision.transforms import v2
from typing import Optional
from datasets.dataset_dict import DatasetDict
from functools import cache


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

        if transforms is not None:
            for index, transform in enumerate(transforms):
                if isinstance(transform, str):
                    if transform in {"totensor", "tensor", "to-tensor", "to_tensor"}:
                        transforms[index] = v2.Compose(
                            [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
                        )
                    elif transform in {"normalize-gray"}:
                        transforms[index] = v2.Normalize(mean=[0.5], std=[0.5])
                    elif transform in {"normalize-rgb"}:
                        transforms[index] = v2.Normalize(
                            mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
                        )
                    elif transform in {"normalize-rgb-imagenet"}:
                        transforms[index] = v2.Normalize(
                            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                        )
                    elif transform in {"normalize-rgb-clip"}:
                        transforms[index] = v2.Normalize(
                            mean=[0.48145466, 0.4578275, 0.40821073],
                            std=[0.26862954, 0.26130258, 0.27577711],
                        )

                elif isinstance(
                    transform, torchvision.transforms.v2._transform.Transform
                ):
                    transforms[index] = transform
                elif issubclass(
                    transform, torchvision.transforms.v2._transform.Transform
                ):
                    transforms[index] = transform()
        if transforms:
            self.transforms = torchvision.transforms.v2.Compose(transforms)
        else:
            self.transforms = None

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

    @cache
    def get_length(self):
        return len(self.dataset)

    @cache
    def get_splits(self):
        return self.dataset.keys()

    def set_split(self, split: str):
        if split not in self.get_splits():
            raise Exception(
                f"Unknown split was passed. The split must be in {self.get_splits()}."
            )

        self.split = split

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
