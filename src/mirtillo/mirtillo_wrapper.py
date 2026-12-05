import torch
from datasets.dataset_dict import DatasetDict
from torch.utils.data import Dataset
from functools import cache


class MirtilloWrapper(Dataset):
    def __init__(self, dataset: DatasetDict, split: str = None):
        self.dataset = dataset
        self.split = self._process_split(split=split, dataset=dataset)
        self.type_key = self._determine_type_key(dataset=dataset)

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

    def __len__(self):
        return self.get_length()

    def __getitem__(self, key: any):
        item = self.dataset[self.split][key]
        return (item[self.type_key], torch.tensor(item["label"], dtype=torch.long))
