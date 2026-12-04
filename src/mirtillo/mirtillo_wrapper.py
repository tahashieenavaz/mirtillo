import torch
from torch.utils.dataset import Dataset
from functools import cache


class MirtilloWrapper(Dataset):
    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    @cache
    def get_length(self):
        return len(self.dataset)

    def __len__(self):
        return self.get_length()

    def __getitem__(self, key: any):
        item = self.dataset[key]
        return (item["img"], torch.tensor(item["label"], dtype=torch.long))
