import torch
from torch.utils.dataset import Dataset


class MirtilloWrapper(Dataset):
    def __init__(self, dataset: Dataset):
        self.dataset = dataset
