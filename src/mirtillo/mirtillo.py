import datasets
from .mirtillo_wrapper import MirtilloWrapper


def mirtillo(key: str):
    return MirtilloWrapper(datasets.load_dataset(key))
