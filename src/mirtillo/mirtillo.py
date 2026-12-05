import datasets
from .mirtillo_wrapper import MirtilloWrapper
from .mirtillo_key import MirtilloKey


def mirtillo(key: str, *args, **kwargs):
    processed_key = MirtilloKey(key).process()
    return MirtilloWrapper(datasets.load_dataset(processed_key), *args, **kwargs)
