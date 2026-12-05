from torchvision.transforms import v2


def normalize_gray_transform(mean: float, std: float):
    return v2.Normalize(mean=[mean], std=[std])
