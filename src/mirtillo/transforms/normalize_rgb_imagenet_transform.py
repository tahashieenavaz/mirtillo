from torchvision.transforms import v2


def normalize_rgb_imagenet_transform():
    return v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
