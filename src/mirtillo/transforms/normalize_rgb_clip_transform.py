from torchvision.transforms import v2


def normalize_rgb_clip_transform():
    return v2.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711],
    )
