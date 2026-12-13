"""Reference Otsu grid and frozen UNI v1 extraction for a single WSI."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import openslide
import timm
import torch
from PIL import Image
from torchvision import transforms

SIZE = 224


def tissue_mask(rgb):
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    smooth = cv2.medianBlur(saturation, 7)
    _, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((20, 20), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(closed)
    for contour in contours:
        if cv2.contourArea(contour) >= 1000:
            cv2.drawContours(mask, [contour], 0, 1, cv2.FILLED)
    return mask


def grid(slide, power=None, coverage=0.8, thumbnail_size=4096):
    """Return level-0 top-left coordinates and sampling geometry for 5x."""
    power = float(power or slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, 0))
    if not math.isfinite(power) or power < 5:
        raise ValueError("Supply a verified level-0 --power of at least 5")
    if not 0 <= coverage < 1:
        raise ValueError("Coverage must be in [0, 1)")
    w, h = slide.dimensions
    footprint = round(SIZE * power / 5)
    level = slide.get_best_level_for_downsample(power / 5)
    read_size = round(footprint / slide.level_downsamples[level])
    mask = tissue_mask(np.asarray(slide.get_thumbnail((thumbnail_size, thumbnail_size)).convert("RGB")))
    mh, mw = mask.shape
    points = []
    for x in range(0, w - footprint + 1, footprint):
        for y in range(0, h - footprint + 1, footprint):
            left, right = round(x * mw / w), round((x + footprint) * mw / w)
            top, bottom = round(y * mh / h), round((y + footprint) * mh / h)
            region = mask[top:bottom, left:right]
            if region.size and region.mean() > coverage:
                points.append((x, y))
    if not points:
        raise ValueError("No complete tissue patches. Check power, mask and tissue coverage.")
    return points, level, read_size


def load_uni(weights, device):
    encoder = timm.create_model("vit_large_patch16_224", img_size=SIZE, patch_size=16,
                                init_values=1e-5, num_classes=0, dynamic_img_size=True)
    encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return encoder.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode(slide, geometry, encoder, device, batch_size):
    points, level, size = geometry
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    outputs = []
    for start in range(0, len(points), batch_size):
        tiles = []
        for point in points[start:start + batch_size]:
            image = slide.read_region(point, level, (size, size)).convert("RGB")
            if size != SIZE:
                image = image.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
            tiles.append(transform(image))
        outputs.append(encoder(torch.stack(tiles).to(device)).float().cpu())
    bag = torch.cat(outputs)
    if bag.shape != (len(points), 1024) or not torch.isfinite(bag).all():
        raise ValueError("Expected finite UNI v1 embeddings of width 1024")
    return bag


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slide", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True, help="Local authorized UNI v1 state dict")
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument("--power", type=float, help="Override verified objective magnification at level 0")
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / (args.slide.stem + ".pt")
    if path.exists():
        raise FileExistsError(path)
    with openslide.OpenSlide(str(args.slide)) as slide:
        geometry = grid(slide, args.power, args.coverage)
        bag = encode(slide, geometry, load_uni(args.weights, args.device), args.device, args.batch_size)
    with path.open("xb") as handle:
        torch.save({"features": bag, "coords": torch.tensor(geometry[0])}, handle)
    print(path, tuple(bag.shape))


if __name__ == "__main__":
    main()
