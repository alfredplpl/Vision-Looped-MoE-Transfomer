import argparse
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch

from data import load_image, normalize, split_visual_atom
from model import IMAGE_SIZE, VisionLoopedMoETransformer


def main():
    parser = argparse.ArgumentParser(description="Measure model load and single-image CPU inference.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Override the dataset path in the checkpoint")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--images", type=int, default=100, help="Number of timed images")
    parser.add_argument("--warmup", type=int, default=10, help="Number of untimed warm-up images")
    parser.add_argument("--seed", type=int, default=30, help="Seed for sampling validation images")
    args = parser.parse_args()
    if args.threads < 1 or args.images < 1 or args.warmup < 0:
        parser.error("--threads and --images must be positive, and --warmup must be nonnegative")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint is not a file: {args.checkpoint}")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    started = perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    classes = checkpoint["classes"]
    epoch = checkpoint["epoch"]
    split = checkpoint.get("split")
    if split is None:
        parser.error("The checkpoint must include its training and validation split settings")
    with torch.device("meta"):
        model = VisionLoopedMoETransformer(
            len(classes), loops=checkpoint["loops"], model_size=checkpoint.get("model_size", "tiny")
        )
    # Copy the mapped weights into CPU memory before timing any forward passes.
    model.to_empty(device="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    del checkpoint
    load_seconds = perf_counter() - started

    data_root = args.data_root if args.data_root is not None else Path(split["root"])
    try:
        names, train, validation = split_visual_atom(
            data_root, split["val_fraction"], split["seed"],
            split["max_classes"], split["max_images_per_class"],
        )
    except ValueError as error:
        parser.error(str(error))
    if names != classes or [len(train), len(validation)] != split["sizes"]:
        parser.error("Dataset classes or split sizes differ from the checkpoint")
    del train

    total_images = args.warmup + args.images
    if total_images > len(validation):
        parser.error(f"Requested {total_images} images, but only {len(validation)} are available")
    samples = Random(args.seed).sample(validation.samples, total_images)
    tensors = [normalize(load_image(path).unsqueeze(0)) for path, _ in samples]

    latencies = []
    with torch.inference_mode():
        for images in tensors[:args.warmup]:
            model(images)
        for images in tensors[args.warmup:]:
            started = perf_counter()
            model(images)
            latencies.append(perf_counter() - started)

    print(f"Checkpoint epoch: {epoch}")
    print(f"CPU threads: {args.threads}, input: {IMAGE_SIZE}x{IMAGE_SIZE}, batch size: 1")
    print(f"Warm-up images: {args.warmup}, timed images: {args.images}")
    print(f"Model load time: {load_seconds:.3f} s")
    print(f"Mean CPU inference time: {mean(latencies) * 1000:.2f} ms/image")


if __name__ == "__main__":
    main()
