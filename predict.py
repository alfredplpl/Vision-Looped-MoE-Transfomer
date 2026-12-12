import argparse
from pathlib import Path

import torch

from data import load_image, normalize
from model import VisionLoopedMoETransformer


def main():
    parser = argparse.ArgumentParser(description="Classify an image on CPU.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/visualatom.pt"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.top_k < 1 or args.threads < 1:
        parser.error("--top-k and --threads must be positive")
    torch.set_num_threads(args.threads)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    classes = checkpoint["classes"]
    with torch.device("meta"):
        model = VisionLoopedMoETransformer(
            len(classes), loops=checkpoint["loops"], model_size=checkpoint.get("model_size", "tiny")
        )
    model.load_state_dict(checkpoint["model"], assign=True)
    del checkpoint
    model.eval()
    with torch.inference_mode():
        logits, _ = model(normalize(load_image(args.image).unsqueeze(0)))
        scores, labels = logits[0].softmax(dim=0).topk(min(args.top_k, len(classes)))
    for score, label in zip(scores.tolist(), labels.tolist()):
        print(f"{classes[label]}\t{score:.4f}")


if __name__ == "__main__":
    main()
