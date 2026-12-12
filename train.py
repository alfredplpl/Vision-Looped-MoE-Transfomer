import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import DEFAULT_DATA_ROOT, normalize, split_visual_atom
from model import MODEL_SIZES, VisionLoopedMoETransformer


def run_epoch(model, loader, device, amp, optimizer=None, log_every=100):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device, dtype=torch.long)
    total_examples = 0
    started = monotonic()
    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(loader, start=1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, balance_loss = model(normalize(images))
                loss = nn.functional.cross_entropy(logits, labels)
            if training:
                (loss + 0.01 * balance_loss).backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.detach() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum()
            total_examples += labels.size(0)
            if training and step % log_every == 0:
                mean_loss = total_loss.item() / total_examples
                rate = total_examples / (monotonic() - started)
                print(f"  {step}/{len(loader)} batches | loss={mean_loss:.4f} | "
                      f"{rate:.0f} images/s", flush=True)
    return total_loss.item() / total_examples, total_correct.item() / total_examples


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        with temporary_path.open("wb") as stream:
            torch.save(checkpoint, stream)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Vision Looped MoE Transformer on CUDA.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/visualatom.pt"))
    parser.add_argument("--epochs", type=int, default=30, help="Total target number of epochs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads in the main process")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader worker processes")
    parser.add_argument("--device", default="cuda:0", help="CUDA device, for example cuda:0")
    parser.add_argument("--fp32", action="store_true", help="Disable automatic BF16 mixed precision")
    parser.add_argument("--resume", type=Path, help="Resume from the last completed epoch")
    parser.add_argument("--model-size", choices=MODEL_SIZES, default="100m")
    parser.add_argument("--loops", type=int, default=3, help="Applications of the shared block")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-classes", type=int, help="Use the first N classes in sorted order")
    parser.add_argument("--max-images-per-class", type=int, help="Sample up to N images per class")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.loops, args.log_every) < 1:
        parser.error("epochs, batch size, threads, loops and log interval must be positive")
    if args.workers < 0 or not 0 < args.lr < float("inf") or not 0 < args.val_fraction < 1:
        parser.error("workers must be nonnegative, lr positive and finite, and val-fraction in (0, 1)")
    if args.max_classes is not None and args.max_classes < 2:
        parser.error("--max-classes must be at least 2")
    if args.max_images_per_class is not None and args.max_images_per_class < 2:
        parser.error("--max-images-per-class must be at least 2")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("Training requires a CUDA device and a CUDA-enabled PyTorch installation.")
    torch.cuda.set_device(device)
    amp = not args.fp32 and torch.cuda.is_bf16_supported(including_emulation=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    try:
        classes, train_data, val_data = split_visual_atom(
            args.data_root, args.val_fraction, args.seed, args.max_classes, args.max_images_per_class
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if len(classes) < 2:
        raise SystemExit("At least two classes are required for classification.")
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "persistent_workers": args.workers > 0,
        "pin_memory": True,
    }
    shuffle_generator = torch.Generator()
    sampler = torch.utils.data.RandomSampler(train_data, generator=shuffle_generator)
    train_loader = DataLoader(train_data, sampler=sampler, **loader_options)
    val_loader = DataLoader(val_data, **loader_options)
    model = VisionLoopedMoETransformer(len(classes), loops=args.loops, model_size=args.model_size)
    model = model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    split = {
        "root": str(args.data_root.resolve()),
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "max_classes": args.max_classes,
        "max_images_per_class": args.max_images_per_class,
        "sizes": [len(train_data), len(val_data)],
    }
    start_epoch = 1
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (checkpoint.get("split"), checkpoint["classes"], checkpoint["loops"],
            checkpoint.get("model_size", "tiny")) != (
            split, classes, args.loops, args.model_size
        ):
            raise SystemExit("Resume requires the same dataset split, model size, and loop count.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        if start_epoch > args.epochs:
            print(f"Already completed {checkpoint['epoch']} epochs in {args.resume}")
            return

    parameters = sum(parameter.numel() for parameter in model.parameters())
    precision = "BF16 mixed precision" if amp else "FP32"
    print(f"{torch.cuda.get_device_name(device)} | {precision} | {args.model_size} | "
          f"{parameters:,} parameters | {len(classes):,} classes | "
          f"{len(train_data):,} train / {len(val_data):,} validation images", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
        shuffle_generator.manual_seed(args.seed + epoch)
        train_loss, train_accuracy = run_epoch(
            model, train_loader, device, amp, optimizer, args.log_every
        )
        val_loss, val_accuracy = run_epoch(model, val_loader, device, amp)
        print(f"Epoch {epoch}/{args.epochs} | train loss={train_loss:.4f} acc={train_accuracy:.2%} | "
              f"val loss={val_loss:.4f} acc={val_accuracy:.2%}", flush=True)
        save_checkpoint(args.output, {
            "model": model.state_dict(),
            "model_size": args.model_size,
            "classes": classes,
            "loops": args.loops,
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "split": split,
        })
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
