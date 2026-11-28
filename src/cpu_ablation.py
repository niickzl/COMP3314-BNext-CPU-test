"""Small, paper-inspired CIFAR-10 ablation using the original BNext model."""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from bnext import BNext, HardBinaryConv, HardSign


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", choices=("elm-attention", "info-recoupling"),
                        default="elm-attention",
                        help="component to compare (default: elm-attention)")
    parser.add_argument("--data", type=Path, default=Path("datasets/CIFAR10"))
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(n <= 0 or n % 10 for n in (args.train_size, args.val_size, args.test_size)):
        parser.error("Dataset subset sizes must be positive multiples of 10.")
    if args.train_size + args.val_size > 50000 or args.test_size > 10000:
        parser.error("Subset sizes exceed the CIFAR-10 dataset.")
    if args.epochs < 1 or args.batch_size < 2 or args.threads < 1:
        parser.error("Epochs and threads must be positive; batch size must be at least 2.")
    if args.train_size % args.batch_size == 1:
        parser.error("The final training batch would contain one image; choose a different batch size.")
    if not 0 <= args.seed < 2**32 - args.epochs:
        parser.error("The seed plus the number of epochs must be less than 2**32.")
    return args


def balanced_indices(targets, counts, seed):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    groups = [[] for _ in counts]
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(targets == label))
        offset = 0
        for group, count in zip(groups, counts):
            per_class = count // 10
            group.extend(indices[offset:offset + per_class].tolist())
            offset += per_class
    for group in groups:
        rng.shuffle(group)
    return groups


def evaluate(model, loader, criterion):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return {"loss": loss_sum / total, "correct": correct, "total": total,
            "accuracy_percent": 100.0 * correct / total}


def run_variant(name, elm_attention, information_recoupling, args, train_data,
                val_loader, test_loader):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = BNext(num_classes=10, size="tiny", ELM_Attention=elm_attention,
                  Infor_Recoupling=information_recoupling)
    binary_weights = [p for name, p in model.named_parameters()
                      if p.ndimension() == 4 or "binary_conv" in name]
    binary_ids = {id(p) for p in binary_weights}
    other_weights = [p for p in model.parameters() if id(p) not in binary_ids]
    optimizer = torch.optim.AdamW([
        {"params": other_weights, "weight_decay": 1e-3},
        {"params": binary_weights, "weight_decay": 1e-8},
    ], lr=1e-3)
    scheduler = CosineLRScheduler(optimizer, t_initial=args.epochs, warmup_t=5,
                                  lr_min=1e-7, warmup_lr_init=1e-5,
                                  warmup_prefix=True)
    criterion = nn.CrossEntropyLoss()
    history = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        if epoch:
            for module in model.modules():
                if isinstance(module, (HardSign, HardBinaryConv)):
                    module.temperature.mul_(0.9)
        # Isolate sample order and augmentation from model initialization.
        torch.manual_seed(args.seed + epoch)
        generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(train_data, batch_size=args.batch_size,
                                  shuffle=True, num_workers=0, generator=generator)
        scheduler.step(epoch=epoch)
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        validation = evaluate(model, val_loader, criterion)
        record = {"epoch": epoch + 1, "learning_rate": optimizer.param_groups[0]["lr"],
                  "train_loss": train_loss / total, "train_correct": correct,
                  "train_total": total, "train_accuracy_percent": 100.0 * correct / total,
                  "validation": validation}
        history.append(record)
        print(f"{name} epoch {epoch + 1}/{args.epochs}: "
              f"train loss={record['train_loss']:.4f}, "
              f"train accuracy={record['train_accuracy_percent']:.1f}%, "
              f"validation accuracy={validation['accuracy_percent']:.1f}%", flush=True)
    test = evaluate(model, test_loader, criterion)
    elapsed = time.perf_counter() - start
    print(f"{name} test: {test['correct']}/{test['total']} "
          f"({test['accuracy_percent']:.1f}%), {elapsed:.1f}s", flush=True)
    return {"elm_attention": elm_attention,
            "information_recoupling": information_recoupling,
            "parameters": sum(p.numel() for p in model.parameters()),
            "history": history, "test": test, "elapsed_seconds": elapsed}


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    normalize = transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                     std=[0.267, 0.256, 0.276])
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_source = datasets.CIFAR10(root=args.data, train=True, download=True,
                                   transform=train_transform)
    val_source = datasets.CIFAR10(root=args.data, train=True, download=False,
                                 transform=eval_transform)
    test_source = datasets.CIFAR10(root=args.data, train=False, download=False,
                                  transform=eval_transform)
    train_indices, val_indices = balanced_indices(
        train_source.targets, [args.train_size, args.val_size], args.seed)
    test_indices, = balanced_indices(test_source.targets, [args.test_size], args.seed + 1)
    train_data = Subset(train_source, train_indices)
    val_loader = DataLoader(Subset(val_source, val_indices), batch_size=args.batch_size,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(Subset(test_source, test_indices), batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    output = args.output or Path("results") / (
        f"cpu_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"CPU ablation: {args.train_size} training, {args.val_size} validation, "
          f"{args.test_size} test images; {args.epochs} epochs; seed {args.seed}.",
          flush=True)
    if args.ablation == "info-recoupling":
        component = "Info-Recoupling"
        variants = (("with_info_recoupling", True, True),
                    ("without_info_recoupling", True, False))
    else:
        component = "ELM-Attention"
        variants = (("with_elm_attention", True, True),
                    ("without_elm_attention", False, True))
    results = {
        "experiment": f"CIFAR-10 BNext-Tiny {component} ablation",
        "scope": "Small CPU experiment inspired by paper Table 5, not a direct reproduction.",
        "config": {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
                   "threads": args.threads, "device": "cpu",
                   "train_size": args.train_size, "val_size": args.val_size,
                   "test_size": args.test_size, "train_indices": train_indices,
                   "val_indices": val_indices, "test_indices": test_indices},
        "versions": {"python": sys.version, "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "timm": timm.__version__,
                     "numpy": np.__version__},
        "variants": {},
    }
    for name, elm_attention, information_recoupling in variants:
        results["variants"][name] = run_variant(
            name, elm_attention, information_recoupling, args, train_data,
            val_loader, test_loader)
    with output.open("x", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
