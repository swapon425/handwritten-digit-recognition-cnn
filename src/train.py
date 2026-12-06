"""Step 3: training loop + experiment tracking.

Examples:
    python src/train.py --model mlp
    python src/train.py --model cnn
    python src/train.py --model cnn --lr 0.01
    python src/train.py --model cnn --augment
"""
import argparse, json, os, time
import torch
import torch.nn as nn

from data import get_loaders
from models import get_model, count_params


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, else just evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--augment", action="store_true")
    args = p.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = f"{args.model}_lr{args.lr}_{'aug' if args.augment else 'noaug'}"
    run_dir = os.path.join("outputs", run_name)
    os.makedirs(run_dir, exist_ok=True)

    train_loader, val_loader, _ = get_loaders(args.batch_size, args.augment)
    model = get_model(args.model).to(device)
    print(f"Run: {run_name} | params: {count_params(model):,} | device: {device}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "config": vars(args), "params": count_params(model)}
    best_val = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        for k, v in zip(["train_loss", "val_loss", "train_acc", "val_acc"],
                        [tr_loss, va_loss, tr_acc, va_acc]):
            history[k].append(v)
        print(f"Epoch {epoch:2d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time()-t0:.1f}s")
        if va_acc > best_val:  # keep the best model
            best_val = va_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))

    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved results to {run_dir}/ (best val acc {best_val:.4f})")


if __name__ == "__main__":
    main()
