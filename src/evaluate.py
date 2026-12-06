"""Step 5: test accuracy, confusion matrix, misclassified digits.

Example:
    python src/evaluate.py --run cnn_lr0.001_aug
"""
import argparse, os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from data import get_loaders, MEAN, STD
from models import get_model

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="folder name inside outputs/")
args = p.parse_args()

run_dir = os.path.join("outputs", args.run)
model = get_model(args.run.split("_")[0])
model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu"))
model.eval()

_, _, test_loader = get_loaders()
preds, labels, images = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        preds.append(model(x).argmax(1)); labels.append(y); images.append(x)
preds, labels, images = torch.cat(preds), torch.cat(labels), torch.cat(images)

print(f"Test accuracy: {(preds == labels).float().mean():.4f}")

# Confusion matrix
cm = confusion_matrix(labels.numpy(), preds.numpy())
ConfusionMatrixDisplay(cm).plot(cmap="Blues", colorbar=False)
plt.title(f"Confusion matrix - {args.run}")
plt.savefig(os.path.join(run_dir, "confusion_matrix.png"), dpi=150)
plt.close()

# Misclassified digits (first 25)
wrong = (preds != labels).nonzero().flatten()[:25]
fig, axes = plt.subplots(5, 5, figsize=(8, 8))
for ax, i in zip(axes.flat, wrong):
    img = images[i, 0] * STD + MEAN  # undo normalisation
    ax.imshow(img, cmap="gray")
    ax.set_title(f"true {labels[i].item()} / pred {preds[i].item()}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(run_dir, "misclassified.png"), dpi=150)
print(f"Saved plots to {run_dir}/")
