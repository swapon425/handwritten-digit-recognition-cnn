"""Step 4: compare all runs (loss + accuracy curves)."""
import glob, json, os
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for path in sorted(glob.glob("outputs/*/history.json")):
    name = os.path.basename(os.path.dirname(path))
    h = json.load(open(path))
    ep = range(1, len(h["val_loss"]) + 1)
    axes[0].plot(ep, h["train_loss"], "--", label=f"{name} train")
    axes[0].plot(ep, h["val_loss"], label=f"{name} val")
    axes[1].plot(ep, h["val_acc"], label=name)

axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
axes[1].set_ylim(0.95, 1.0)
axes[0].legend(fontsize=6); axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig("outputs/curves.png", dpi=150)
print("Saved outputs/curves.png")
