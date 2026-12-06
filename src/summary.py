import glob, json, os
for p in sorted(glob.glob("outputs/*/history.json")):
    h = json.load(open(p))
    print(f"{os.path.basename(os.path.dirname(p)):22s} params {h['params']:>8,}  best val acc {max(h['val_acc']):.4f}")