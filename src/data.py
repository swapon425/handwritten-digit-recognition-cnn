"""Step 1: load MNIST (downloads automatically the first time)."""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MEAN, STD = 0.1307, 0.3081  # standard MNIST statistics


def get_loaders(batch_size=64, augment=False, data_dir="data"):
    normalize = transforms.Normalize((MEAN,), (STD,))

    test_tf = transforms.Compose([transforms.ToTensor(), normalize])

    if augment:  # small random shifts/rotations make the model more robust
        train_tf = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_tf = test_tf

    full_train = datasets.MNIST(data_dir, train=True, download=True, transform=train_tf)
    # validation set uses clean (non-augmented) images
    full_val = datasets.MNIST(data_dir, train=True, download=True, transform=test_tf)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=test_tf)

    # 55,000 train / 5,000 validation (same split every time thanks to the seed)
    gen = torch.Generator().manual_seed(42)
    train_idx, val_idx = random_split(range(60000), [55000, 5000], generator=gen)
    train_set = torch.utils.data.Subset(full_train, train_idx.indices)
    val_set = torch.utils.data.Subset(full_val, val_idx.indices)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)
    test_loader = DataLoader(test_set, batch_size=256)
    return train_loader, val_loader, test_loader
