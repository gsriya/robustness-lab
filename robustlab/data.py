import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load(seed=0):
    """8x8 handwritten digits (ships with scikit-learn, no download)."""
    d = load_digits()
    x = torch.tensor(d.images / 16.0, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(d.target)
    # fixed test split so every seed is scored on the same images
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=0, stratify=y)
    return xtr, ytr, xte, yte
