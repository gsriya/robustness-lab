import torch


def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def ece(logits, y, bins=10):
    """Expected calibration error: gap between confidence and accuracy."""
    p = logits.softmax(1)
    conf, pred = p.max(1)
    right = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(conf[m].mean().item() - right[m].mean().item())
    return total


def confused_pairs(logits, y, top=3):
    """Most common (true, predicted) mistakes."""
    pred = logits.argmax(1)
    counts = {}
    for t, p in zip(y.tolist(), pred.tolist()):
        if t != p:
            counts[(t, p)] = counts.get((t, p), 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])[:top]
