import torch
import torch.nn.functional as F
from .attacks import fgsm
from .model import small_cnn


def train(xtr, ytr, seed, epochs=15, adv_eps=0.0):
    """Train the CNN. adv_eps > 0 mixes in FGSM examples (adversarial training)."""
    torch.manual_seed(seed)
    model = small_cnn()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 64):
            idx = perm[i:i + 64]
            x, y = xtr[idx], ytr[idx]
            if adv_eps > 0:
                model.eval()
                x = torch.cat([x, fgsm(model, x, y, adv_eps)])
                y = torch.cat([y, y])
            model.train()
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model
