import math
import torch
import torch.nn.functional as F


def noise(x, sigma, gen=None):
    return (x + sigma * torch.randn(x.shape, generator=gen)).clamp(0, 1)


def blur(x):
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16
    return F.conv2d(x, k.view(1, 1, 3, 3), padding=1)


def occlude(x, size=3, gen=None):
    """Black out one random size x size square per image."""
    x = x.clone()
    n, _, h, w = x.shape
    r = torch.randint(0, h - size + 1, (n,), generator=gen)
    c = torch.randint(0, w - size + 1, (n,), generator=gen)
    for i in range(n):
        x[i, :, r[i]:r[i] + size, c[i]:c[i] + size] = 0
    return x


def rotate(x, degrees):
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]], dtype=x.dtype)
    grid = F.affine_grid(theta.expand(x.size(0), 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)
