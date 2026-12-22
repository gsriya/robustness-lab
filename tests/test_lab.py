import torch
from robustlab.attacks import fgsm, pgd
from robustlab.corruptions import blur, noise, occlude, rotate
from robustlab.data import load
from robustlab.metrics import accuracy, confused_pairs, ece
from robustlab.train import train

xtr, ytr, xte, yte = load()


def test_data_shapes():
    assert xtr.shape[1:] == (1, 8, 8) and xte.min() >= 0 and xte.max() <= 1
    assert len(xtr) + len(xte) == 1797


def test_corruptions_keep_shape_and_range():
    g = torch.Generator().manual_seed(0)
    for out in [noise(xte, 0.3, g), blur(xte), occlude(xte, 3, g), rotate(xte, 20)]:
        assert out.shape == xte.shape
        assert out.min() >= 0 and out.max() <= 1.0001


def test_rotate_zero_is_identity():
    assert torch.allclose(rotate(xte[:5], 0), xte[:5], atol=1e-5)


def test_attacks_stay_in_budget():
    m = train(xtr, ytr, seed=0, epochs=2)
    for adv in [fgsm(m, xte, yte, 0.1), pgd(m, xte, yte, 0.1, steps=3)]:
        assert (adv - xte).abs().max() <= 0.1 + 1e-6
        assert adv.min() >= 0 and adv.max() <= 1


def test_model_learns_and_attack_hurts():
    m = train(xtr, ytr, seed=0, epochs=5)
    adv = pgd(m, xte, yte, 0.2)
    with torch.no_grad():
        clean = accuracy(m(xte), yte)
        attacked = accuracy(m(adv), yte)
    assert clean > 0.9
    assert attacked < clean - 0.2


def test_ece_perfect_and_wrong():
    y = torch.tensor([0, 1, 2])
    sure_right = torch.eye(3) * 50
    assert ece(sure_right, y) < 1e-6
    sure_wrong = torch.eye(3)[[1, 2, 0]] * 50
    assert ece(sure_wrong, y) > 0.99


def test_confused_pairs():
    y = torch.tensor([3, 3, 5])
    logits = torch.eye(10)[[8, 8, 5]]
    assert confused_pairs(logits, y) == [((3, 8), 2)]
