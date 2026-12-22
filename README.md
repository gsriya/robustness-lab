# robustness-lab

A small, fully reproducible lab for answering one question about an AI model:
**where does it fail in real conditions, how badly, and does a fix actually help?**

It trains a PyTorch CNN, hits it with 8 realistic and adversarial conditions,
measures accuracy **and** calibration (is the model honest about its confidence?),
then tests one mitigation (FGSM adversarial training). Every number is a
mean ± std over **5 seeds** on a **fixed test split**, so a difference can be
told apart from run-to-run noise.

The data is scikit-learn's 8x8 handwritten digits (1,797 images, no download),
so the whole experiment runs on a laptop CPU in about 25 seconds.

## Results (5 seeds, 540 test images)

| condition | standard acc | adv-trained acc | standard ECE | adv-trained ECE |
|---|---|---|---|---|
| clean | 0.980 ± 0.003 | 0.984 ± 0.003 | 0.013 ± 0.001 | 0.020 ± 0.006 |
| noise s=0.2 | 0.933 ± 0.008 | 0.964 ± 0.006 | 0.018 ± 0.006 | 0.033 ± 0.006 |
| noise s=0.4 | 0.714 ± 0.020 | 0.808 ± 0.031 | 0.153 ± 0.018 | 0.042 ± 0.014 |
| blur | 0.888 ± 0.020 | 0.890 ± 0.038 | 0.035 ± 0.009 | 0.073 ± 0.026 |
| occlusion 3x3 | 0.706 ± 0.034 | 0.767 ± 0.024 | 0.186 ± 0.033 | 0.100 ± 0.018 |
| rotate 20deg | 0.806 ± 0.012 | 0.839 ± 0.012 | 0.073 ± 0.008 | 0.045 ± 0.005 |
| FGSM e=0.1 | 0.583 ± 0.036 | 0.832 ± 0.013 | 0.260 ± 0.035 | 0.035 ± 0.012 |
| PGD e=0.1 | 0.539 ± 0.041 | 0.806 ± 0.010 | 0.307 ± 0.050 | 0.043 ± 0.011 |
| PGD e=0.2 | 0.014 ± 0.008 | 0.203 ± 0.014 | 0.933 ± 0.018 | 0.590 ± 0.013 |

ECE = expected calibration error (0 = confidence matches accuracy). Raw numbers: `results.json`.

## What I found

1. **98% clean accuracy hides a fragile model.** A pixel change of 0.1 (PGD) drops
   it to 54%, and at 0.2 it is almost always wrong (1.4%).
2. **The dangerous part is confidence, not just errors.** Under PGD e=0.1 the
   standard model's ECE jumps from 0.013 to 0.307: it is wrong *and* sure of it.
   For an operator, that is worse than a model that says "I don't know".
3. **Adversarial training is a real but partial fix.** It lifts PGD e=0.1 accuracy
   from 0.54 to 0.81 and brings ECE back to 0.04, with no loss on clean data.
   It also helps heavy noise, occlusion and rotation.
4. **It is not a free win.** It did nothing for blur (0.888 vs 0.890) and made
   calibration under blur *worse* (0.035 → 0.073), and it still collapses at e=0.2
   (20%). A fix tested only against the attack it was trained on would miss this.
5. **Failures are structured.** Under attack the standard model mostly turns
   9 → 3 (30 of its errors), 1 → 8 and 8 → 9: strokes that a small change can
   close or open. Adversarial training cuts 9 → 3 from 30 to 9.

## Limitations (honest)

- Toy data (8x8 digits). The *method* transfers; the numbers do not.
- One architecture, one mitigation, white-box attacks only.
- Corruptions are simple stand-ins for real sensor effects.

Next steps I'd try: black-box/transfer attacks, temperature scaling as a cheap
calibration fix, and running the same harness on a real vision or signal dataset.

## Run it

```bash
pip install -r requirements.txt
pytest -q                     # 7 tests: attack budgets, corruption ranges, ECE, learning
python -m robustlab           # full experiment, writes results.json (~25 s on CPU)
python -m robustlab --quick   # 2 seeds, 5 epochs (used in CI)
docker build -t robustness-lab . && docker run robustness-lab
```

## Layout

- `robustlab/data.py`: fixed, stratified train/test split
- `robustlab/attacks.py`: FGSM and PGD (L-infinity, budget enforced)
- `robustlab/corruptions.py`: Gaussian noise, blur, occlusion, rotation
- `robustlab/metrics.py`: accuracy, expected calibration error, confusion pairs
- `robustlab/train.py`: standard and FGSM adversarial training
- `robustlab/__main__.py`: the controlled experiment (2 methods × 5 seeds × 9 conditions)

Built by [Sriya Gurrawar](https://github.com/gsriya), MSc Cloud Computing, University of East London.
