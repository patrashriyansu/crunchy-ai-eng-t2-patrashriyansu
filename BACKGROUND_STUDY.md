# Controlled border replacement

The experiment holds the central 48 × 48 pixels of each held-out 64 × 64 EuroSAT patch fixed. It replaces the outer eight-pixel border with a border from another held-out image. Each target receives one donor from each class, including a different image of its own class as a control. The same seed and checkpoint are recorded in the result file.

Run `python background_study.py --data PATH` with the EuroSAT cache used by `train.py`. The script writes the paired measurements, summary and examples to `results/`.

## Findings

The saved checkpoint achieved 63.5% accuracy on 200 held-out patches. The study produced 1,800 cross-class replacements and 200 same-class controls. Among the 1,143 cross-class pairs whose original prediction was correct, 119 changed to the donor class (10.4%). The same-class control retained the correct prediction for 86.6% of originally correct targets.

Across all targets, the mean probability assigned to the target class changed by −17.4 percentage points with cross-class borders and +0.35 points with same-class borders. The example figure shows four distinct targets selected for the largest donor-probability increases among donor-class flips. All pairs are available in `results/background_pairs.csv`.

## Interpretation

The intervention shows that changing border pixels can cause a prediction to change while the center stays fixed. A cross-class border can contain genuine evidence for the donor class, and compositing introduces seams. EuroSAT has no foreground masks for these patches. The study therefore cannot establish that the border is semantically irrelevant background or that every original error resulted from a spurious feature.

Dataset attribution and download instructions are in the README.
