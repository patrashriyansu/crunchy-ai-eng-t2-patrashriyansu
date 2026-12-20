# Requirement review

| Requirement | Status | Evidence |
|---|---|---|
| Scratch CNN and transfer learning | Done | train.py, results/metrics.json |
| Augmentation comparison | Done | results/metrics.json |
| Grad-CAM on correct and incorrect predictions | Done | results/gradcam.png |
| Search for wrong-feature dependence | Partial | Border occlusion examined 73 errors. It establishes sensitivity, with background causality still unverified. See INTERPRETABILITY.md. |
| FGSM and interpretation | Done | results/adversarial.png, INTERPRETABILITY.md |
| Colab GPU run evidence | Pending | Recorded run used CPU. GPU device support and a saved GPU run remain necessary. |
| Public inference demo | Prepared | web_demo.py, samples/ |

Status reflects the recorded evidence. See README.md for execution instructions.
