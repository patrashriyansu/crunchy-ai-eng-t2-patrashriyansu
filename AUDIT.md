# Requirement review

| Requirement | Status | Evidence |
|---|---|---|
| Scratch CNN and transfer learning | Done | train.py, results/metrics.json |
| Augmentation comparison | Done | results/metrics.json |
| Grad-CAM on correct and incorrect predictions | Done | results/gradcam.png |
| Search for wrong-feature dependence | Partial | Border occlusion examined 73 errors. It establishes sensitivity, with background causality still unverified. See INTERPRETABILITY.md. |
| FGSM and interpretation | Done | results/adversarial.png, INTERPRETABILITY.md |
| Colab GPU run evidence | Pending | Recorded run used CPU. CUDA support and experiment.ipynb are ready. A saved GPU run remains necessary. |
| Public inference demo | Live on Render | web_demo.py, samples/ |

Status reflects the recorded evidence. See README.md for execution instructions.

Public demo at last verification: https://crunchy-ai-eng-t2-patrashriyansu.onrender.com
