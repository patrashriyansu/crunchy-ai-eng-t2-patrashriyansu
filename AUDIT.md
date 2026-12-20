# Requirement review

| Requirement | Status | Evidence |
|---|---|---|
| Scratch CNN and transfer learning | Done | train.py, results/metrics.json |
| Augmentation comparison | Done | results/metrics.json |
| Grad-CAM on correct and incorrect predictions | Done | results/gradcam.png |
| Search for wrong-feature dependence | Done for controlled experiment | BACKGROUND_STUDY.md documents 2,000 border replacements and a separate synthetic marker experiment with 1,384 donor-class flips. Natural background causality remains unverified without masks. |
| FGSM and interpretation | Done | results/adversarial.png, INTERPRETABILITY.md |
| Colab GPU run evidence | Done | Tesla T4 CUDA training completed. See results/gpu_evidence.json, results/gpu/ and GPU_RUN.md. |
| Public inference demo | Live on Render | web_demo.py, samples/ |

Status reflects the recorded evidence. See README.md for execution instructions.

Public demo at last verification: https://crunchy-ai-eng-t2-patrashriyansu.onrender.com
