# Colab GPU run

The EuroSAT training and evaluation completed on a Tesla T4 in Google Colab. The notebook reported CUDA 13.0 and PyTorch 2.14.1+cu130. The run used 800 training and 200 test images.

`results/gpu_evidence.json` transcribes the CUDA metrics and environment from the Colab output. The scratch CNN scored 63.5%, transfer learning scored 88.0%, and augmented transfer scored 87.5%. The recorded experiment time was 17.13 seconds.

The original GPU-produced metrics, Grad-CAM figure, adversarial comparison, learning curve and checkpoint are saved in `results/gpu/`. The metrics in that folder were checked against the notebook output. The public demo continues to use the CPU checkpoint in `demo_model.npz`.

Open `experiment.ipynb`, select a GPU runtime, and run all cells. The equivalent command is `python gpu_run.py`. This writes fresh metrics, GPU evidence, and model artifacts. GPU results can vary across library versions.

The controlled border study uses the separately saved CPU checkpoint identified by SHA-256 in `results/background_study.json`.
