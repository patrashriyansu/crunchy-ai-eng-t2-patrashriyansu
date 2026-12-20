# T2 · EuroSAT CNN interpretation

Variant digit: 6 · Dataset: EuroSAT RGB.

The experiment selects 100 images per class with seed 42 and splits them into 800 training and 200 test images. A small CNN trains from scratch. An ImageNet ResNet-18 supplies frozen features for a linear classifier. A second classifier includes rotated, flipped and brightness-adjusted training images. The test split stays fixed.

## Run

Install `requirements.txt` in a virtual environment. Run `python train.py`. The script downloads EuroSAT RGB and the official PyTorch ResNet-18 weights. Use `--data PATH` to select the cache. Results and images are written to `results/`. The notebook provides an interactive entry point.

The recorded CPU run obtained 63.5% scratch accuracy, 88.0% transfer accuracy and 87.5% augmented transfer accuracy. See the metrics and interpretability report for limits. A GPU was unavailable on the recording machine. The training script now selects CUDA when available. Open experiment.ipynb in Colab, select a GPU runtime and run all cells. Save the resulting notebook output as GPU evidence.

Dataset: https://github.com/phelber/EuroSAT

## Public demo

The public demo runs the saved trained model using NumPy. Training and evaluation scripts remain available locally.

Install `requirements-web.txt` and run `python web_demo.py`. Open port 8000 or the port set by `PORT`.

## Deployment

[Open the public demo](https://crunchy-ai-eng-t2-patrashriyansu.onrender.com)

The completed Colab GPU run is recorded in [GPU_RUN.md](GPU_RUN.md). The controlled replacement experiment is described in [BACKGROUND_STUDY.md](BACKGROUND_STUDY.md).
