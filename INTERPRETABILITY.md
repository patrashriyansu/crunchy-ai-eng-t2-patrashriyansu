# Interpretability

The recorded scratch CNN misclassified 73 of 200 held-out images. `results/gradcam.png` shows four errors and four correct predictions. Grad-CAM weights the last convolutional activations by gradients of the predicted class score.

The four error maps placed approximately 41%, 35%, 40% and 37% of their heat in the outer eight-pixel border. The border covers about 44% of the image area. A border-occlusion search examined all 73 errors. In the most sensitive case, masking the border reduced the original Forest logit by 7.81 and changed the prediction to River. This suggests sensitivity to edge information. The border can contain the target land cover, and masking introduces an artificial pattern. A controlled background replacement experiment would be needed to isolate a wrong-feature cause.

The FGSM example in `results/adversarial.png` changes the prediction from SeaLake to Forest at an L-infinity perturbation of approximately 0.01 on the [0, 1] pixel scale. The images are small enough that this perturbation is hard to see in the displayed pair.

I would avoid deployment for consequential land-use decisions without geographically separated evaluation, calibration and robustness tests. The random split may contain nearby satellite patches and the small sample gives uncertain class-level results.

The controlled replacement study in [BACKGROUND_STUDY.md](BACKGROUND_STUDY.md) keeps each center fixed and compares cross-class borders with same-class controls. It measures the effect of changing border pixels. The semantic role of those pixels remains uncertain.
