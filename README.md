# Explainable Chest X-Ray Triage

Biostatistics 212B — individual extra-credit project.

A small web app that classifies chest X-rays for selected pathologies and
shows *where* the model looked (Grad-CAM) plus *how confident* it is
(calibration, bootstrapped CIs, optional MC-dropout uncertainty).

**Not for clinical use.** Trained on public research data with known biases.

## Project layout

```
cxr-triage/
├── data/          # raw + processed datasets (gitignored)
├── notebooks/     # exploration, training, evaluation notebooks
├── src/           # reusable code: dataset, model, train, eval, gradcam
├── app/           # Gradio app (deploys to Hugging Face Spaces)
├── outputs/       # trained model weights, plots, metrics
└── reports/       # final write-up
```

## Plan

1. Subset NIH ChestX-ray14, focus on 2–3 labels (pneumonia, cardiomegaly, effusion).
2. Fine-tune DenseNet-121 (TorchXRayVision weights) on Colab free GPU.
3. Evaluate: AUC + bootstrapped 95% CI, calibration plot + Brier score, decision-curve analysis.
4. Grad-CAM overlay on a held-out set.
5. Gradio app → deploy to Hugging Face Spaces.

## Status

- [ ] Data download script
- [ ] Baseline model training
- [ ] Evaluation + calibration
- [ ] Grad-CAM
- [ ] Gradio app
- [ ] HF Spaces deployment
- [ ] Final report
