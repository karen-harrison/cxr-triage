"""Gradio app: upload a chest X-ray, get per-label probabilities + Grad-CAM.

Run locally:
    python app/app.py

Deploys to Hugging Face Spaces: copy this file plus src/ and requirements.txt
into a new Space (SDK: gradio).
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import LABELS, OUTPUT_DIR
from src.dataset import default_transforms
from src.gradcam import overlay
from src.model import build_model, load_weights

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = load_weights(build_model(), OUTPUT_DIR / "best.pt").to(DEVICE)
TF = default_transforms(train=False)

DISCLAIMER = (
    "**Research demo only — not for clinical use.** "
    "Trained on a small subset of NIH ChestX-ray14, which has known dataset biases."
)


def predict(image: Image.Image, focus_label: str):
    if image is None:
        return {}, None
    x = TF(image.convert("L")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.sigmoid(MODEL(x))[0].cpu().numpy()
    scores = {lab: float(probs[i]) for i, lab in enumerate(LABELS)}
    cam_img = overlay(MODEL, image, LABELS.index(focus_label), device=DEVICE)
    return scores, cam_img


with gr.Blocks(title="Explainable Chest X-Ray Triage") as demo:
    gr.Markdown("# Explainable Chest X-Ray Triage")
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Chest X-ray")
            focus = gr.Dropdown(choices=LABELS, value=LABELS[0], label="Heatmap for label")
            btn = gr.Button("Analyze", variant="primary")
        with gr.Column():
            scores = gr.Label(num_top_classes=len(LABELS), label="Predicted probabilities")
            cam = gr.Image(label="Grad-CAM overlay")
    btn.click(predict, inputs=[inp, focus], outputs=[scores, cam])

if __name__ == "__main__":
    demo.launch()
