"""Grad-CAM overlays for the fine-tuned DenseNet-121."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .dataset import default_transforms


def make_cam(model: torch.nn.Module):
    # DenseNet-121's last conv block.
    target_layers = [model.features[-1]]
    return GradCAM(model=model, target_layers=target_layers)


def overlay(model, pil_img: Image.Image, class_idx: int, device: str = "cpu") -> np.ndarray:
    tf = default_transforms(train=False)
    x = tf(pil_img.convert("L")).unsqueeze(0).to(device)
    cam = make_cam(model)
    grayscale = cam(input_tensor=x, targets=[ClassifierOutputTarget(class_idx)])[0]
    rgb = np.array(pil_img.convert("RGB").resize((grayscale.shape[1], grayscale.shape[0]))) / 255.0
    return show_cam_on_image(rgb, grayscale, use_rgb=True)
