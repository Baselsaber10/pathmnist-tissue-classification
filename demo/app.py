"""Gradio demo: colorectal cancer tissue classification (PathMNIST+, 9 classes).

Model: ResNet-18 (ImageNet-pretrained), fine-tuned at 128x128 with geometric + HED stain
augmentation. Shows class probabilities, a Grad-CAM heatmap and a confidence-based
triage flag. For research and education only, not for clinical use.
"""
import glob
import os

import gradio as gr
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet18

IMG_SIZE = 128
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Confidence threshold for automatic classification. On the test set, classifying only
# patches above this threshold covers ~90% of patches at ~98.3% accuracy.
REFER_THRESHOLD = 0.98

CLASSES = [
    ("ADI", "Adipose tissue", "Fat cells: large empty spaces separated by thin membranes."),
    ("BACK", "Background", "No tissue: glass or empty slide area."),
    ("DEB", "Debris / necrosis", "Dead tissue and fragments of broken cells."),
    ("LYM", "Lymphocytes", "Immune cells: small, dense, dark round nuclei."),
    ("MUC", "Mucus", "Pale, wispy mucin with few cells."),
    ("MUS", "Smooth muscle", "Parallel pink fibres with elongated nuclei."),
    ("NORM", "Normal colon mucosa", "Organized glands (crypts) with goblet cells."),
    ("STR", "Cancer-associated stroma", "Connective tissue around the tumour; irregular fibres."),
    ("TUM", "Colorectal adenocarcinoma epithelium", "Tumour glands with crowded, dark, disorganized nuclei."),
]
LABELS = [f"{name} ({code})" for code, name, _ in CLASSES]

HERE = os.path.dirname(os.path.abspath(__file__))

model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(os.path.join(HERE, "model.pt"), map_location="cpu", weights_only=True))
model.eval()


def preprocess(image):
    """PIL image -> (uint8 128x128x3 array, normalized 1x3x128x128 tensor). Centre-crops to a square."""
    image = image.convert("RGB")
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    image = image.crop((left, top, left + side, top + side))
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
    arr = np.array(image, dtype=np.uint8)
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return arr, (x - MEAN) / STD


def forward_with_features(x):
    """ResNet-18 forward pass that also returns the last convolutional feature maps."""
    m = model
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    x = m.layer3(m.layer2(m.layer1(x)))
    feats = m.layer4(x)
    logits = m.fc(torch.flatten(m.avgpool(feats), 1))
    return feats, logits


def grad_cam(x):
    """Probabilities and a Grad-CAM map (128x128, 0-1) for the predicted class."""
    feats, logits = forward_with_features(x)
    feats.retain_grad()
    pred = int(logits.argmax(dim=1))
    model.zero_grad(set_to_none=True)
    logits[0, pred].backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feats).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    cam = cam[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    probs = logits.softmax(dim=1)[0].detach().numpy()
    return probs, cam, pred


def overlay(arr, cam, alpha=0.45, display_size=384):
    """Blend a jet-coloured heatmap over the image and upscale for display."""
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    blended = (1 - alpha) * (arr / 255.0) + alpha * heat
    img = Image.fromarray((blended * 255).astype(np.uint8))
    return img.resize((display_size, display_size), Image.Resampling.BICUBIC)


def classify(image):
    if image is None:
        return None, None, "Upload an H&E patch or pick an example."
    arr, x = preprocess(image)
    probs, cam, pred = grad_cam(x)
    conf = float(probs[pred])
    code, name, description = CLASSES[pred]

    if conf >= REFER_THRESHOLD:
        triage = f"**High confidence ({conf:.1%})** — suitable for automatic classification."
    else:
        triage = f"**Low confidence ({conf:.1%})** — refer this patch to a pathologist."

    summary = (
        f"### Prediction: {name} ({code})\n"
        f"{description}\n\n"
        f"{triage}\n\n"
        f"The heatmap (Grad-CAM) highlights the regions that most influenced the prediction. "
        f"It is coarse (4×4 grid at the last layer)."
    )
    label_probs = {LABELS[i]: float(p) for i, p in enumerate(probs)}
    return label_probs, overlay(arr, cam), summary


def example_label(path):
    """Example files are named '<class index>_<code>.png'; return the true class name."""
    idx = int(os.path.basename(path).split("_")[0])
    code, name, _ = CLASSES[idx]
    return f"{name} ({code})"


examples = sorted(glob.glob(os.path.join(HERE, "examples", "*.png")))

with gr.Blocks(title="Colorectal Tissue Classifier") as demo:
    gr.Markdown(
        "# Colorectal Cancer Tissue Classifier\n"
        "Classifies an H&E-stained histology patch into one of 9 tissue types "
        "(PathMNIST+ / NCT-CRC-HE-100K). ResNet-18 fine-tuned at 128×128 — "
        "test accuracy 95.2% on an independent patient cohort (CRC-VAL-HE-7K).\n\n"
        "Best results with square patches of colorectal tissue at roughly 0.5 µm/pixel "
        "(about 112 µm across). **For research and education only — not for clinical use.**"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="H&E patch")
            btn = gr.Button("Classify", variant="primary")
            if examples:
                gr.Examples(examples=examples, inputs=inp,
                            example_labels=[example_label(p) for p in examples],
                            label="Test-set examples (true class shown) — click one to classify it")
        with gr.Column():
            out_summary = gr.Markdown()
            out_label = gr.Label(num_top_classes=5, label="Class probabilities")
            out_cam = gr.Image(label="Grad-CAM", type="pil")
    btn.click(classify, inputs=inp, outputs=[out_label, out_cam, out_summary])
    inp.change(classify, inputs=inp, outputs=[out_label, out_cam, out_summary])

if __name__ == "__main__":
    demo.launch()
