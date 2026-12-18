# Demo — Colorectal Tissue Classifier

Gradio app for the best model of this project: ResNet-18 (ImageNet-pretrained), fine-tuned at
128×128 with geometric + HED stain augmentation (test accuracy 95.2% on the independent cohort).

For each H&E patch it shows:

- **Class probabilities** for the 9 tissue types.
- **Grad-CAM heatmap** of the regions that most influenced the prediction (coarse: 4×4 grid at
  the last layer for 128×128 inputs).
- **Triage flag:** predictions below 0.98 confidence are marked for referral to a pathologist.
  On the test set, this threshold covers ~90% of patches at ~98.3% accuracy
  (see `notebooks/06_error_analysis.ipynb`).

## Run

The model weights (`model.pt`, 44.8 MB) are not stored in the repository.

**On Colab (recommended):** run `notebooks/07_demo.ipynb`. It exports `model.pt` and one test
example per class from the training checkpoint on Google Drive, writes `app.py`, and launches
the app with a public `gradio.live` link.

**Locally:** place `model.pt` (and optionally an `examples/` folder with files named
`<class index>_<code>.png`, e.g. `0_ADI.png`) next to `app.py`, then:

```bash
pip install -r requirements.txt
python app.py
```

Input patches should be colorectal H&E tissue at roughly 0.5 µm/pixel; non-square images are
centre-cropped and resized to 128×128.

For research and education only — not for clinical use.
