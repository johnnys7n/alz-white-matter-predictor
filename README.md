# Alz Detect

A local Python toolkit for inspecting 2D display images and exploring the behavior of a historical four-class classifier. Use de-identified examples for research and teaching. The classifier has **no verified test accuracy**.

![Alz Detect dashboard showing EfficientNetV2-B1 training accuracy and loss over 37 epochs alongside the MRI experiment controls](docs/alz-detect.png)

## Run locally

Use Python 3.11 from the repository root. The analysis tools work without TensorFlow.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [localhost](http://127.0.0.1:5000). Choose the two samples on the histogram page to compare their intensity distributions. They have different dimensions and no verified spatial relationship, so the comparison page shows a preview only. Choose the same sample twice and confirm alignment for an identity check (SSIM 1).

The original Flask forms can still post to `/contours`. Results now appear in the response. The shared image URL was removed.

## Experiment dashboard

Switch between the full and preliminary runs to inspect accuracy and loss by epoch. The dashboard reads the saved outputs of the reviewed notebook without running any cells. If the notebook changes, review the output structure and digest in `app/notebook.py` before enabling history again.

With the local classifier enabled, select a sample or upload a de-identified image and choose **Run experiment**. The dashboard compares class scores across nine conditions and shows the live scores alongside the ten saved test rows. Choose an attribution method to include a sensitivity map. **Combined report** exports the notebook results and live scores as separate JSON fields. Download numerical attribution arrays separately as NPZ.

The notebook prints only five test labels. Its preliminary training log ends at 40% validation accuracy, while a separate evaluation reports 60%. Neither value measures the saved full model's test performance.

## Command line

```sh
brain_detect inspect sample_data/aging.png
brain_detect histogram sample_data/aging.png --second sample_data/healthy_brain_2.png --output results/hist
brain_detect compare sample_data/aging.png sample_data/aging.png --aligned --output results/identity
```

Use `--aligned` only after verifying slice correspondence and alignment. Commands print JSON. An explicit output directory also receives measurements, PNG plots and applicable floating-point maps in NPZ format. Use separate directories for each run to avoid overwriting previous outputs.

```python
from brain_detect.images import load_image
from brain_detect.histogram import histogram
from brain_detect.similarity import compare_images

image = load_image("sample_data/aging.png")
print(histogram(image).median)
print(compare_images(image, image, aligned=True).score)
```

## Optional classifier

Use a separate environment for the older TensorFlow stack. The model was tested on Apple Silicon. Compatibility elsewhere is unverified.

```sh
python3.11 -m venv .venv-model
source .venv-model/bin/activate
python -m pip install -r requirements.txt -e '.[model]'
brain_detect model setup
brain_detect model check
brain_detect predict sample_data/aging.png
brain_detect explain sample_data/aging.png --method occlusion --output results/occlusion
brain_detect perturb sample_data/aging.png --seed 42 --output results/changes
python app.py
```

Setup resolves the exact Hub module referenced by the HDF5 file and requires internet access on first use. If Python lacks root certificates, use `SSL_CERT_FILE="$(python -m certifi)" brain_detect model setup`. Setup writes a verified local export in `.model/saved`. Subsequent calls reuse it offline. Only load trusted model files. To rebuild, move the existing export aside first.

The CLI also accepts `--method gradient` and `--method integrated`. Read the [methods](docs/methods.md) before interpreting maps. See the [model card](docs/model_card.md) and [limitations](docs/limitations.md).

## Next steps

Explore a Vision Transformer (ViT) as an alternative to the current EfficientNetV2 classifier. A ViT uses self-attention to learn relationships between image patches.

1. **Inspect attention on the two sample images.** Run a pretrained ViT and visualize how attention patterns vary across layers and heads. Check how those patterns change with small shifts in brightness and orientation.
2. **Compare classifiers when labeled MRI data becomes available.** Fine-tune the ViT for the same four classes and evaluate both models on the same held-out patients. Report macro F1, per-class recall and confusion matrices.
3. **Test whether attention tracks model behavior.** Mask high-attention patches and compare the change in class scores with masking randomly chosen patches of the same size. Attention maps alone cannot establish which regions drove a prediction or identify pathology.

## Development

The package in `src/brain_detect` owns computation. The CLI and Flask share report generation. No upload is saved to a public folder. Keep the web app local. Only the model setup command fetches model assets.

```sh
ruff check src tests app app.py
ruff format --check src tests app app.py
mypy src app
pytest -q --cov=brain_detect --cov-branch
```

Model tests skip when dependencies or the export are absent. In the model environment run `MRI_TEST_SETUP=1 pytest -q` to also exercise the Hub recovery path. CI runs the lightweight suite and checks a 90% coverage floor on the image, histogram and similarity modules.
