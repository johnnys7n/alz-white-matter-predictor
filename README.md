# Alz Detect

I started Alz Detect to explore a question about Alzheimer's disease. Could a neural network distinguish stages of dementia from brain MRI images, and would the regions it relied on correspond to structural differences in white matter?

The [experiment dashboard](#experiment-dashboard) brings together my original training notebook, a four-class image classifier and tools for comparing MRI slices. You can [run it locally](#run-locally) with the two included examples. Use de-identified images for research and teaching only.

![Alz Detect dashboard showing EfficientNetV2-B1 training accuracy and loss over 37 epochs alongside the MRI experiment controls](docs/alz-detect.png)

## Scientific background

[Magnetic resonance imaging (MRI)](https://www.mayoclinic.org/tests-procedures/mri/about/pac-20384768) uses a magnetic field and radio waves to produce detailed images of structures inside the body. I was interested in how we could study the brain noninvasively, particularly the connections between different regions.

<p align="center">
  <img src="https://miykael.github.io/nipype-beginner-s-guide/_images/GM.gif" alt="Animated brain MRI slices from the Nipype Beginner’s Guide">
  <br>
  <em>Source: <a href="https://miykael.github.io/nipype-beginner-s-guide/">Nipype Beginner’s Guide</a></em>
</p>

[White matter](https://medlineplus.gov/ency/article/002344.htm) contains nerve fibers, many of which are wrapped in [myelin](https://medlineplus.gov/ency/article/002261.htm). This insulating layer helps electrical signals travel quickly along the fibers. My original goal was to see whether differences visible in MRI slices could help identify regional changes in myelination.

That question is still open. The images I used have one dementia label per image. They provide no measurements of myelin or annotations of affected tissue. A classifier can learn to predict those labels without identifying the biological changes that interested me.

## Project summary

### Modeling

In the [original notebook](alz_mri_analysis.ipynb), I used images from a [four-class Alzheimer's MRI dataset on Kaggle](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images/). The labels ranged from no dementia through very mild, mild and moderate dementia. I used [EfficientNetV2-B1](https://tfhub.dev/google/imagenet/efficientnet_v2_imagenet21k_b1/feature_vector/2) to extract image features, kept its weights fixed and trained a four-class softmax layer with Adam.

The [saved model](Modeling/) reached **84.41% training accuracy** on 1,244 images after 37 epochs. The notebook records predictions for 311 test images, but the original dataset and complete prediction table are unavailable. **Test accuracy is unknown.** The [model card](docs/model_card.md) explains what could be verified from the saved files.

### From image comparison to model interpretation

I built the first [Flask app](app/) to compare two MRI slices while I worked on the classifier. It used scikit-image's structural similarity index (SSIM) and OpenCV contours to draw boxes around differences. That raised a second question. Do the regions that look different between images also influence the classifier?

The current app lets you examine both parts of that question. Compare aligned slices to see where pixel values differ, then use occlusion or gradients to explore which pixels affect a class score. The [saliency maps in this paper](https://www.mdpi.com/1424-8220/23/9/4543) inspired this part of the project. The [methods](docs/methods.md) explain how to read each map and why a highlighted region alone cannot establish tissue damage.

## Run locally

Use Python 3.11 from the repository root. The analysis tools work without TensorFlow.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [localhost](http://127.0.0.1:5000). Choose the two samples on the histogram page to compare their intensity distributions. They have different dimensions and no verified spatial relationship, so the comparison page shows a preview only. Choose the same sample twice and confirm alignment for an identity check (SSIM 1).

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

### Vision Transformers and attention

I want to explore a Vision Transformer (ViT) as an alternative to the current EfficientNetV2 classifier. A ViT uses self-attention to learn relationships between image patches.

1. **Inspect attention on the two sample images.** Run a pretrained ViT and visualize how attention patterns vary across layers and heads. Check how those patterns change with small shifts in brightness and orientation.
2. **Compare classifiers when labeled MRI data becomes available.** Fine-tune the ViT for the same four classes and evaluate both models on the same held-out patients. Report macro F1, per-class recall and confusion matrices.
3. **Test whether attention tracks model behavior.** Mask high-attention patches and compare the change in class scores with masking randomly chosen patches of the same size. Attention maps alone cannot establish which regions drove a prediction or identify pathology.

### Revisiting the original research questions

With labeled data and patient identifiers, I would like to revisit three experiments from the original project.

- **Transfer learning.** Compare EfficientNet, ResNet and MobileNet on the same patient splits. Vary contrast, pooling and augmentation one at a time to see how each choice affects performance.
- **Binary classification.** Train a separate sigmoid classifier for no dementia versus any dementia. Compare it with the sum of the three dementia scores from the four-class model on the same binary task.
- **Regional analysis.** With registered scans and anatomical masks, measure similarity separately in the corpus callosum, hippocampus, thalamus and cortex. Compare those results with saliency and Grad-CAM maps where the model exposes spatial features. Testing the original myelin hypothesis would also require independent measurements of myelin.

## Development

The package in `src/brain_detect` owns computation. The CLI and Flask share report generation. No upload is saved to a public folder. Keep the web app local. Only the model setup command fetches model assets.

```sh
ruff check src tests app app.py
ruff format --check src tests app app.py
mypy src app
pytest -q --cov=brain_detect --cov-branch
```

Model tests skip when dependencies or the export are absent. In the model environment run `MRI_TEST_SETUP=1 pytest -q` to also exercise the Hub recovery path. CI runs the lightweight suite and checks a 90% coverage floor on the image, histogram and similarity modules.
