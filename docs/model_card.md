# Historical four-class model

The [original notebook](../alz_mri_analysis.ipynb) records a frozen [EfficientNetV2-B1 feature extractor](https://tfhub.dev/google/imagenet/efficientnet_v2_imagenet21k_b1/feature_vector/2) and a four-output softmax layer trained with Adam and categorical cross-entropy. The original README links the [Kaggle source](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images/). Exact dataset version, subject identities and split independence are unverified.

| Recorded experiment | Evidence |
|---|---|
| Preliminary training and validation | 60 training images and 60% accuracy on 20 validation images |
| Saved full model | 84.41% training accuracy on 1,244 images |
| Historical test set | Predictions for 311 images. Aggregate accuracy unknown |
| Independent evaluation | Unavailable |

The full run monitored training accuracy. The preliminary validation score belongs to a different model. No original training or test files are available for re-evaluation. The included PNG filenames are not ground truth.

## Input and output

TensorFlow decodes JPEG with three channels, converts to float32 in [0, 1], then resizes to 224 × 224 by bilinear interpolation. PNG input extends the original workflow using the same scaling and resize after RGB conversion. Resizing can distort geometry. The classifier receives RGB, while comparison uses native grayscale pixels.

Index order follows the notebook's sorted labels, from Level_0_Dementia through Level_3_Dementia. Reported scores are uncalibrated softmax outputs. The highest score identifies a dataset class only.

## Recovery record

On Apple Silicon with Python 3.11, TensorFlow macOS 2.13.0, TensorFlow Hub 0.14.0 and Keras 2.13.1, the original HDF5 model loaded with its referenced Hub module. Setup checks the source checksum, exports a local SavedModel and compares two runs against the original on black, white and both sample images. Relative tolerance is 1e-5, absolute tolerance 1e-6. All four checks passed. Offline inference also passed on both samples. This measures computational agreement only.

The source digest is in [model.py](../src/brain_detect/model.py). The generated export is local and ignored by Git. Keep its directory trusted. Model setup and inference resolve paths relative to the repository root.
