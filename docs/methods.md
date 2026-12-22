# Methods

## Pixel values

The loader accepts single-frame 8-bit grayscale, RGB and fully opaque RGBA PNG or JPEG images in native orientation. It rejects rotated EXIF orientations, palette images and transparency. Maximum decoded size is four million pixels. The web request limit of 16 MiB includes multipart overhead. The CLI applies this limit to each file.

Pillow converts RGB to 8-bit grayscale using rounded display luminance (0.299 R + 0.587 G + 0.114 B). Embedded color profiles are not applied. Analysis divides by 255 in float64. No image-specific contrast changes are applied. RGB conversion can hide color differences.

Histogram bins count rounded 8-bit values from 0 through 255. Each frequency is a count divided by the selected pixel count. Statistics are in display levels. Standard deviation uses the population denominator. The interquartile range uses linearly interpolated 75th and 25th percentiles. A boolean mask in the Python histogram API selects pixels where true. Background is otherwise included.

## Structural similarity

The caller verifies that both images share anatomy, acquisition plane, orientation, grid and alignment. For each 11 × 11 window, use Gaussian weights with standard deviation 1.5 pixels, normalized to sum to one. Let x and y denote weighted means, u and v population variances and c population covariance. With intensity range one, the local index is

```text
(2xy + 0.01²)(2c + 0.03²) / [(x² + y² + 0.01²)(u + v + 0.03²)]
```

[scikit-image SSIM](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity) averages windows fully contained in the image. The saved full map includes a five-pixel border computed using reflection. The map retains negative values. The colored overlay clips (1 − SSIM)/2 to [0, 1] for display only. Absolute difference is |A − B| on the scaled grayscale grid. NPZ files contain the full numerical maps. Index arrays as row, column, then channel where applicable.

## Input sensitivity

All experiments use model coordinates after preprocessing. Occlusion measures original top-class score minus the score after replacing a patch with black. Average signed changes over overlapping 32 × 32 patches at stride 16, adding edge windows as needed. Inference batches contain at most 16 patches by default. Positive values indicate that masking reduced the score. The Python API also accepts a fixed class index, replacement intensity, patch size, stride and batch size.

The gradient method differentiates the selected softmax score with respect to normalized RGB values. Integrated gradients multiplies each input channel by its integrated derivative on the path from black to the input. Use 256 midpoint samples with α = t³ and quadrature weight 3t²/256 to resolve rapid changes near black. Save signed RGB arrays. Plots sum channels and divide by the largest absolute summed value within the image. The JSON records this scale. Relative colors cannot be compared across separate maps.

The completeness residual equals the observed score change from black minus the sum of integrated attributions. The CLI refuses a map if its absolute residual exceeds 0.01 score units. This is an engineering tolerance. Cancellation can hide local errors. Passing the check does not verify anatomical meaning.

Perturbations apply independently to the model input. Brightness shifts by ±0.1, contrast scales around 0.5 by 0.8 or 1.2, rotations use ±5 degrees with bilinear interpolation and black fill, and Gaussian noise has standard deviation 0.03 shared across channels at each pixel. Values are clipped to [0, 1]. JSON includes both unchanged runs, the seed, file checksum, model identifier and scores for every condition.
