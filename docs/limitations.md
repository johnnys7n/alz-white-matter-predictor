# Limits and responsible use

- Use de-identified research examples. The local development server has no authentication. Run it on loopback only. The application does not intentionally persist uploads. Flask may spool multipart data to temporary storage. Downloads and browser state are under user control.
- Inputs are display images without verified voxel spacing, acquisition settings or anatomical transforms. DICOM, NIfTI, volumetric analysis, registration, tissue segmentation and regional measurements are outside this release.
- Equal dimensions do not establish correspondence. Head motion, cropping, contrast, slice position, background and interpolation can affect SSIM. The two sample images have different grids. No automatic adjustment is justified.
- Display intensities and SSIM cannot establish changes in myelin or dementia progression. The classifier has no demonstrated clinical accuracy. Do not use outputs to make individual care decisions.
- Occlusion can create unrealistic inputs. Gradients depend on the selected class, scaling and baseline. Model sensitivity is not evidence of a lesion. Grad-CAM is deferred because the recovered feature-vector interface does not expose a verified spatial activation layer.
- Additional representative data with provenance and subject identifiers would be needed to evaluate generalization, leakage, calibration, subgroup performance or clinical utility. No benchmark or retraining is performed here.
