# Noise-Robust Deep-Layer Fusion for Interpretable OCT-Based Retinal Disease Classification

This repository contains the code and executed results for a study of explanation stability in retinal OCT classification. A ResNet50 classifier is trained on a patient-disjoint split of OCT2017. Its predictions are explained by averaging noise-smoothed LayerCAM maps from four deep layers.

![Framework](figures/fig1_framework.png)

## Notebooks

Run them in this order. Both were run on Google Colab with a GPU, and their outputs are saved.

| Notebook | Contents |
|---|---|
| [`01_training_and_baseline_test.ipynb`](notebooks/01_training_and_baseline_test.ipynb) | Patient overlap in the public split, patient-disjoint training, and tests of two earlier three-layer fusions |
| [`02_deep_layer_fusion.ipynb`](notebooks/02_deep_layer_fusion.ipynb) | Selection of the fusion design on validation patients and the final test on unused images |

In notebook 01, "Proposed" is the earlier three-layer smoothed fusion. It was more stable than standard Grad-CAM but worse on deletion, which led to the deep-layer design in notebook 02. The final method is "Proposed" in notebook 02.

## Method

1. Compute LayerCAM maps at the last conv4 block and the three conv5 blocks of ResNet50.
2. Average each map over 12 noisy copies of the scan (Gaussian noise, standard deviation 10 on the 0 to 255 scale).
3. Average the four maps with equal weights and scale the result to 0 to 1.

## Results

### Classifier

Of the 968 public test images, 887 (91.6%) come from patients who are also in the public training set. All images were therefore pooled and split by patient (80/10/10). Test accuracy is **93.2%** on 8,450 images from 466 unseen patients.

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| CNV | 0.963 | 0.952 | 0.957 | 3,720 |
| DME | 0.931 | 0.839 | 0.883 | 1,196 |
| DRUSEN | 0.798 | 0.812 | 0.805 | 745 |
| NORMAL | 0.928 | 0.977 | 0.952 | 2,789 |

### Explanations

Stability is the SSIM between the maps of the clean and the noisy scan on 968 test images. Deletion (lower is better) and insertion (higher is better) use 600 of them.

| Method | Name in notebook 02 | SSIM, noise 5 | SSIM, noise 10 | SSIM, noise 20 | Deletion | Insertion |
|---|---|---|---|---|---|---|
| Standard Grad-CAM | Standard | 0.911 | 0.837 | 0.732 | 0.356 | 0.716 |
| Grad-CAM++ | Grad-CAM++ | 0.958 | 0.921 | 0.880 | 0.365 | 0.729 |
| Three-layer, unsmoothed | Submitted method | 0.627 | 0.519 | 0.430 | **0.347** | 0.630 |
| Three-layer, smoothed | Earlier revision | 0.983 | 0.956 | 0.882 | 0.369 | 0.722 |
| Smoothed Grad-CAM | Smoothed Grad-CAM | 0.974 | 0.935 | 0.824 | 0.363 | 0.709 |
| Smoothed LayerCAM, one layer | Smoothed LayerCAM | 0.990 | 0.976 | 0.931 | 0.363 | 0.727 |
| Fusion without smoothing | Fusion, no smoothing | 0.971 | 0.946 | 0.915 | 0.360 | **0.734** |
| **Deep-layer fusion** | Proposed | **0.994** | **0.986** | **0.956** | 0.355 | 0.733 |
| Random map | Random | | | | 0.539 | 0.535 |

Both three-layer methods fuse the last blocks of conv3, conv4 and conv5 with confidence-retention weights.

Compared with standard Grad-CAM, the deep-layer fusion is more stable at every noise level and has higher insertion. Overall deletion shows no clear difference.

![Explanations for each class](figures/fig2_heatmaps.png)

## How to run

1. Open notebook 01 in Google Colab and select a GPU runtime.
2. Set `PROJECT` in the first code cell to your own Google Drive folder.
3. Keep `RETRAIN = True` and run all cells. Training took about 2.7 hours in our run.
4. Open notebook 02, set the same `PROJECT` folder, and run all cells. It reads the split and the model saved by notebook 01.

The dataset is downloaded from Kaggle by `kagglehub`. If the runtime disconnects, run all cells again. Finished epochs and batches are kept in the project folder.

Model weights are not included. Section 2 of notebook 01 also evaluates a model trained on the public split and expects it as `retinal_oct_model.keras` in the project folder. Without that file, delete the lines from `MODEL = next(` to the end of that cell. `RETRAIN = True` then trains the model used in the rest of the notebook.

To run outside Colab, install the packages below and set the environment variables `OCT_DATA` (dataset folder) and `OCT_DRIVE` (output folder).

```bash
pip install tensorflow numpy pandas opencv-python matplotlib scikit-image scikit-learn kagglehub
```

The saved outputs were produced with TensorFlow 2.22.0.

## Limitation

Only synthetic Gaussian noise was tested. This does not cover the variation between real scanners and imaging protocols.

## Dataset

OCT2017: D. S. Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, vol. 172, no. 5, 2018, doi: [10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010). Available on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/kermany2018).

## Authors

Tawseef Ahmed Teli, Asgar Rashid, Faisal Ahmad Malik, Danish Ellahi

## License

The code is released under the [MIT License](LICENSE).
