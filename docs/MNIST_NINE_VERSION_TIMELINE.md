# Official MNIST nine-version CNN timeline

This demonstration replaces the earlier nine-version 8×8 scikit-learn Digits
example with official 28×28 MNIST images. It is a staged, reproducible model
development study, not a record of historical releases.

## Protocol

- Source: local `mnist.npz` with the official 60,000 training and 10,000 test images.
- Split: stratified 50,000 training and 10,000 validation images from the official training partition (`random_state=42`).
- Each of nine related CNN designs trains for all 20 epochs. Its best checkpoint
  is chosen on validation accuracy, then validation loss for ties.
- A version inherits a selected earlier version's **configuration**, then
  changes one design setting. The neural weights are fitted from a fixed random
  initialization, not carried over from the parent model.
- The parent design is the best earlier validation result. The official test
  partition does not choose a parent or checkpoint.
- The fixed website evaluation set contains all 10,000 official test images.
  The CSV has all pixel inputs and labels; the ZIP carries at most 1,000
  previews, including every one of the 48 fixed explanation-audit rows.
- Grad-CAM uses the final convolutional layer and is descriptive evidence.

The nine design changes are: initial two-convolution CNN, batch normalization,
wider channels, a third convolution, light training augmentation, dropout,
weight decay, cosine learning-rate scheduling, and label smoothing. Later
versions may branch from an earlier design; upload order alone does not imply
that V9 was trained from V8.

## Reproduction

```bash
MPLCONFIGDIR=/tmp/xai-matplotlib-cache PYTHONPATH=src \
  .venv/bin/python scripts/prepare_mnist_nine_version_timeline.py
```

Completed models and their provenance are written to
`artifacts/progressive_mnist_cnn_evolution/`. If the command is interrupted,
run it again; completed versions recorded in `training_progress.json` are
reused, while an interrupted version restarts its own 20 epochs.

To create a saved website project, select Classification, upload `samples.csv`,
`manifest.json`, `images.zip`, V1 as the first model, and V2–V9 in
`VERSION_LINEAGE.csv` order as historical models. The manifest selects
Grad-CAM for this image project.

## Results

All rows below use a separately trained, 20-epoch design. Checkpoints and
parents were selected using only the validation partition. Test metrics use
the same 10,000 official MNIST test images for every version.

| Version | Parent design | Change | Saved epoch | Validation accuracy | Official test accuracy | Test macro F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| V1 | Initial | Two-convolution CNN | 19 | 97.33% | 97.63% | 97.63% |
| V2 | V1 | Batch normalization | 17 | 98.71% | 98.71% | 98.70% |
| V3 | V2 | Wider channels (12/24) | 20 | 98.72% | 98.97% | 98.96% |
| V4 | V3 | Third convolution | 20 | 99.02% | 99.15% | 99.15% |
| V5 | V4 | Light training augmentation | 19 | 99.07% | 99.07% | 99.07% |
| V6 | V5 | 15% dropout | 16 | 99.03% | 99.27% | 99.26% |
| V7 | V5 | Adam weight decay | 19 | 99.06% | 98.99% | 98.99% |
| V8 | V5 | Cosine learning-rate schedule | 18 | 99.18% | 99.30% | 99.30% |
| V9 | V8 | 5% label smoothing | 19 | 99.32% | 99.33% | 99.33% |

V5, V6, and V7 show that the test trajectory is not monotonic. In particular,
V7's test accuracy falls below V5's even though its validation accuracy is
slightly lower. V6's test accuracy rises despite a lower validation score than
V5. These are descriptive outcomes on a fixed held-out set; the test results
were not used to choose the branch parents.

For the V1 versus V9 explanation view, predictions agree on 9,749 of all
10,000 test images, while the evenly spaced 48-image explanation audit happens
to contain 48 agreements. Eight of those 48 V9 Grad-CAM maps have no positive
activation after Grad-CAM's ReLU, despite nonzero gradients and a valid class
prediction. Their map cosine is undefined and excluded from the comparable-map
count; a blank map should not be interpreted as proof that the model ignored
the image.
