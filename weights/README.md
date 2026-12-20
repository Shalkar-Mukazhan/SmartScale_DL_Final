# Model weights

The nine trained checkpoints of the original experiments (E1 SmallCNN, E2 ResNet-18,
E3 class-weighted ResNet-18; seeds 42, 123 and 2026) are published as a GitHub release.
They are not stored in Git.

* Release page: https://github.com/Shalkar-Mukazhan/SmartScale_DL_Final/releases/tag/v1.0-weights
* Direct download: [SmartScale_weights.zip](https://github.com/Shalkar-Mukazhan/SmartScale_DL_Final/releases/download/v1.0-weights/SmartScale_weights.zip) (254 MB,
  SHA-256 `5cdd195d5507b233fb370f58e0ba8463b0f39339835a555621602dfc8c4dd030`)

## Install

Unzip the archive in the **project root**; it creates `weights/<run_id>.pt` and
`weights/SHA256SUMS.txt`:

```bash
curl -L -o SmartScale_weights.zip https://github.com/Shalkar-Mukazhan/SmartScale_DL_Final/releases/download/v1.0-weights/SmartScale_weights.zip
shasum -a 256 SmartScale_weights.zip          # must print the SHA-256 above
unzip SmartScale_weights.zip                  # run in the project root
shasum -a 256 -c weights/SHA256SUMS.txt       # Linux: sha256sum -c weights/SHA256SUMS.txt
```

The same SHA-256 values are recorded in `results/frozen/evaluation_freeze.json`
(`checkpoint_sha256`); the inference code refuses a checkpoint whose hash does not match.

## Inference on a new photo

```bash
python -m src.inference --checkpoint weights/E2_resnet18_seed123.pt --image photo.jpg --device cpu
```

E2 seed 123 is the demo model (best validation macro-F1, chosen before the test run; see
`results/frozen/demo_selection.json`).
