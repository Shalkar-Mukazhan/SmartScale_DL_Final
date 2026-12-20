# Model Architectures

Code: `src/models.py`. Both models take a batch of images `B × 3 × 224 × 224` and return
**raw logits** `B × 5` (one unnormalised score per class). Softmax is applied by the loss
function during training and explicitly during evaluation.

## Building blocks

| Concept | Meaning |
|---|---|
| **Convolution** | A small filter (here 3 × 3 × C_in) slides over the image; at each position it computes a weighted sum of the pixels under it plus nothing else (bias is omitted before BatchNorm). Output height/width stay the same with `padding=1`. |
| **Filter (kernel)** | The learnable weights of one convolution output channel. A layer with 32 filters produces 32 output channels. Early filters learn edges and colour blobs, deeper ones textures and parts (stem, skin pattern). |
| **Feature map** | The output of one filter over the whole image: a 2-D map that is high where the filter's pattern is present. A tensor `64 × 56 × 56` = 64 feature maps of 56 × 56. |
| **ReLU** | `ReLU(x) = max(0, x)`. Non-linearity: without it, stacked convolutions would collapse into one linear operation. |
| **Batch normalization** | For each channel, normalise activations with the batch mean and variance, then rescale with learnable γ, β: `y = γ (x − μ_B)/√(σ²_B + ε) + β`. Stabilises and speeds up training. In evaluation the running averages of μ and σ² are used. |
| **Max pooling 2 × 2** | Keeps the maximum of each 2 × 2 window: halves height and width, keeps the strongest responses, adds small translation tolerance. |
| **Global average pooling** | `AdaptiveAvgPool2d(1)` averages each feature map to one number: `256 × 14 × 14 → 256`. Few parameters, works for any input size. |
| **Dropout (p = 0.3)** | During training each of the 256 features is set to 0 with probability 0.3 (others scaled by 1/0.7). Reduces co-adaptation and overfitting. Disabled in `model.eval()`. |
| **Fully connected (Linear)** | `z = W h + b` with `W ∈ R^{5×256}`: maps the feature vector to 5 logits. |
| **Trainable parameters** | All numbers updated by the optimizer (weights, BatchNorm γ, β, biases). BatchNorm running statistics are buffers, not parameters. |

## Model 1 — SmallCNN (trained from scratch)

Each block: `Conv2d(3×3, padding 1, bias=False) → BatchNorm2d → ReLU → MaxPool2d(2)`.

| Stage | Output shape (per image) | Parameters | Calculation |
|---|---|---|---|
| Input | 3 × 224 × 224 | – | |
| Block 1 (3 → 32) | 32 × 112 × 112 | 928 | 3·32·9 = 864 + BN 2·32 |
| Block 2 (32 → 64) | 64 × 56 × 56 | 18,560 | 32·64·9 = 18,432 + 128 |
| Block 3 (64 → 128) | 128 × 28 × 28 | 73,984 | 64·128·9 = 73,728 + 256 |
| Block 4 (128 → 256) | 256 × 14 × 14 | 295,424 | 128·256·9 = 294,912 + 512 |
| Global average pooling + flatten | 256 | 0 | |
| Dropout 0.3 | 256 | 0 | |
| Linear 256 → 5 | 5 | 1,285 | 256·5 + 5 |
| **Total** | | **390,181** (all trainable) | verified by `tests/test_models_data.py` |

Receptive field after block 4 is about 46 × 46 input pixels at stride 16; global average
pooling then combines evidence from the whole image.

## Model 2 — ResNet-18 (transfer learning)

`torchvision.models.resnet18` with ImageNet weights `IMAGENET1K_V1` for the real runs
(`pretrained: true` in the config; downloaded on the first real training run only).
The final layer `fc: 512 → 1000` is replaced by a new `Linear(512 → 5)`.
**Full fine-tuning:** all 11,179,077 parameters are trainable.
`pretrained=False` gives random weights for software tests (no download).

| Stage | Output shape | Content |
|---|---|---|
| conv1 7×7/2 + BN + ReLU + maxpool/2 | 64 × 56 × 56 | stem |
| layer1 (2 basic blocks) | 64 × 56 × 56 | |
| layer2 (2 blocks, first stride 2) | 128 × 28 × 28 | |
| layer3 (2 blocks, stride 2) | 256 × 14 × 14 | |
| layer4 (2 blocks, stride 2) | 512 × 7 × 7 | |
| avgpool + fc | 5 | new layer, 512·5 + 5 = 2,565 parameters |

### Residual blocks and skip connections

A basic block computes `y = ReLU(F(x) + x)`, where `F` = conv-BN-ReLU-conv-BN. The
*skip connection* adds the input `x` unchanged to the output (when the shape changes,
a 1×1 convolution with stride 2 adapts `x`). The block only has to learn the
*residual* `F(x) = y − x`; if a layer is not useful it can learn `F ≈ 0`.

### Vanishing gradients

Backpropagation multiplies gradients layer by layer (chain rule). In a deep plain
network these products can become tiny, so early layers learn very slowly. With a skip
connection `∂y/∂x = ∂F/∂x + I`: the identity term gives the gradient a direct path to
earlier layers, which makes deep networks trainable.

### Transfer learning and fine-tuning

*Transfer learning* reuses features learned on a large dataset (ImageNet, 1.28 M images,
1000 classes, including fruit and vegetables) for a new task with little data (1023
training images). *Fine-tuning* continues training these weights on the new data with a
small learning rate (1e-4) so that the useful pretrained features are adjusted, not
destroyed. The new 5-class layer starts from random values.

### Differences from SmallCNN

| | SmallCNN | ResNet-18 |
|---|---|---|
| Depth | 4 conv layers + 1 linear | 17 conv layers (+3 1×1 shortcut convs) + 1 linear |
| Skip connections | no | yes |
| Parameters | 0.39 M | 11.18 M |
| Initialisation | random (Kaiming uniform default) | ImageNet pretrained |
| Learning rate | 1e-3 | 1e-4 |
| Prior knowledge | none – everything learned from 1023 images | generic visual features from ImageNet |

Note on fairness: E1 vs. E2 compares *two complete approaches* (small model from scratch
vs. large pretrained model), not architecture alone; pretraining and size are confounded.
This is stated as a limitation.

## Preprocessing (shared, `src/data.py`)

1. **Letterbox**: resize so that the longer side = 224 (aspect ratio kept), centre on a
   224 × 224 canvas filled with the ImageNet mean colour (124, 116, 104). Chosen because
   EDA found 22 % of crops more elongated than 3:2: direct resizing would squeeze them,
   centre cropping would cut off the ends of bananas and cucumbers.
2. Training only: horizontal flip (p 0.5), `RandomAffine` (rotation ±10°, shift ≤ 5 %,
   scale 0.9–1.1), brightness and contrast factors in [0.8, 1.2]. No hue/saturation change.
3. `ToTensor` (values in [0, 1]) and ImageNet normalization `(x − μ)/σ`,
   μ = (0.485, 0.456, 0.406), σ = (0.229, 0.224, 0.225) — the same for both models.

`preprocess_image()` applies the evaluation preprocessing to a single PIL image and will
be reused by the webcam application (Phase 9).
