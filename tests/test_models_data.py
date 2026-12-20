"""SOFTWARE TESTS ONLY - synthetic tensors/images, no training, no pretrained weights.

Run all tests:  python -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src.data import (IMAGENET_MEAN, ImageDataset, LetterboxResize, build_eval_transform,
                      build_train_transform, class_weights_from_train, load_split,
                      preprocess_image)
from src.models import SmallCNN, build_model
from src.utils import CLASS_MAPPING_FILE, CLASS_NAMES, count_parameters, load_yaml

AUG = load_yaml("configs/resnet18.yaml")["augmentation"]


class TestModels(unittest.TestCase):
    def test_cnn_block_shapes(self):
        model = SmallCNN().eval()
        x = torch.randn(2, 3, 224, 224)                    # SYNTHETIC random input
        expected = [(2, 32, 112, 112), (2, 64, 56, 56), (2, 128, 28, 28), (2, 256, 14, 14)]
        with torch.inference_mode():
            for block, shape in zip(model.features, expected):
                x = block(x)
                self.assertEqual(tuple(x.shape), shape)
            self.assertEqual(tuple(model.classifier(x).shape), (2, 5))

    def test_outputs_are_logits_and_counts(self):
        for name in ["small_cnn", "resnet18"]:
            model = build_model(name, pretrained=False).eval()   # random init, no download
            with torch.inference_mode():
                out = model(torch.randn(3, 3, 224, 224))
            self.assertEqual(tuple(out.shape), (3, 5))
            # raw logits: rows do not have to sum to 1 (no softmax inside the model)
            self.assertFalse(torch.allclose(out.sum(dim=1), torch.ones(3)))
            total, trainable = count_parameters(model)
            self.assertEqual(total, trainable)                     # full fine-tuning
        self.assertEqual(count_parameters(SmallCNN())[0], 390_181)
        self.assertEqual(count_parameters(build_model("resnet18"))[0], 11_179_077)


class TestData(unittest.TestCase):
    def test_class_mapping_consistent(self):
        mapping = json.loads(Path(CLASS_MAPPING_FILE).read_text())["class_to_id"]
        self.assertEqual(CLASS_NAMES, ["apple", "banana", "orange", "tomato", "cucumber"])
        self.assertEqual([mapping[c] for c in CLASS_NAMES], [0, 1, 2, 3, 4])
        train, val = load_split("train"), load_split("val")
        self.assertEqual((len(train), len(val)), (1023, 256))
        self.assertTrue(set(train.image_id).isdisjoint(val.image_id))

    def test_letterbox_keeps_aspect_ratio(self):
        img = Image.new("RGB", (600, 200), (255, 0, 0))    # SYNTHETIC 3:1 red image
        out = LetterboxResize(224)(img)
        self.assertEqual(out.size, (224, 224))
        # product occupies the full width and 224/3 ~ 75 rows in the middle
        self.assertEqual(out.getpixel((112, 112)), (255, 0, 0))
        self.assertEqual(out.getpixel((112, 5)), tuple(round(255 * m) for m in IMAGENET_MEAN))

    def test_transforms(self):
        img = Image.new("RGB", (300, 180), (10, 200, 30))   # SYNTHETIC
        ev = build_eval_transform()
        self.assertEqual(tuple(ev(img).shape), (3, 224, 224))
        self.assertTrue(torch.equal(ev(img), ev(img)))     # deterministic
        self.assertEqual(tuple(build_train_transform(AUG)(img).shape), (3, 224, 224))
        self.assertEqual(tuple(preprocess_image(img).shape), (1, 3, 224, 224))
        # padded area is ~0 after normalization
        self.assertLess(ev(img)[:, 0, 0].abs().max().item(), 0.01)

    def test_dataset_reads_files(self):
        with tempfile.TemporaryDirectory() as d:          # SYNTHETIC image files
            paths = []
            for i in range(3):
                p = Path(d) / f"img{i}.jpg"
                Image.new("RGB", (100 + 50 * i, 120), (i * 80, 50, 50)).save(p)
                paths.append(str(p))
            df = pd.DataFrame({"image_id": ["a", "b", "c"], "file_path": paths, "class_id": [0, 2, 4]})
            ds = ImageDataset(df, build_eval_transform())
            x, y = ds[1]
            self.assertEqual((tuple(x.shape), y, len(ds)), ((3, 224, 224), 2, 3))

    def test_class_weights_formula(self):
        labels = [0] * 240 + [1] * 240 + [2] * 221 + [3] * 240 + [4] * 82
        w = class_weights_from_train(labels)
        expected = torch.tensor([1023 / (5 * n) for n in [240, 240, 221, 240, 82]])
        self.assertTrue(torch.allclose(w, expected))
        self.assertAlmostEqual(w[4].item(), 2.4951, places=4)


if __name__ == "__main__":
    unittest.main()
