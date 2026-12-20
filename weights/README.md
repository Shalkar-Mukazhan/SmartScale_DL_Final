# Model weights

Checkpoints (`*.pt`) are not stored in Git. After training they are attached to a GitHub
release of this repository; download the file you need into this folder, e.g.
`weights/E2_resnet18_seed42.pt`, then run

```bash
python -m src.inference --checkpoint weights/E2_resnet18_seed42.pt --image photo.jpg --device cpu
```

The SHA-256 of every checkpoint is listed in `results/frozen/evaluation_freeze.json`.
