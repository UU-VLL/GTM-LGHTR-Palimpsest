# Palimpsest Datasets

We designed three synthetic palimpsest datasets for training and evaluating under-text recovery models. The datasets will be made publicly available.

## Datasets

| Dataset | Description | Generation script |
|---------|-------------|-------------------|
| **Synthetic MNIST** | MNIST digits as under-text with random Latin characters as over-text on a parchment-like background | `generate_mnist_palimpsests.ipynb` |
| **Synthetic Saint Gall** | Synthetic palimpsest variant built from the Saint Gall HTR dataset, with degraded parchment backgrounds and overlaid over-text | `generate_saintgall_palimpsests.ipynb` |
| **Synthetic Georgian** | Patches extracted from the synthetic Georgian palimpsest images by [Jampour et al., 2024](https://www.inf.uni-hamburg.de/en/inst/ab/ltd/research/georgian-palimpsest.html) | `generate_georgian_patches.py` |

## Usage

Each script/notebook generates paired images consisting of:
- **Combined image**: the palimpsest (over-text layered on under-text)
- **Under-text image**: the ground-truth under-text mask

Update the placeholder paths in each file (marked with `...`) to point to your local data directories before running.

### MNIST

```bash
jupyter notebook generate_mnist_palimpsests.ipynb
```

Requires PyTorch, torchvision, and MNIST data (downloaded automatically if not present).

### Saint Gall

```bash
jupyter notebook generate_saintgall_palimpsests.ipynb
```

Requires the Saint Gall line images, word-location files, and transcriptions.

### Georgian

```bash
python generate_georgian_patches.py
```

Requires OpenCV (`cv2`), Pillow, and NumPy. Set `input_dir` and `output_dir` in the `__main__` block to your Georgian palimpsest image folders.
