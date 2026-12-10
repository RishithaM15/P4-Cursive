# Cursive Letter Recognition

An attempt to classify handwritten cursive letters, uppercase and lowercase (52 classes), from photos of real handwriting. Most of the work in this project went into turning a messy collection of phone photos into a clean, consistent dataset a model could learn from.

## The data

The client provided 14 sets of photos (S1–S14), each with one handwritten cursive alphabet:

- **S1–S5:** uppercase letters, unlabeled
- **S6–S14:** lowercase letters, labeled

The photos were far from model-ready. They came in different formats (some were HEIC files with no file extension), different sizes and orientations (3024×4032, 4032×3024, and varying widths), and with the paper taking up only part of each shot.

## Data preparation pipeline

1. **Format conversion.** Detected each file's real type with `python-magic`, added missing extensions, and converted all HEIC images to JPG with `pyheif` and Pillow.
2. **Labeling.** Wrote scripts to name the unlabeled uppercase images A–Z in order, and kept lowercase letters as separate classes, since a cursive "A" and "a" look different.
3. **Cropping to the paper.** Grayscale, Gaussian blur, thresholding, and contour detection in OpenCV find the white sheet of paper and crop everything else out. Images where the automatic crop failed were flagged and fixed individually.
4. **Centering on the letter.** A second pass trims the edges, thresholds the image, and uses the ink's contours to zoom in on the letter itself.
5. **Vectorizing.** Each image was resized to 200×200, binarized, flattened into a 40,000-value vector, and scaled to 0–1. Labels were one-hot encoded across the 52 classes.
6. **Splitting.** A stratified train/test split keeps every letter represented in both sets.

Each step was written as a reusable function, so the same pipeline can process new images at inference time.

## Modeling

- **Model.** A fully connected neural network in TensorFlow/Keras with a 52-way softmax output, trained with cross-entropy loss.
- **Tuning.** Used Keras Tuner's random search over the number of hidden layers (0–8), units per layer, learning rate, and optimizer (SGD or Adam).

## Results

The best tuned network reached about **8.5% validation accuracy**. That's about 4× better than random guessing (1.9% across 52 classes) but well short of the 75% goal.

The main reason is the amount of data: fewer than 400 images (14 alphabets, so about 7 examples per letter) isn't enough for a network with 40,000 inputs to learn from. The training accuracy was much higher than validation, which confirms it was memorizing the training images instead of learning general letter shapes.

## Repository contents

| File | Description |
|---|---|
| `ML-Flow-Template-Cursive.ipynb` | Full notebook: conversion, labeling, cropping, centering, modeling, tuning, inference |

The image data isn't included in this repository.

## Tools

Python, TensorFlow/Keras, Keras Tuner, OpenCV, NumPy, pandas, Pillow, pyheif, scikit-learn, Jupyter
