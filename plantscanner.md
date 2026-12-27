# Plant Disease Scanner

A convolutional neural network (CNN) built in PyTorch that classifies plant leaf images into 38 categories of crop species and diseases. Trained on the PlantVillage dataset and improved one change at a time, from 88.28% to 96.21% test accuracy.

## Overview

Given a photo of a leaf, the model predicts the plant and whether it is healthy or which disease it has (for example `Apple___Apple_scab` or `Apple___healthy`). I built this to learn how CNNs work end to end: loading image data, designing a network, training on a GPU, evaluating, and iterating on the design.

## Dataset

- [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (color images), loaded with `torchvision.datasets.ImageFolder`
- 38 classes (crop and disease combinations)
- Images resized to 224x224 and normalized to the range [-1, 1]
- 80/20 train/test split with a fixed random seed (42)

The dataset is not included in this repo. Download it and set the path in the data cell of the notebook.

## Model

A CNN with three convolutional blocks followed by three fully connected layers:

| Layer | Details |
|---|---|
| Conv block 1 | Conv2d(3 → 32, 3x3) + ReLU + MaxPool(2x2) |
| Conv block 2 | Conv2d(32 → 64, 3x3) + ReLU + MaxPool(2x2) |
| Conv block 3 | Conv2d(64 → 128, 3x3) + ReLU + MaxPool(2x2) |
| Fully connected | 128·28·28 → 128 → 64 → 38 |

Loss: cross-entropy. Optimizer: Adam (learning rate 0.001). Batch size: 32.

## Results

I changed one thing at a time and compared accuracy on the held-out test set.

| Version | Change | Test accuracy |
|---|---|---|
| v1 | Baseline: two conv blocks, SGD with momentum (5 epochs) | 88.28% |
| v2 | Added a third conv block (5 epochs) | 89.74% |
| v3 | Switched the optimizer from SGD to Adam (5 epochs) | 92.39% |
| v4 | Data augmentation on the training set: random horizontal flip, rotation up to 15°, brightness and contrast jitter (15 epochs) | 96.21% |

Notes on these numbers:

- The v4 run used a different train/test split than v1 to v3 (a fixed seed and a separate, un-augmented copy of the test set), so the comparison is close but not exact.
- Augmentation is applied to training images only. The test images get just the resize and normalization.

## Limitations

- **Not tested on real-world photos.** PlantVillage images are taken on plain backgrounds in controlled lighting. Accuracy on phone photos of plants in a garden is likely to be lower than the numbers above.
- **Possible near-duplicate images across the split.** The dataset contains many similar photos of the same leaf, and a random split can put near-copies in both train and test. The test accuracy is probably somewhat optimistic for truly new leaves.
- The same test set was used to compare design choices, so there is no separate validation set.

## Running it

Requirements: Python 3, PyTorch, torchvision, Pillow, NumPy (a CUDA GPU is recommended for training).

1. Download the PlantVillage dataset and update the dataset path in the notebook.
2. Open the notebook in Jupyter and run the cells from top to bottom.
3. Training saves the weights to `trained_net_final.pth` after each epoch.
4. `class_names.txt` lists the 38 class names in the same order as the model's outputs, so a predicted index can be turned into a plant and disease name.

The trained weights file is not included because of its size.

## What I'd do next

- Test on real phone photos and, if needed, train on more varied backgrounds
- Add a separate validation split so the test set is only used once at the end
- Try fine-tuning a pretrained model such as ResNet18 and compare it against this network
