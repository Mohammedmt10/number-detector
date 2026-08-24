# Number Detector

A PyTorch-based Convolutional Neural Network (CNN) for handwritten digit recognition using the MNIST dataset.

## Overview

This project implements a CNN classifier to recognize handwritten digits (0-9) from the MNIST dataset. The model is built with PyTorch and trains on 60,000 training images and validates on 10,000 test images.

## Model Architecture

The CNN consists of the following layers:

```
Input (1, 28, 28)
├── Conv2d(1, 6, kernel=3, stride=2, padding=2) + ReLU
├── Conv2d(6, 18, kernel=3, stride=2, padding=2) + ReLU
├── Conv2d(18, 36, kernel=3, stride=2, padding=2) + ReLU
├── MaxPool2d(2, 2)
├── Flatten
└── Linear(36 * 3 * 3, 10) → Output (10 classes)
```

- **Input**: 28x28 grayscale images (1 channel)
- **Output**: 10 classes (digits 0-9)
- **Loss Function**: CrossEntropyLoss
- **Optimizer**: Adam (learning rate = 1e-3)
- **Epochs**: 5

## Project Structure

```
number-detector/
├── model.py          # CNN model definition and training loop
├── dataset.py        # Data loading utilities (currently empty)
└── .git/
```

## Requirements

- Python 3.8+
- PyTorch
- torchvision

Install dependencies:
```bash
pip install torch torchvision
```

## Usage

Run the training script:
```bash
python model.py
```

The script will:
1. Download the MNIST dataset to `./cnn_data` (first run only)
2. Train the model for 5 epochs
3. Print training and validation loss every 100 batches
4. Use GPU if available, otherwise CPU

## Training Output Example

```
cuda
epoch : 0 Batch: 100 train_loss: 0.1234
epoch : 0 Batch: 200 train_loss: 0.0987
...
epoch: 0 Batch: 100 val_loss: 0.0456
...
```

## Data

The MNIST dataset is automatically downloaded from torchvision datasets on first run. It contains:
- 60,000 training images (28x28 grayscale)
- 10,000 test images (28x28 grayscale)
- 10 classes (digits 0-9)
