# AlexNet Implementation from Scratch

Implementation of the AlexNet architecture from the 2012 paper  
**"ImageNet Classification with Deep Convolutional Neural Networks"**  
by Krizhevsky, Sutskever & Hinton.

## What is AlexNet?

AlexNet won the 2012 ImageNet competition by a massive margin, cutting
the error rate nearly in half compared to previous methods. It is widely
considered the paper that launched the modern deep learning era.

## Key Concepts

- **ReLU activation** instead of Tanh, which trains significantly faster
- **Dropout regularization** to prevent overfitting
- **MaxPooling** for aggressive spatial downsampling
- Deep stacked convolutional layers for rich feature extraction

## Architecture

Input → Conv1 → Conv2 → Conv3 → Conv4 → Conv5 → FC1 → FC2 → Output (10 classes)

## Results

Trained on CIFAR-10 (60,000 images across 10 object categories).  
Achieved ~79% accuracy on the test set. (colab.research.google.com)

## How to Run

1. Install dependencies:
   pip install torch torchvision

2. Run the script:
   python alexnet.py

> Recommended: run on GPU via Google Colab for faster training.

## Paper

Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012).  
ImageNet classification with deep convolutional neural networks.  
Advances in Neural Information Processing Systems, 25.