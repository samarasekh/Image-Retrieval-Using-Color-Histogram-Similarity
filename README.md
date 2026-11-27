# Flower Image Similarity
### Flower Image Retrieval Using Color Histogram Similarity

An educational Python project for finding visually similar flower images using color histogram comparison.

## Project Overview

This project allows users to select a flower image and retrieve the four most similar images from a flower dataset.

The system extracts color histogram features and compares images using the **Bhattacharyya distance**.

## Features

- Image selection through a graphical interface
- Retrieval of the Top 4 similar flower images
- Similarity score calculation
- Histogram visualization
- Support for four color spaces:
  - Grayscale
  - RGB
  - CMYK
  - HSV
- Interactive GUI developed with Tkinter

## Technologies

- Python
- OpenCV
- NumPy
- Pillow
- Matplotlib
- Tkinter

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Dataset Setup

Create a folder named `flowers` next to `dif2.py` and place your flower images inside it.
Dataset

This project uses the Flowers image dataset for image similarity retrieval.

Download Dataset

The dataset can be downloaded from Kaggle:

🔗 Download Flowers Dataset:
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
Supported formats:

- JPG
- JPEG
- PNG
- BMP
- WEBP

## Run the Project

```bash
python dif2.py
```

## How It Works

1. Select an input flower image.
2. Choose a color space.
3. Extract the image histogram.
4. Compare it with the dataset histograms.
5. Retrieve the four most similar images.
6. Display similarity scores and histograms.

## Educational Objectives

This project demonstrates practical concepts of:

- Digital Image Processing
- Color Spaces
- Color Histograms
- Feature Extraction
- Image Similarity
- Computer Vision

## Author
Sama Rasekh
