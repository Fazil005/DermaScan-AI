# DermaScan AI

AI-powered skin condition screening web application — final-year MCA capstone project.

## Overview
DermaScan AI uses a deep learning model (EfficientNetB0) to classify skin lesion images into 8 diagnostic categories, built as a full-stack application with a FastAPI backend and React frontend.

## Key Features
- Image-based skin condition classification across 8 classes
- Lesion detection gate to filter non-skin images before classification
- Grad-CAM heatmaps for model explainability
- Weighted symptom questionnaire to supplement image-based prediction

## Tech Stack
- **Model:** EfficientNetB0 fine-tuned on ISIC 2019 dataset (25,331 images)
- **Backend:** FastAPI with TensorFlow Lite inference
- **Frontend:** React.js

## Results
- 69.9% validation accuracy across 8 classes (5,067-image holdout set)
- Documented bias analysis identifying dataset skew toward lighter skin tones as a model limitation — full analysis in project report

## Limitations
This is an academic research project, not a clinical diagnostic tool. Accuracy and bias limitations are documented and were a core part of the academic contribution.

## Author
Syed Fazil Ahmed — [LinkedIn](https://linkedin.com/in/syed-fazil-ahmed) | [GitHub](https://github.com/Fazil005)
