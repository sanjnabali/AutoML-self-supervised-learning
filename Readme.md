
# Ocular Disease Recognition: AutoML & Self-Supervised Learning

This repository implements advanced deep learning techniques for multi-label classification of ocular diseases using the ODIR-5K dataset. The project compares three distinct approaches: standard Transfer Learning, Automated Machine Learning (AutoML), and Self-Supervised Pretraining.

## 🚀 Overview

The system classifies retinal fundus images into 8 categories:

* **N**: Normal
* **D**: Diabetes
* **G**: Glaucoma
* **C**: Cataract
* **A**: Age-related Macular Degeneration
* **H**: Hypertension
* **M**: Myopia
* **O**: Other diseases/abnormalities

## 🛠️ Tech Stack

* **Frameworks:** TensorFlow, Keras, AutoKeras
* **Architecture:** MobileNetV2, ResNet50 (for SSL)
* **Tools:** Pandas, NumPy, Scikit-learn, Matplotlib

## 🏗️ Methodologies

### 1. Transfer Learning (MobileNetV2)

* Utilizes **MobileNetV2** pretrained on ImageNet as a feature extractor.
* Features a custom classification head with **GlobalAveragePooling2D** and **Dropout** (0.35).
* Employs a two-stage training process: training the classification head followed by fine-tuning the base model.

### 2. AutoML (AutoKeras)

* Implements **AutoKeras ImageClassifier** to automatically search for the optimal neural network architecture.
* Searches across multiple architectures to maximize classification accuracy.

### 3. Self-Supervised Learning (SSL)

* Features a **Contrastive Learning** pipeline using a **ResNet50** encoder.
* Uses **NT-Xent Loss** (Normalized Temperature-scaled Cross Entropy) for pretraining on unlabeled views of the data.
* Includes a projection head to map representations to a 128-dimensional latent space.

## 📊 Data Pipeline

* **Preprocessing:** Images resized to 160x160 and normalized to a [-1, 1] range.
* **Augmentation:** Random flips, rotations, zoom, contrast, and saturation adjustments.
* **Split:** Patient-level 70/15/15 split (Train/Val/Test) to prevent data leakage.

## 📈 Evaluation Metrics

The models are evaluated using:

* **ROC-AUC** and **PR-AUC** per class.
* **F1-Score** (Micro and Macro) with threshold optimization to maximize performance across imbalanced classes.

---

### 3. Creating `requirements.txt`

Add these dependencies to a `requirements.txt` file so others can replicate your environment:

```text
tensorflow==2.19.1
autokeras
keras-tuner
pandas
numpy
scikit-learn
matplotlib
openpyxl

```

### 4. Representation Tips

* **Kaggle Link:** Provide a link to the [ODIR-5K dataset](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) so users can download the data.
* **Save Metrics:** If you have local plots for SSL loss or ROC curves, save them as PNGs and include them in a "Results" section in the README.