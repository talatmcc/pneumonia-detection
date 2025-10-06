# Chest X-ray Pneumonia Detection using Data Fusion, Ensemble Learning and Knowledge Distillation

## 📋 Overview

This repository contains the implementation of a deep learning-based pneumonia detection system using chest X-ray images. The project employs advanced deep learning techniques including **data fusion**, **ensemble learning**, and **knowledge distillation** to achieve high accuracy in pneumonia vs normal classification.

### Key Features

- 🎯 **High Performance**: Optimized for accuracy, precision, recall, and AUC metrics
- 🧠 **Knowledge Distillation**: Transfer learning from complex teacher models to lightweight student models
- ⚖️ **Balanced Training**: ADASYN for handling class imbalance
- 📊 **Comprehensive Evaluation**: Multiple metrics including accuracy, precision, recall, F1-score, AUC, specificity, and Matthews Correlation Coefficient.

---

## 🏗️ Project Architecture

The project is structured in three main stages:

### 1. **Parent Model (Teacher Model)**
- **Notebook**: `01-pneumonia-parent-110.ipynb`
- Baseline deep learning model trained on chest X-ray images
- Serves as the base model for building ensemble models

### 2. **Ensemble Learning**
- **Notebook**: `02-pneumonia-ensemble-effnetb0-dense-110.ipynb`
- Combines multiple architectures including:
  - EfficientNetB0
  - DenseNet121
- Implements data fusion techniques
- Improves robustness through model aggregation

### 3. **Knowledge Distillation (Student Model)**
- **Notebook**: `03-pneumonia-student-110.ipynb`
- Lightweight student models (CNN1 - CNN3) trained and evaluaeted individually to select the best student for for later knowledge distillation


### 4. **Experimental Configurations**
- **Notebook**: `04-tmp-4-alp-0-5-seed-110-cnn3-pneumonia-ipynb.ipynb`
- Learns from the ensemble/parent model (EfficientNetB0 + DenseNet121) outputs
- Achieves comparable performance with reduced computational cost
- Temperature = 4 and Alpha = 0.5 for distillation loss
- CNN3 architecture learns as student model

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- CUDA-capable GPU (recommended)
- 8GB+ RAM

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/talatmcc/pneumonia-detection.git
cd pneumonia-detection
```

2. **Install required packages**
```bash
pip install -r requirements.txt
```

Required packages:
```
torch>=2.0.0
torchvision>=0.15.0
scikit-learn==1.2.2
imbalanced-learn==0.10.1
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
Pillow>=9.5.0
tqdm>=4.65.0
torchsummary>=1.5.1
```

---

## 📊 Dataset

The project uses chest CT image datasets with two classes:
- **NORMAL**: Healthy chest CT scans
- **PNEUMONIA**: Pneumonia-infected chest CT scans

### Data Preprocessing

- **Image Size**: 224×224 pixels
- **Normalization**: ImageNet statistics
- **Augmentation**: 
  - Random rotation
  - Random horizontal flip
  - Random affine transformations
  - Color jittering
- **Class Balancing**: ADASYN oversampling (Applied only on train set) for balancing Normal class.

### Data Split
- **Training**: 70%
- **Validation**: 15%
- **Testing**: 15%

---

## 📈 Methodology

### 1. Data Fusion
Combines dataset from 2 sources to improve prediction accuracy and reliability.

### 2. Ensemble Learning
- 2 deep learning models merged together and addition layers added.

### 3. Knowledge Distillation
- **Teacher Model**: Large, complex ensemble model
- **Student Model**: Smaller, efficient model
- **Distillation Loss**: Combines cross-entropy with KL-divergence
- **Temperature Scaling**: Softens probability distributions

```
Loss = α × L_hard + (1-α) × L_soft
```

Where:
- `L_hard`: Cross-entropy with true labels
- `L_soft`: KL-divergence between teacher and student outputs
- `α`: Balancing parameter (typically 0.5)

---

## 📊 Performance Metrics

The models are evaluated using comprehensive metrics:

- ✅ **Accuracy**: Overall classification accuracy
- ✅ **Precision**: Positive predictive value
- ✅ **Recall (Sensitivity)**: True positive rate
- ✅ **F1-Score**: Harmonic mean of precision and recall
- ✅ **Specificity**: True negative rate
- ✅ **AUC**: Area under curve
- ✅ **MCC**: Matthews Correlation Coefficient
- ✅ **Confusion Matrix**: Detailed classification breakdown

### Results Visualization

Each notebook generates:
- Training/validation loss curves
- Accuracy progression plots
- Confusion matrices
- ROC curves
- Precision-recall curves

---

## 🛠️ Model Architecture

### Ensemble Model
- **EfficientNetB0**: Compound scaling, efficient architecture
- **DenseNet**: Dense connections, feature reuse
- Weighted or averaged ensemble predictions

### Student Model
- Lightweight CNN architecture
- Fewer parameters than teacher model
- Knowledge distillation from ensemble outputs
- Comparable performance with reduced inference time

---

## 🔬 Research Contributions

1. **Novel Data Fusion Approach**: Combines multiple data preprocessing and augmentation strategies for improved model robustness

2. **Optimized Ensemble Architecture**: Strategic combination of EfficientNetB0 and DenseNet121 architectures leveraging their complementary strengths

3. **Efficient Knowledge Distillation**: Successfully transfers knowledge from complex ensemble to lightweight student model with minimal performance degradation

4. **Comprehensive Evaluation Framework**: Multi-metric evaluation providing holistic view of model performance

---

## 📝 Key Implementation Details

### Training Configuration
- **Optimizer**: Adam with learning rate scheduling
- **Learning Rate**: Initial 0.001 with ReduceLROnPlateau
- **Batch Size**: 48
- **Epochs**: 100 (with early stopping)
- **Loss Function**: CrossEntropyLoss
- **Device**: CUDA GPU acceleration
- **Random Seed**: 110 (for reproducibility)

### Data Balancing Strategy
1. **ADASYN (Adaptive Synthetic Sampling)**: Generates synthetic samples for minority class

### Regularization Techniques
- Dropout layers
- L2 weight decay
- Data augmentation
- Early stopping (patience: 5 epochs)

---

<div align="center">
  <strong>⭐ Star this repository if you find it helpful! ⭐</strong>
</div>
