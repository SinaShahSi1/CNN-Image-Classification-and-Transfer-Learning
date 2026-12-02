# Design and Evaluation of CNNs for Image Classification Using Transfer Learning

A collection of deep learning experiments focused on the design, implementation, optimization, and evaluation of Convolutional Neural Networks (CNNs) for image classification. This project explores custom CNN architectures, hyperparameter tuning, and transfer learning using pretrained models, with experiments conducted on Tiny ImageNet and Office Object Detection datasets.

## Project Overview

The main objective of this project is to investigate different approaches to image classification using Convolutional Neural Networks and evaluate how architectural choices, training configurations, and transfer learning affect model performance.

The project is organized into two main areas:

1. **CNN Design and Optimization:** Implementation and evaluation of CNN architectures, investigation of training techniques, and hyperparameter optimization.
2. **Transfer Learning:** Application of pretrained MobileNetV2 models to image classification tasks using Tiny ImageNet and Office Object Detection datasets.

The experiments cover different training strategies, including feature extraction with frozen layers, fine-tuning pretrained networks, and multi-label classification.

## Project Structure

```text
CNN-Image-Classification-and-Transfer-Learning/
│
├── Codes/
│   ├── ...
│
├── Project2.pdf
│
├── Project 2_Latex.rar
│
└── README.md
```

- **Codes/**: Contains the source code and implementation of the project experiments.
- **Project2.pdf**: The complete project report, including methodology, experimental results, comparisons, and analysis.
- **Project 2_Latex.rar**: LaTeX source files used to prepare the project report.

## Detailed Description of Each Project

### 1. CNN Design and Optimization

This part focuses on understanding and implementing Convolutional Neural Networks for image classification. Different architectural and training configurations are investigated to study their impact on classification performance.

The main topics include:

- Designing and implementing custom CNN architectures.
- Studying well-known CNN architectures and their structural characteristics, including ResNet and Inception.
- Investigating the effects of learning rate and L2 regularization.
- Evaluating regularization techniques such as Dropout and Batch Normalization.
- Applying Early Stopping to control overfitting.
- Exploring hyperparameter optimization using Ray Tune.
- Evaluating model performance using classification metrics.

The experiments aim to understand the relationship between network architecture, training parameters, generalization, and computational complexity.

### 2. Transfer Learning with MobileNetV2

This part investigates the use of pretrained convolutional neural networks for image classification. MobileNetV2, pretrained on ImageNet, is used as the feature extraction backbone.

Two main training strategies are evaluated:

- **Feature Extraction:** The pretrained feature extraction layers are frozen, and only the newly added classification layers are trained.
- **Fine-Tuning:** The pretrained layers are unfrozen and updated during training to adapt the network to the target dataset.

The experiments are conducted on two datasets.

#### 2.1. Tiny ImageNet Classification

Tiny ImageNet is used to evaluate the performance of MobileNetV2 under different transfer learning strategies.

The dataset contains 200 image classes, with RGB images originally provided at a resolution of 64 × 64 pixels. Images are resized to 224 × 224 pixels to match the input requirements of MobileNetV2.

The classification layer of the pretrained model is replaced with a new layer containing 200 output units.

**Experimental Configurations:**

- Pretrained backbone: MobileNetV2
- Number of output classes: 200
- Loss function: Cross-Entropy Loss
- Optimizer: Stochastic Gradient Descent (SGD)
- Batch size: 32
- Image preprocessing: Resizing and ImageNet normalization

**Experimental Results:**

| Training Strategy | Training Accuracy | Validation Accuracy | Training Time |
|---|---:|---:|---:|
| Frozen Feature Extractor | 63.2% | 58.7% | 12 min |
| Unfrozen Model | 72.4% | 50.6% | 25 min |

The frozen model achieved better validation accuracy, while unfreezing the pretrained layers increased training accuracy and computational cost. This experiment illustrates that fine-tuning does not necessarily improve generalization.

#### 2.2. Office Object Detection Dataset

The second transfer learning experiment uses the Office Object Detection dataset to investigate image classification in an office environment.

The initial implementation uses MobileNetV2 with a modified classification layer to predict the object categories. However, the initial single-label classification approach achieved approximately 50% accuracy.

Further investigation showed that some images contain multiple object categories simultaneously. Therefore, the classification approach was revised to support multi-label predictions.

**Initial Approach:**

- Pretrained MobileNetV2 as the backbone.
- Modified classification layer for the target categories.
- Cross-Entropy Loss.
- Single-label classification.

**Improved Multi-Label Approach:**

- Custom `MultiLabelDataset` implementation.
- Binary label vectors to represent multiple categories per image.
- `BCEWithLogitsLoss` for multi-label classification.
- Transfer learning using MobileNetV2.
- Experiments with frozen feature extraction layers and fine-tuning.

**Experimental Results:**

| Approach | Validation Accuracy |
|---|---:|
| Initial Single-Label Classification | Approximately 50% |
| Improved Multi-Label Classification | 79.7% |

The improved approach achieved a validation accuracy of 79.7%, demonstrating the importance of selecting an appropriate classification strategy based on the structure and characteristics of the dataset.

## Deep Learning Techniques and Algorithms

The project explores several important concepts and techniques in deep learning:

- **Convolutional Neural Networks (CNNs):** Neural network architectures designed to extract spatial features from images.
- **ResNet:** CNN architecture based on residual connections to facilitate the training of deeper networks.
- **Inception:** CNN architecture that uses parallel convolutional operations to extract features at different scales.
- **Transfer Learning:** Reusing pretrained models for new image classification tasks.
- **Feature Extraction:** Using pretrained network layers as fixed feature extractors.
- **Fine-Tuning:** Updating pretrained model parameters to adapt the network to a target dataset.
- **Dropout:** Regularization technique used to reduce overfitting.
- **Batch Normalization:** Technique used to normalize intermediate network activations.
- **L2 Regularization:** Penalizing large model weights to help control model complexity.
- **Early Stopping:** Monitoring validation performance to prevent unnecessary training.
- **Multi-Label Classification:** Predicting multiple independent labels for a single input image.

## Technologies and Libraries

The project uses the following technologies and frameworks:

- **Python:** Main programming language.
- **PyTorch:** Deep learning model implementation and training.
- **Keras / TensorFlow:** Neural network implementation and experimentation.
- **MobileNetV2:** Pretrained CNN architecture used for transfer learning.
- **Ray Tune:** Hyperparameter optimization and experiment tuning.
- **NumPy:** Numerical computations and array operations.
- **Matplotlib:** Visualization of training performance and experimental results.

## Installation and Requirements

To run the project, Python and the required deep learning libraries must be installed.

Clone the repository:

```bash
git clone https://github.com/SinaShahSi1/CNN-Image-Classification-and-Transfer-Learning.git
```

Navigate to the project directory:

```bash
cd CNN-Image-Classification-and-Transfer-Learning
```

Install the main dependencies:

```bash
pip install torch torchvision tensorflow keras
pip install numpy matplotlib scikit-learn
pip install "ray[tune]"
```

**Note:** Additional dependencies may be required depending on the specific experiment. GPU acceleration is recommended for faster model training.

## How to Run

1. Clone or download the repository.
2. Navigate to the `Codes/` directory.
3. Open the corresponding notebook or Python script for the desired experiment.
4. Make sure the required dataset is available and update the dataset paths if necessary.
5. Install the required dependencies.
6. Run the implementation and monitor the training and evaluation results.

**Note:** The datasets are not included in this repository. They must be obtained separately and placed in the appropriate directories before running the experiments.

## Results and Visualizations

The project evaluates model performance through training and validation metrics, including accuracy and loss.

The experiments provide comparisons between:

- Different CNN architectures and training configurations.
- Frozen and unfrozen MobileNetV2 models.
- Initial single-label and improved multi-label classification approaches.
- Different hyperparameter configurations.

The results highlight the importance of model architecture, transfer learning strategy, and dataset characteristics in achieving reliable image classification performance.

For detailed experimental configurations, learning curves, and additional analysis, refer to the project report:

**[Project2.pdf](Project2.pdf)**

# Authors

This project was developed by:

- **Ali Ramazanzadeh**
- **AliSina Shahmohammadi**
- **Arian Abdollahi**

**Institution:** Amirkabir University of Technology (Tehran Polytechnic)  
**Department:** Electrical Engineering  
**Course:** Multi-Media  
**Instructor:** Dr. Saeed Sharifian  
**Date:** January 2025

---

*This project was completed as part of the Multimedia Systems course at Amirkabir University of Technology (Tehran Polytechnic).*
