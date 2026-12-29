
# Human Activity Recognition Using Inertial Sensors

A comparative study of feature-based machine learning and temporal deep learning for human activity recognition (HAR), with additional investigations into feature selection, dimensionality reduction, model interpretation, and classification errors.

MSc coursework, University of Bath, 2025.

## Dataset

Experiments use the [UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), containing six daily activities recorded from 30 participants.

Two input representations are investigated:

- **Engineered features:** 561 time- and frequency-domain features.
- **Inertial time series:** 9 sensor channels × 128 time steps per window.

The official subject-independent training and test split is retained.

See [Dataset Preparation](data/README.md) for download and directory instructions.

## Methods

- Feature selection using mutual information and Random Forest importance.
- Dimensionality reduction using Linear Discriminant Analysis (LDA).
- Feature-based classification using SVM, KNN, Random Forest, and LightGBM.
- Temporal classification using 1D CNN and LSTM.
- Model interpretation using SHAP, LDA loadings, saliency maps, and 1D Grad-CAM.
- Confusion matrix analysis and investigation of misclassified activities.

## Results

The LDA + Linear SVM pipeline achieved 96.20% accuracy on the official subject-independent test split and serves as the reference model for feature-based error analysis.

| Method | Test Accuracy |
|---|---:|
| LDA + KNN | **96.50%** |
| LDA + Random Forest | 96.30% |
| LDA + Linear SVM | 96.20% |
| SVM (561 features) | 95.22% |
| LightGBM | 93.62% |
| Feature Selection + SVM | 92.47% |
| 1D CNN | 92.43% |
| LSTM | 90.74% |
| Feature Selection + Random Forest | 90.46% |
| Feature Selection + KNN | 90.26% |

Results are recorded test-set accuracies. Input representations and internal validation procedures differ across experiments.

LDA + Linear SVM was retrained in a clean repository clone, reproducing all 2,947 test predictions. With fold-specific LDA fitting, five-fold cross-validation achieved 98.16% (stratified) and 93.87% (subject-grouped). The revised evaluation corrects the original pre-CV LDA fitting procedure, while the official test accuracy remains 96.20%.

## Setup and Usage

Python 3.11 is recommended.

```bash
git clone https://github.com/Jiaqiwang-AI-EE/human-activity-recognition.git
cd human-activity-recognition
python -m pip install -r requirements.txt
```

Prepare the dataset following the instructions in [data/README.md](data/README.md).

Run the following commands from the repository root.

**LDA + SVM**

```bash
python -m src.pipeline.run_lda_svm
python -m src.pipeline.run_lda_svm_test
```

**1D CNN**

```bash
python -m src.pipeline.run_cnn_inertial
```

Additional experimental scripts are available in `src/pipeline/`. Analysis and visualisation notebooks are provided in `notebooks/`.

Some exploratory notebooks require earlier experiment artifacts or additional dependencies that are not included in the repository.

## Repository Structure

```text
├── data/           # Dataset preparation and metadata
├── experiments/    # Saved models, metrics, and figures
├── notebooks/      # Exploratory analysis and model interpretation
├── src/            # Models, data processing, and experimental pipelines
├── requirements.txt
└── README.md
```

## Contributors

- Jiaqi Wang
- Fetema Ali
