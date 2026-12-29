# Analysis Notebooks

## Feature-based Analysis

| Notebook | Description |
|---|---|
| [t-SNE and boxplots](tsne_boxplot.ipynb) | Feature distributions, activity separability, and classification error analysis. |
| [LDA-SVM feature weights](lda_svm_feature_weights.ipynb) | Visualisation of feature weights. |
| [LightGBM analysis](feature_analysis_lightgbm.ipynb) | Feature importance and model interpretation. |

## Temporal Model Analysis

| Notebook | Description |
|---|---|
| [CNN analysis](feature_analysis_cnn_v2.ipynb) | Interpretation of the updated CNN experiment. |
| [CNN confusion matrix](cnn_confusion_matrix.ipynb) | Visualisation of test-set classification errors. |
| [LSTM analysis](feature_analysis_lstm.ipynb) | Interpretation of the LSTM model. |

## Supporting Materials

- [Feature outputs](feature_outputs/): exported feature rankings, tables, and supplementary visualisations.
- [Report figures](plot_report_figures.ipynb): exploratory plots used during report preparation.
- [Earlier CNN analysis](feature_analysis_cnn.ipynb): retained for reference.
- [Environment export](export_environment.ipynb): original experimental environment record.

Some exploratory notebooks require additional dependencies or earlier experiment artifacts that are not included in the repository. Use the root requirements.txt for the core experimental pipelines.
