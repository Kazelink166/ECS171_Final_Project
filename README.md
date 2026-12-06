# Abalone Age Prediction: Comparing Tree-Based Models and Linear Regression

## Project Overview

This project investigates the effectiveness of different machine-learning algorithms for predicting abalone age using structured tabular data. The primary objective is to compare tree-based ensemble models against Linear Regression and examine whether Principal Component Analysis (PCA) improves predictive performance.

The project uses the **Abalone dataset** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/1/abalone). The dataset contains physical measurements and sex information for 4,177 abalones.

The models evaluated are:

- Linear Regression
- Random Forest
- Extra Trees
- XGBoost

Each model is evaluated under two feature configurations:

1. **Without PCA:** Uses all nine encoded input features.
2. **With PCA:** Uses the first two principal components, which retain approximately 90.02% of the variance.

The project compares model performance using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and the coefficient of determination (R²). Five-fold cross-validation MAE is also used to evaluate performance across different training and validation splits.

## Dataset

The original dataset contains 4,177 observations and nine columns:

| Attribute | Description |
|---|---|
| Sex | Abalone sex (M, F, or I) |
| Length | Longest shell measurement |
| Diameter | Perpendicular shell measurement |
| Height | Height of the shell |
| Whole weight | Total abalone weight |
| Shucked weight | Weight of the meat |
| Viscera weight | Weight of the gut |
| Shell weight | Weight of the shell |
| Rings | Number of shell rings; prediction target |

The target variable is `Rings`. The estimated age in years can be approximated by adding 1.5 to the ring count. However, the models in this project predict the ring count itself.

**Dataset source:** Nash et al., UCI Machine Learning Repository, [Abalone Dataset](https://archive.ics.uci.edu/dataset/1/abalone).

## Methodology

The project follows these main steps:

1. **Exploratory Data Analysis:** Examine feature distributions, descriptive statistics, correlations, and potential outliers.
2. **Preprocessing:** Remove rows flagged as outliers using the IQR method across the seven physical predictor features. A total of 153 distinct rows were flagged, leaving 4,024 observations. Encode the categorical `Sex` feature using one-hot encoding.
3. **Feature preparation:** Prepare two feature configurations: the nine encoded input features and a two-component PCA representation.
4. **Model evaluation:** Train and evaluate Linear Regression, Random Forest, Extra Trees, and XGBoost.
5. **Performance comparison:** Compare cross-validation MAE and held-out test MAE, RMSE, and R².

The dataset is divided into an 80% training set and a 20% testing set. Five-fold cross-validation is used during model evaluation.

## Repository Contents

The following files are some of the major files associated with the project:

| File | Purpose |
|---|---|
| `abalone.data` | Original UCI dataset used for exploratory analysis and preprocessing |
| `abalone_eda_preprocessing.ipynb` | Exploratory data analysis, descriptive statistics, correlation analysis, and outlier investigation |
| `abalone_pca_cleaned.csv` | Cleaned dataset produced during preprocessing |
| `abalone_pca_components.csv` | PCA explained-variance results |
| `abalone_pca_loadings.csv` | PCA feature loadings |
| `pca_vs_no_pca_cv.csv` | Cross-validation MAE results |
| `pca_vs_no_pca_test_metrics.csv` | Held-out test-set performance metrics |
| `abalone_pca_model_metrics_visualizations.ipynb` | Generates visual comparisons of model performance |
| `abalone_model_demo.html` | Interactive demonstration comparing selected model predictions |

**Note:** The metric visualization notebook reads the two result CSV files and generates charts. It does not train the models. To reproduce the numerical model results from scratch, include and execute the model-training/preprocessing code that generates those CSV files. The filenames and commands for that training code should be added here if it is maintained separately from the notebooks listed above.

## Dependencies

The project uses Python and common data science and machine-learning libraries.

| Package | Purpose |
|---|---|
| `numpy` | Numerical operations |
| `pandas` | Dataset loading and manipulation |
| `matplotlib` | Data visualization |
| `seaborn` | Statistical visualizations |
| `scipy` | Statistical calculations |
| `scikit-learn` | Preprocessing, PCA, Linear Regression, Random Forest, Extra Trees, and model evaluation |
| `xgboost` | XGBoost regression model |
| `jupyter` | Running Jupyter notebooks |

## Installation and Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-folder>
```

Replace the placeholders with the repository URL and folder name.

### 2. Create a virtual environment

It is recommended to use a virtual environment to keep project dependencies separate from other Python projects.

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost jupyter
```

### 4. Obtain the dataset

Download the Abalone dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/1/abalone).

Place the original `abalone.data` file in the project directory alongside the EDA notebook. The notebook expects the dataset to be available locally.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Alternatively, open the project folder in Visual Studio Code and use its Jupyter notebook support.

## Executing the Project

### Exploratory Data Analysis

Open:

```text
abalone_eda_preprocessing.ipynb
```

Run the notebook cells from top to bottom. This notebook examines the original dataset, including:

- Dataset structure and data validation
- Descriptive statistics and feature distributions
- Pearson and Spearman correlations
- Covariance between numerical features
- Outlier detection using the IQR method
- Boxplots and other exploratory visualizations
- Preprocessing considerations

### PCA and Model Evaluation

The model evaluation compares the four algorithms using both the original encoded features and the two-component PCA representation.

The PCA configuration retains approximately 90.02% of the original feature variance:

- PC1: 77.18%
- PC2: 12.85%

To reproduce the model comparison charts, make sure the following files are in the same directory as the visualization notebook:

```text
pca_vs_no_pca_cv.csv
pca_vs_no_pca_test_metrics.csv
```

Open:

```text
abalone_pca_model_metrics_visualizations.ipynb
```

Run all cells. The notebook displays the metric tables and generates four figures:

1. Cross-validation MAE
2. Test-set MAE
3. Test-set RMSE
4. Test-set R²

The notebook expects the CSV files to contain the appropriate model names, feature configurations, and metric columns.

## Reproducing the Major Results

For a reproduction of the complete experiment, follow this general order:

1. Download the original UCI Abalone dataset.
2. Run the exploratory data analysis and preprocessing workflow.
3. Apply the same outlier-removal and categorical-encoding procedures.
4. Create the training and testing split using the 80/20 configuration.
5. Evaluate each of the four models using five-fold cross-validation.
6. Repeat the evaluation with and without PCA.
7. Calculate test-set MAE, RMSE, and R².
8. Save the resulting metrics in the two CSV files used by the visualization notebook.
9. Run the visualization notebook to generate the comparison figures.

For consistent results, use the same random seeds, preprocessing procedures, model hyperparameters, and train/test split as the original experiment. Preprocessing steps that learn values from the data, such as scaling and PCA, should be fitted using training data only and then applied to validation and test data. Cross-validation should likewise fit preprocessing separately within each training fold.

## Results Summary

The main findings of the experiment were:

- Tree-based ensemble models generally outperformed Linear Regression on the Abalone prediction task.
- Random Forest without PCA achieved the strongest overall performance among the evaluated configurations.
- All four models performed better without PCA than with the two-component representation.
- Although the first two principal components retained approximately 90.02% of the variance, the dimensionality reduction did not improve predictive performance.

These findings suggest that preserving the original encoded features was beneficial for this dataset and that tree-based ensemble methods were effective for this tabular regression problem.

## Limitations and Future Work

The experiment focuses on one dataset and a limited selection of regression algorithms. Its findings should not be interpreted as proof that tree-based models outperform other approaches on every tabular dataset.

Potential future improvements include:

- Evaluating additional machine-learning algorithms, including neural networks.
- Performing more extensive hyperparameter optimization.
- Exploring alternative feature-selection and dimensionality-reduction methods.
- Investigating different approaches to outlier handling.
- Testing the models on additional tabular datasets to evaluate how well the findings generalize.

## References

1. L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?," *Advances in Neural Information Processing Systems*, vol. 35, pp. 507–520, 2022.
2. R. Shwartz-Ziv and A. Armon, "Tabular data: Deep learning is not all you need," *Information Fusion*, vol. 81, pp. 84–90, 2022.
3. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794.
4. E. Christodoulou, J. Ma, G. S. Collins, E. W. Steyerberg, J. Y. Verbakel, and B. Van Calster, "A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models," Journal of Clinical Epidemiology, vol. 110, pp. 12–22, 2019.
5. W. J. Nash et al., "Abalone," UCI Machine Learning Repository, 1994. [https://doi.org/10.24432/C55C7W](https://doi.org/10.24432/C55C7W).
6. S. Guney, I. Kilinc, A. A. Hameed, and A. Jamil, "Abalone age prediction using machine learning," in Pattern Recognition and Artificial Intelligence, CCIS vol. 1589. Springer, 2022, pp. 329–338.
7. E. Sahin, C. J. Saul, E. Ozsarfati, and A. Yilmaz, "Abalone life phase classification with deep learning," in Proc. 5th Int. Conf. Soft Computing & Machine Intelligence (ISCMI), 2018, pp. 163–167.
