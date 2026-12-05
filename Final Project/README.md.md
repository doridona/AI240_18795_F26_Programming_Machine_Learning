# Sleep Quality Prediction Based on Digital Habits, Stress, and Physical Activity Using Machine Learning

**Student:** Lisa Amber  
**Course:** AI 240 – Programming Machine Learning  
**Instructor:** Dr. Uma Gajendragadkar  
**College:** Bellevue College  
**Quarter:** Fall 2026

## Project description

This project investigates relationships between digital habits, stress, physical activity, demographic characteristics, and sleep quality. A supervised binary classification model predicts whether an individual belongs to the lower or higher sleep quality category.

## Dataset

[Digital Lifestyle Benchmark Dataset (2025)](https://huggingface.co/datasets/tarekmasryo/digital-lifestyle-benchmark-dataset) contains 3,500 synthetic records and 24 original columns. No missing values or duplicate records were identified. The original sleep quality score ranges from 1 to 5.

- Class 0: Lower sleep quality (score < 3), 2,027 records.
- Class 1: Higher sleep quality (score >= 3), 1,473 records.

The threshold is project-defined, not clinically validated.

## Input features

- Numerical: age, daily device hours, phone unlocks, notifications, social media minutes, study minutes, physical activity days, stress level.
- Categorical: gender, region, income level, education level, daily role, device type.

## Methodology

1. Explore and visualize the data using histograms, scatterplots, boxplots, bar charts and correlation heatmaps.
2. Check data quality, encode the binary target and select 14 input features.
3. Split the data into 80% training (2,800 records) and 20% testing (700 records), stratified by class.
4. Apply StandardScaler to numerical features and OneHotEncoder to categorical features using ColumnTransformer. Fit transformations on training data only. The resulting dataset has 33 processed features. Demonstrate Min-Max normalization separately.
5. Train a Logistic Regression classifier (`max_iter=1000`, `random_state=42`).
6. Evaluate predictions using a confusion matrix, classification metrics, classification report and ROC-AUC. Examine training/testing accuracy and numerical coefficients.
7. Predict the sleep quality class of a hypothetical individual.

## Results

| Metric | Test result |
|---|---:|
| Accuracy | 76.43% |
| Error rate | 23.57% |
| Precision (Class 1) | 71.81% |
| Recall (Class 1) | 72.54% |
| Specificity | 79.26% |
| F1-score (Class 1) | 72.18% |
| False positive rate | 20.74% |
| False negative rate | 27.46% |
| ROC-AUC | 0.8406 |

Confusion matrix (rows = actual, columns = predicted; order 0, 1):

```text
[[321, 84],
 [ 81,214]]
```

Training accuracy was 76.75%, compared with testing accuracy of 76.43% and a majority-class reference of 57.86%. Daily device usage, physical activity and phone unlocks had the largest absolute standardized numerical coefficients. These associations do not establish causation.

## Algorithm and libraries

- Logistic Regression (scikit-learn)
- Python, Jupyter Notebook, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Run the project

Place these files in the same directory:

- `AI240_Final_Project_Sleep_Quality_Classification.ipynb`
- `digital_lifestyle_benchmark_2025.csv`
- `README.md`

Install dependencies if needed:

```bash
pip install notebook pandas numpy matplotlib seaborn scikit-learn
```

Download the CSV from the dataset source above if it is not included. Launch `jupyter notebook`, open the notebook, restart the kernel and run all cells.

## Limitations

The dataset is synthetic, the target threshold is not clinically validated, and feature measurement timing and generation formulas are not fully verified. EDA preceded the split; correlated features may complicate coefficient interpretation. Evaluation uses one split and one algorithm without extensive tuning. Results are educational and are not a medical assessment. Future work could use real-world data, cross-validation, independent validation and subgroup evaluation.
