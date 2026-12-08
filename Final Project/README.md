# Sleep Quality Prediction Based on Digital Habits, Stress, and Physical Activity Using Machine Learning

**Student:** Lisa Amber  
**Course:** AI 240 – Programming Machine Learning  
**Instructor:** Dr. Uma Gajendragadkar  
**College:** Bellevue College  
**Quarter:** Fall 2026

## Project Description

This project explores the relationships between digital habits, stress, physical activity, demographic characteristics, and sleep quality. The objective is to develop a machine learning model that predicts whether an individual belongs to the lower or higher sleep quality category based on selected input features.

The project demonstrates the complete machine learning workflow, including data exploration, visualization, preprocessing, model training, evaluation, and prediction.

## Dataset

**Digital Lifestyle Benchmark Dataset (2025)**

The dataset contains 3,500 synthetic records and 24 columns. No missing values, duplicate records, or duplicate IDs were found.

- [Dataset source – Hugging Face](https://huggingface.co/datasets/tarekmasryo/digital-lifestyle-benchmark-dataset)
- [Download CSV dataset](https://huggingface.co/datasets/tarekmasryo/digital-lifestyle-benchmark-dataset/resolve/main/data/digital_lifestyle_benchmark_2025.csv?download=true)
- Dataset filename: `digital_lifestyle_benchmark_2025.csv`

## Machine Learning Algorithm

**Logistic Regression** (supervised learning – binary classification)

The original sleep quality score ranges from 1 to 5 and is converted into a binary target variable, `sleep_quality_class`.

| Class | Description | Original score | Records |
| --- | --- | --- | ---: |
| 0 | Lower sleep quality | Below 3 | 2,027 |
| 1 | Higher sleep quality | 3 or above | 1,473 |

## Input Features

The model uses 14 input features:

- **Numerical:** Age, daily device usage hours, phone unlocks, daily notifications, social media minutes, study minutes, physical activity days, and stress level.
- **Categorical:** Gender, region, income level, education level, daily role, and device type.

The identifier, original sleep quality score, sleep hours, and several psychological and derived scores are excluded to avoid irrelevant inputs and reduce the risk of data leakage.

## Project Implementation

1. **Data exploration:** Examine dataset dimensions, data types, descriptive statistics, missing values, and duplicates.
2. **Exploratory data analysis:** Use histograms, scatterplots, boxplots, bar charts, and a correlation heatmap to examine relationships with sleep quality.
3. **Data preprocessing:** Select features, encode the binary target, and split the data into 80% training (2,800 records) and 20% testing (700 records), using `random_state=42` and `stratify=y`.
4. **Feature encoding and scaling:** Apply One-Hot Encoding using `pd.get_dummies()`, align the testing columns with the training columns, and standardize numerical features using `StandardScaler` fitted only on training data. Min-Max normalization is also demonstrated. The 14 original input features become 33 numerical columns.
5. **Model training:** Train a Scikit-learn Logistic Regression model with `max_iter=1000` and `random_state=42`.
6. **Model evaluation:** Evaluate predictions using the confusion matrix, classification metrics, classification report, ROC curve, and AUC. Compare training and testing accuracy.
7. **Prediction:** Apply the trained model to a hypothetical individual using the same preprocessing steps.

## Machine Learning Libraries Used

| Library | Purpose |
| --- | --- |
| Pandas | Data manipulation, exploration, and One-Hot Encoding |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization and correlation heatmaps |
| Scikit-learn | Data splitting, feature scaling, Logistic Regression, and model evaluation |

## Model Evaluation Results

Class 1 (higher sleep quality) is the positive class.

| Metric | Result |
| --- | ---: |
| Training accuracy | 76.75% |
| Testing accuracy | 76.43% |
| Error rate | 23.57% |
| Precision | 71.81% |
| Recall (Sensitivity) | 72.54% |
| Specificity | 79.26% |
| F1-score | 72.18% |
| False positive rate | 20.74% |
| False negative rate | 27.46% |
| ROC-AUC | 0.8406 |

### Confusion Matrix

| Actual / Predicted | Lower (0) | Higher (1) |
| --- | ---: | ---: |
| Lower (0) | 321 | 84 |
| Higher (1) | 81 | 214 |

The model correctly classified 535 of 700 testing observations. Its testing accuracy exceeds the majority-class reference accuracy of 57.86%. The small difference between training and testing accuracy suggests little evidence of overfitting on this particular split.

### Key Findings

Daily device usage and phone unlocks have the strongest negative correlations with the binary sleep quality target among the selected numerical features. Physical activity has the strongest positive correlation. These associations do not establish causation.

For the hypothetical individual in the notebook, the model predicts Class 0 (lower sleep quality), with an estimated probability of 69.03%.

## Project Files

| File | Description |
| --- | --- |
| `AI240_Sleep_Quality_Classroom_Version.ipynb` | Final Jupyter Notebook implementation |
| `digital_lifestyle_benchmark_2025.csv` | Dataset used in the project |
| `README.md` | Project documentation |




## Limitations and Future Improvements

The dataset is synthetic, and the classification threshold of 3 is project-defined rather than clinically validated. The data generation formulas and measurement timing are not fully verified, so potential data leakage cannot be completely ruled out. Evaluation is based on a single training and testing split, and exploratory analysis was performed before splitting the data.

Future improvements could include using real-world data, cross-validation, hyperparameter tuning, and validation on an independent dataset. This project is intended for educational purposes and is not a medical assessment tool.
