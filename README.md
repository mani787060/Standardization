# Feature Scaling with Z-Score Standardization | Machine Learning

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-StandardScaler-orange?logo=scikitlearn)
![Jupyter](https://img.shields.io/badge/Environment-Jupyter%20Notebook-orange?logo=jupyter)
![Status](https://img.shields.io/badge/Project-Learning%20Project-success)

## Project Overview

Feature scaling is an important preprocessing step in Machine Learning. Many algorithms are sensitive to the numerical scale of input features. When features have significantly different ranges, larger-valued features can disproportionately influence distance calculations and optimization.

This project demonstrates **Z-Score Standardization** using Scikit-learn's `StandardScaler` on the **Social Network Ads dataset**.

The notebook explores how standardization changes the numerical scale of features such as `Age` and `EstimatedSalary`, and uses visualizations to compare their distributions before and after scaling.

The main objective is to understand why feature scaling matters, how `StandardScaler` works, and how to apply it during a Machine Learning preprocessing workflow.

## Project Objectives

- Understand the importance of feature scaling in Machine Learning.
- Learn the mathematical concept behind Z-score standardization.
- Apply Scikit-learn's `StandardScaler` to numerical features.
- Compare feature distributions before and after scaling.
- Understand how scaling affects distance-based and gradient-based algorithms.
- Learn the importance of applying preprocessing correctly to avoid data leakage.

## Dataset Description

This project uses the **Social Network Ads dataset**, which contains information about users and whether they purchased a product after viewing an advertisement on a social networking platform.

### Main features

| Feature | Description |
|---|---|
| User ID | Unique identifier for each user |
| Gender | Gender category |
| Age | Age of the user |
| EstimatedSalary | Estimated salary of the user |
| Purchased | Target variable indicating purchase (0 or 1) |

The notebook focuses on numerical features such as:

- `Age`
- `EstimatedSalary`

These features have different numerical ranges, making them useful for demonstrating why standardization is important.

## What Is Feature Scaling?

Feature scaling is a data preprocessing technique that brings numerical features to a comparable scale.

For example:

- Age may contain values between approximately 18 and 60.
- Estimated salary may contain values in the thousands or higher.

Without appropriate scaling, some algorithms may give excessive influence to features with larger numerical magnitudes.

Feature scaling helps reduce this problem by transforming the numerical representation of the features.

## Z-Score Standardization

Z-score standardization transforms a feature by subtracting its mean and dividing by its standard deviation.

### Mathematical Formula

\[
z = \frac{x-\mu}{\sigma}
\]

Where:

- \(x\) = Original feature value
- \(\mu\) = Mean of the feature
- \(\sigma\) = Standard deviation of the feature
- \(z\) = Standardized feature value

### Expected Result

After standardization, the transformed feature generally has:

- Mean approximately equal to 0.
- Standard deviation approximately equal to 1.

**Important:** Standardization does not force the data to follow a normal distribution. It changes the feature's center and scale while preserving the shape of its distribution.

It also does not restrict all transformed values to a fixed range. Values can be below -3 or above +3.

## Why Is Standardization Important?

Some Machine Learning algorithms are sensitive to differences in feature scales.

### Algorithms that commonly benefit from scaling

- K-Nearest Neighbors (KNN)
- Support Vector Machines (SVM)
- K-Means Clustering
- Logistic Regression
- Linear models trained using regularization
- Artificial Neural Networks

For distance-based algorithms, a feature with a larger numerical range can dominate distance calculations.

For gradient-based optimization, features on comparable scales can help improve optimization behavior.

Tree-based models such as Decision Trees and Random Forests generally do not require standardization because their split decisions are not based on Euclidean feature distances or gradient-based optimization.

## Implementation Workflow

The project focuses on understanding and visualizing the standardization process.

1. Import the required Python libraries.
2. Load the Social Network Ads dataset using Pandas.
3. Inspect the dataset and identify numerical features.
4. Select the relevant features for scaling.
5. Examine the original feature distributions.
6. Apply Z-score standardization using `StandardScaler`.
7. Compare the transformed features with the original data.
8. Use visualizations to understand the effect of scaling.

## Applying StandardScaler

Scikit-learn provides the `StandardScaler` class for implementing Z-score standardization.

### Basic Example

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

Here:

- `StandardScaler()` creates the scaler.
- `fit_transform()` calculates the feature statistics and transforms the input data.
- `X_scaled` contains the standardized feature values.

### Important: Avoiding Data Leakage

When standardization is part of a Machine Learning training workflow, split the data before fitting the scaler.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The scaler learns the mean and standard deviation from the training data only. The same learned transformation is then applied to the test data.

This prevents information from the test set from influencing the preprocessing stage.

## Data Visualization

Visual comparison helps understand how standardization affects feature values.

The notebook uses visualizations to examine the original and transformed feature distributions.

### Histograms

Histograms help compare the distribution of numerical features before and after scaling.

They can help illustrate how standardization changes the center and spread of a feature without necessarily changing its distribution shape.

### Boxplots

Boxplots help compare the spread of numerical values and identify potential outliers before and after scaling.

Standardization does not remove outliers. It changes their numerical scale along with the rest of the feature values.

## Standardization vs. Normalization

Standardization and Min-Max Normalization are two commonly used feature scaling techniques.

| Aspect | Standardization | Min-Max Normalization |
|---|---|---|
| Technique | Z-score transformation | Min-Max transformation |
| Common Scikit-learn class | `StandardScaler` | `MinMaxScaler` |
| Main result | Mean ≈ 0, standard deviation ≈ 1 | Values mapped to a selected range |
| Fixed output range | No | Usually 0 to 1 |
| Outlier sensitivity | Sensitive to outliers | Highly sensitive to outliers |

### Min-Max Scaling Formula

\[
X_{scaled} = \frac{X-X_{min}}{X_{max}-X_{min}}
\]

The choice between standardization and normalization depends on the dataset and the requirements of the Machine Learning algorithm.

## Technologies Used

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Feature Scaling:** Scikit-learn
- **Data Visualization:** Matplotlib, Seaborn
- **Development Environment:** Jupyter Notebook

## Repository Structure

```text
Standardization/
│
├── Standardization.ipynb
├── Social_Network_Ads.csv
└── README.md
```

## Getting Started

Follow these steps to run the project locally.

### 1. Clone the repository

```bash
git clone https://github.com/mani787060/Standardization.git
```

### 2. Navigate to the project directory

```bash
cd Standardization
```

### 3. Install the required libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open the notebook

Open `Standardization.ipynb` and execute the cells to explore the standardization process.

## Key Learning Outcomes

Through this project, I explored:

- The importance of feature scaling in Machine Learning.
- The mathematical foundation of Z-score standardization.
- How Scikit-learn's `StandardScaler` works.
- Why features with different numerical ranges can affect model behavior.
- How to compare feature distributions before and after scaling.
- The difference between standardization and Min-Max normalization.
- How to prevent data leakage during preprocessing.

## Possible Future Improvements

Some useful extensions for this project include:

- Compare `StandardScaler`, `MinMaxScaler`, and `RobustScaler`.
- Train a classification model before and after standardization.
- Compare model performance using appropriate evaluation metrics.
- Build a Scikit-learn `Pipeline` combining scaling and model training.
- Study how scaling affects KNN, SVM, and Logistic Regression.
- Investigate the impact of outliers on different scaling methods.

## Conclusion

Feature scaling is an important part of many Machine Learning workflows. Z-score standardization helps bring numerical features to a comparable scale by transforming them using their mean and standard deviation.

Through this project, I explored how `StandardScaler` works and how visualizations can help explain the transformation.

Understanding these preprocessing techniques provides a strong foundation for building reliable Machine Learning models.

## Author

**Mani Ratan**

- GitHub: https://github.com/mani787060
- Kaggle: https://www.kaggle.com/mani787060
- LinkedIn: https://www.linkedin.com/in/mani-ratan-159963289

## Repository

[https://github.com/mani787060/Standardization](https://github.com/mani787060/Standardization)

If you find this project useful, consider giving the repository a ⭐.
