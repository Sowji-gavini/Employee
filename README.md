# Employee Attrition Predictor

A Streamlit web application that predicts employee attrition risk using multiple machine learning classifiers and segments employees using unsupervised learning techniques.


## Overview

This project builds a machine learning pipeline on an employee attrition dataset. It trains four classification models to predict whether an employee is likely to leave the organization, and uses KMeans clustering with PCA visualization to segment employees into behavioral groups. Users can input employee details through a sidebar and receive real-time predictions and cluster assignments.


## Features

- Predicts attrition probability using Logistic Regression, Decision Tree, Random Forest, and XGBoost
- Displays prediction probabilities for all four models as a bar chart
- Shows a final binary prediction (High Risk or Likely to Stay) based on Random Forest
- Assigns the employee to a cluster group using KMeans (3 clusters)
- Visualizes employee segmentation in 2D using Principal Component Analysis
- Interactive sidebar for entering employee details
- Cached model training for fast repeated use


## Project Structure

    employee-attrition-predictor/
    |
    |-- app.py
    |-- employee_attrition_dataset.csv
    |-- requirements.txt
    |-- README.md


## Dataset

The app reads from a CSV file named employee_attrition_dataset.csv placed in the same directory as app.py. The dataset must include the following types of columns:

- Gender (categorical: Male/Female)
- Marital_Status (categorical)
- Overtime (categorical: Yes/No)
- Department (categorical, one-hot encoded)
- Job_Role (categorical, one-hot encoded)
- Attrition (target column: Yes/No)
- Other numeric features such as Age, MonthlyIncome, YearsAtCompany, etc.

Missing values are dropped during preprocessing.


## Installation

1. Clone the repository

        git clone https://github.com/your-username/employee-attrition-predictor.git
        cd employee-attrition-predictor

2. Create and activate a virtual environment (optional but recommended)

        python -m venv venv
        source venv/bin/activate        # On Windows: venv\Scripts\activate

3. Install dependencies

        pip install -r requirements.txt

4. Place your dataset file in the project root directory and make sure it is named employee_attrition_dataset.csv

5. Run the app

        streamlit run app.py


## Requirements

Add the following to your requirements.txt file:

    streamlit
    pandas
    numpy
    matplotlib
    scikit-learn
    xgboost


## How to Use

1. Launch the app using the command above
2. Use the sidebar on the left to enter numeric values for each employee feature
3. The app will display prediction probabilities from all four models
4. A final verdict will appear indicating whether the employee is at high risk of attrition
5. The cluster group assigned to the employee will be shown
6. A PCA scatter plot will highlight where the employee falls among all employees in the dataset (marked in red)


## Models Used

Logistic Regression — a linear model used as a baseline classifier

Decision Tree — a tree-based model that learns decision rules from features

Random Forest — an ensemble of decision trees; used as the final prediction model

XGBoost — a gradient boosting model known for strong performance on tabular data


## Unsupervised Learning

KMeans clustering is applied to the full scaled dataset with 3 clusters. PCA reduces the feature space to 2 dimensions for visualization. The resulting plot shows all employees colored by cluster, with the input employee highlighted in red.


## Notes

- The model is trained once per session and cached using st.cache_resource for performance
- All features are scaled using StandardScaler before model training and inference
- Categorical columns (Department, Job_Role) are one-hot encoded; binary columns are label encoded
- The sidebar dynamically generates input fields based on the columns present after preprocessing


## License

This project is open source and available under the MIT License.
