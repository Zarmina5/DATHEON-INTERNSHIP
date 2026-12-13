**Iris Flower Classification**
PROJECT OVERVIEW
This project focuses on building and comparing two supervised machine learning classification models: Logistic Regression and Decision Tree.
Using the famous Iris dataset, the models predict the species of an iris flower based on four measurements.
The project also explores data visualization, feature scaling, model evaluation, and decision boundaries.

_ OBJECTIVES_
- Load and explore the Iris dataset.
- Perform exploratory data analysis (EDA).
- Standardize features using "StandardScaler".
- Split the dataset into training and testing sets (80:20).
- Train Logistic Regression and Decision Tree models.
- Evaluate both models using classification metrics.
- Visualize confusion matrices and decision boundaries.
- Compare the overall performance of both classifiers.

 Dataset Information:
Dataset: Iris Flower Dataset
Source: "sklearn.datasets"

Description| Details:
Total Samples| 150
Number of Classes| 3
Samples per Class| 50
Number of Features| 4
Problem Type| Multi-class Classification

 Flower Species
- Setosa
- Versicolor
- Virginica

Features:
Feature| Description
Sepal Length| Length of the sepal (cm)
Sepal Width| Width of the sepal (cm)
Petal Length| Length of the petal (cm)
Petal Width| Width of the petal (cm)

Technologies & Libraries
Tool / Library| Purpose
Python| Programming language
Pandas| Data manipulation
NumPy| Numerical operations
Scikit-learn| Machine learning models
Seaborn| Statistical visualization
Matplotlib| Data visualization

PROJECT OVEERFLOW
1. Data Loading & Exploration
Loaded the Iris dataset into a Pandas DataFrame and explored its structure using "head()", "shape", and "describe()".
2. Exploratory Data Analysis (EDA)
Created a Seaborn pairplot to understand relationships between features and identify differences among flower species.
3. Train-Test Split
Split the dataset into:

- 80% Training Data
- 20% Testing Data

Used "random_state=42" and "stratify=y" for reproducibility and balanced class distribution.

4. Feature Scaling
Applied "StandardScaler" to standardize the input features.
The scaler was fitted only on training data and then used to transform testing data to prevent data leakage.
5. Model Training
Trained two classification algorithms:
- Logistic Regression
- Decision Tree Classifier ("max_depth=3")

6. Model Evaluation
Evaluated both models using:
- Accuracy
- Precision (Macro Average)
- Recall (Macro Average)
- F1-Score (Macro Average)

7. Data Visualization
Generated confusion matrix heatmaps and decision boundary plots to understand model predictions and classification performance.

 Model Performance Comparison:
The following table summarizes the evaluation metrics of both models.

Model|              Accuracy| Precision| Recall| F1-Score
Logistic Regression| 1.0    | 1.0      |  1.0   |1.0
Decision Tree      | 1.0|    | 1.0      |  1.0   |1.0

**Key Findings**
- Setosa is easily distinguishable from the other two flower species.
- Versicolor and Virginica have overlapping feature distributions, making their classification more challenging.
- Both Logistic Regression and Decision Tree perform very well on this dataset.
- Confusion matrices help identify correctly and incorrectly classified samples.
- Feature scaling helps Logistic Regression perform effectively.

**How to Run the Project**

Step 1: Clone the Repository
git clone https://github.com/Zarmina5/DATHEON-INTERNSHIP.git

Step 2: Navigate to the Project Directory
cd DATHEON-INTERNSHIP

Step 3: Install Required Libraries
pip install pandas numpy seaborn matplotlib scikit-learn

Step 4: Run the Project
python iris_classification.nb
You can also open the Jupyter Notebook (".ipynb") in Jupyter Notebook or Google Colab.

** Learning Outcomes**

Through this project, I gained practical experience in:
- Supervised machine learning.
- Data preprocessing and feature scaling.
- Exploratory data analysis.
- Training classification models.
- Evaluating machine learning performance.
- Visualizing classification results.
- Comparing different machine learning algorithms.

👩‍💻 Author

Zarmina Rehman

 BS Computer Science
 University of Malakand

 Internship Project

Completed as part of the Datheon Machine Learning / Data Science Internship.
