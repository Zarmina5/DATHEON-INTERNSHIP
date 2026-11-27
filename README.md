# DATHEON-INTERNSHIP
Projects and task completed during my DATHEON internship
Iris Multi-Class Classification Pipeline

A beginner-friendly Machine Learning project that classifies Iris flowers into three species using Logistic Regression and Decision Tree Classifier. The project compares both models using standard evaluation metrics and visualizations.
Dataset
The project uses the Iris Dataset, which contains:
- 150 flower samples
- 4 input features
- 3 target classes:
  - Setosa
  - Versicolor
  - Virginica
The dataset is loaded using Seaborn from the seaborn-data repository on GitHub.

Installation
Clone the repository:
git clone https://github.com/Zarmina5/DATHEON-INTERNSHIP.git
cd DATHEON-INTERNSHIP

Install the required libraries:
pip install pandas seaborn matplotlib scikit-learn numpy
Open "iris_classification.ipynb" using Jupyter Notebook, VS Code, or Google Colab.

Project Workflow
1. Data Loading: Load the Iris dataset using Pandas.
2. Exploratory Data Analysis: Explore feature relationships using Seaborn pairplots.
3. Data Splitting: Split the dataset into 80% training data and 20% testing data using "random_state=42".
4. Feature Scaling: Apply "StandardScaler", fitting it only on training data to prevent data leakage.
5. Model Training: Train two classification models:
   - Logistic Regression
   - Decision Tree Classifier ("max_depth=3")
6. Model Evaluation: Evaluate both models using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
7. Visualization: Generate confusion matrices, ROC curves, and decision boundary plots.

Model Evaluation Results
Both classification models achieved excellent performance on the test dataset.
- Logistic Regression: Achieved 100% accuracy, precision, recall, and F1-score.
- Decision Tree Classifier: Achieved 100% accuracy, precision, recall, and F1-score.

Both models correctly classified all test samples in this evaluation.
Visualizations
The notebook includes the following visualizations:
- Pairplot showing relationships between all four features.
- Confusion matrix heatmaps for both classification models.
- Multi-class ROC curves with AUC values for each species.
- Decision boundary visualization using petal length and petal width.

Key Learnings
Through this project, I learned:
- How to prepare and explore a dataset for Machine Learning.
- Why feature scaling is important and why it should be fitted only on training data.
- How Logistic Regression and Decision Tree classifiers work.
- How to evaluate classification models using accuracy, precision, recall, and F1-score.
- How to interpret confusion matrices and ROC curves.
- How "max_depth" helps control overfitting in Decision Trees.

Technologies and Libraries
- Python
- Pandas
- NumPy
- Scikit-learn
- Seaborn
- Matplotlib

Author
Zarmina Rehman


GitHub: "Zarmina5" (https://github.com/Zarmina5)
