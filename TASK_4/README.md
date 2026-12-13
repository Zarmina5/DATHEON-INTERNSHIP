# NLP Sentiment Classification on Customer Reviews (TF-IDF)

**Datheon ML Internship, Task 4**

A Natural Language Processing project that reads a customer review and predicts whether the sentiment is **positive** or **negative**. It uses TF-IDF features with **Multinomial Naive Bayes** and **Logistic Regression**.

## Problem Statement

Build a text classifier that:
- takes raw customer review text,
- cleans and tokenizes it (lowercasing, stopword removal, lemmatization),
- converts it into TF-IDF feature matrices,
- trains Multinomial Naive Bayes and Logistic Regression models,
- predicts the sentiment of new custom reviews.

## Dataset

- File: `sentiment_reviews.csv`
- Columns: `review_id`, `review_text`, `sentiment`
- Labels: positive, negative, neutral
- Neutral reviews are removed, because the task is binary (positive vs negative).
- If the file is not found, the notebook uses the NLTK Movie Reviews dataset (2,000 reviews) as a fallback.

## Project Workflow

1. **Load data** from the CSV file
2. **Explore data**: class balance, review length, missing values, duplicates
3. **Preprocess text**:
   - convert to lowercase
   - remove HTML tags
   - remove punctuation and numbers
   - tokenize
   - remove stopwords (negations like "not" are kept)
   - lemmatize words
4. **Split data** into train and test sets (stratified)
5. **TF-IDF features** using `TfidfVectorizer(max_features=5000)`
6. **Train models**: Multinomial Naive Bayes and Logistic Regression
7. **Evaluate** with accuracy, precision, recall, F1-score and confusion matrices
8. **Predict** custom reviews with `predict_sentiment()` and a live tester


## Key Learnings

- A model can only understand words it saw during training, so dataset size and vocabulary matter.
- Confidence scores show when the model is unsure. Low-confidence predictions are marked "Uncertain".
- Keeping negation words ("not good") improves sentiment detection.
- The TF-IDF vectorizer is fit on training data only, which avoids data leakage.

## Tools and Libraries

Python, NLTK, Scikit-Learn, TfidfVectorizer, Pandas, NumPy, Matplotlib, Seaborn

## How to Run

1. Open `nlp_sentiment_classification.ipynb` in Google Colab or Jupyter.
2. Upload `reviews.csv` and set `DATA_PATH` to its file name.
3. Run all cells (Runtime → Run all).
4. Test your own reviews using `interactive_test()`.

## Possible Improvements

- Use a larger dataset (for example IMDB 50K reviews)
- Add n-grams: `TfidfVectorizer(ngram_range=(1,2))`
- Tune hyperparameters with `GridSearchCV`
- Try other models such as SVM or Random Forest

## Author

**Zarmina**
BS Computer Science
