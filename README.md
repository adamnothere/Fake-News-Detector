# Fake News Detection

A machine learning project that detects whether a news article is **real** or **fake** using Natural Language Processing (NLP) techniques and classification models.

## Project Overview

This project applies text preprocessing, TF-IDF vectorization, and multiple machine learning algorithms to classify news articles. The notebook includes:

- Data preprocessing and cleaning
- Text normalization using NLTK
- Feature extraction with TF-IDF
- Model training and evaluation
- Hyperparameter tuning using GridSearchCV
- Performance comparison between multiple classifiers

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Machine Learning Models

The following models were trained and evaluated:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (LinearSVC)

## NLP & Feature Engineering

The project uses several NLP preprocessing techniques:

- Lowercasing text
- Removing punctuation
- Stopword removal
- Lemmatization using WordNetLemmatizer
- TF-IDF Vectorization with:
  - N-grams (1 to 3)
  - Sublinear TF scaling
  - Minimum and maximum document frequency filtering

## Model Training

The dataset was split into training and testing sets using:

- 80% training data
- 20% testing data
- Stratified sampling for balanced classes

Hyperparameter tuning was performed using:

- `GridSearchCV`
- `StratifiedKFold`
- F1-score evaluation metric

## Project Structure

```text
Fake_News_Detection.ipynb   # Main notebook containing the full workflow
README.md                   # Project documentation
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd <your-project-folder>
```

Install the required dependencies:

```bash
pip install pandas numpy nltk scikit-learn matplotlib seaborn joblib
```

## Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
Fake_News_Detection.ipynb
```

Run all cells to:

1. Load and preprocess the dataset
2. Train machine learning models
3. Evaluate model performance
4. Display confusion matrices and classification reports

## Output

The notebook generates:

- Classification reports
- Confusion matrices
- Model comparison results
- Trained machine learning pipelines

## Future Improvements

Possible enhancements for the project:

- Add deep learning models such as LSTM or BERT
- Deploy as a web application using Streamlit or Flask
- Improve dataset balancing and preprocessing
- Add real-time fake news prediction

## Contributors

- Adam Ho Swee En
- Toh Ming Yang
- Elisha Loh Tien Rong

## License

This project is for educational and learning purposes.
