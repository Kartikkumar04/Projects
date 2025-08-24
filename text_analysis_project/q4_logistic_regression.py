import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder

# Load data with correct column names
print("Loading data...")
news = pd.read_csv('data/news_articles/articles.csv')

# Debug: Show actual columns
print("Columns in dataset:", news.columns.tolist())

# Use 'Description' or 'ArticleTitle' as text features
text_column = 'Description' if 'Description' in news.columns else 'ArticleTitle'
print(f"Using column '{text_column}' for text features")

# Prepare features and labels
X = news[text_column].fillna('')  # Fill NA with empty strings
y = news['MainAuthor']  # Using author as category (or choose another column)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("Categories:", le.classes_)

# TF-IDF Vectorization with stop words
print("Vectorizing text...")
vectorizer = TfidfVectorizer(
    max_features=1000,
    stop_words='english',
    ngram_range=(1, 1)
)
X_vectorized = vectorizer.fit_transform(X)

# Logistic Regression with GridSearch
print("Training model...")
param_grid = {
    'C': [0.1, 1, 10],
    'penalty': ['l2'],
    'solver': ['lbfgs']
}

lr = LogisticRegression(max_iter=1000, multi_class='multinomial')
grid_search = GridSearchCV(lr, param_grid, cv=3, n_jobs=-1, verbose=1)
grid_search.fit(X_vectorized, y_encoded)

print("\nBest parameters:", grid_search.best_params_)
print("Best cross-validation score: {:.2f}".format(grid_search.best_score_))

# Evaluation
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_vectorized)

print("\nClassification Report:")
print(classification_report(y_encoded, y_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_encoded, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=le.classes_
)
disp.plot(xticks_rotation='vertical')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()