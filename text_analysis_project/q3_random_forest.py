import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

# Load and prepare data
reviews = pd.read_csv('data/movie_reviews/reviews.csv')

# Clean the data - remove rows with missing values
reviews = reviews.dropna()

# Verify we have the expected columns
print("Columns in dataset:", reviews.columns.tolist())

# Prepare features and labels
X = reviews['reviews']  # Using 'reviews' column instead of 'text'
y = reviews['sentiment']

# Encode sentiment labels if they're strings
if y.dtype == object:
    le = LabelEncoder()
    y = le.fit_transform(y)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english')
X_vectorized = vectorizer.fit_transform(X)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_scores = cross_val_score(rf, X_vectorized, y, cv=5, scoring='accuracy')
print(f"Random Forest Accuracy: {rf_scores.mean():.2f} (+/- {rf_scores.std():.2f})")

# Single Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt_scores = cross_val_score(dt, X_vectorized, y, cv=5, scoring='accuracy')
print(f"Decision Tree Accuracy: {dt_scores.mean():.2f} (+/- {dt_scores.std():.2f})")

# Full training and evaluation
rf.fit(X_vectorized, y)
y_pred = rf.predict(X_vectorized)
print("\nClassification Report:")
print(classification_report(y, y_pred))

# Feature importance
feature_importances = pd.DataFrame({
    'feature': vectorizer.get_feature_names_out(),
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 important features:")
print(feature_importances.head(10))

# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.model_selection import cross_val_score
# from sklearn.metrics import classification_report
# from sklearn.preprocessing import LabelEncoder
# import time

# # Start timer
# start_time = time.time()

# # Load data with optimized parameters
# print("Loading data...")
# reviews = pd.read_csv('data/movie_reviews/reviews.csv', usecols=['reviews', 'sentiment'])

# # Clean data - remove NA and very short reviews
# reviews = reviews.dropna()
# reviews = reviews[reviews['reviews'].str.len() > 20]
# print(f"Processing {len(reviews)} reviews")

# # Prepare features and labels
# X = reviews['reviews']
# y = reviews['sentiment']

# # Encode labels if needed
# if y.dtype == object:
#     le = LabelEncoder()
#     y = le.fit_transform(y)

# # Faster TF-IDF with reduced features
# print("Vectorizing text...")
# vectorizer = TfidfVectorizer(
#     max_features=1000,  # Reduced from 5000
#     ngram_range=(1,1),  # Using only unigrams
#     stop_words='english',
#     min_df=5,           # Ignore rare words
#     max_df=0.7          # Ignore too common words
# )
# X_vectorized = vectorizer.fit_transform(X)

# # Optimized Random Forest
# print("Training models...")
# rf = RandomForestClassifier(
#     n_estimators=50,    # Reduced from 100
#     max_depth=10,       # Limit tree depth
#     n_jobs=-1,          # Use all CPU cores
#     random_state=42
# )

# # Faster cross-validation with reduced folds
# rf_scores = cross_val_score(rf, X_vectorized, y, cv=3, scoring='accuracy')
# print(f"\nRandom Forest Accuracy: {rf_scores.mean():.2f} (+/- {rf_scores.std():.2f})")

# # Decision Tree
# dt = DecisionTreeClassifier(max_depth=10, random_state=42)
# dt_scores = cross_val_score(dt, X_vectorized, y, cv=3, scoring='accuracy')
# print(f"Decision Tree Accuracy: {dt_scores.mean():.2f} (+/- {dt_scores.std():.2f})")

# # Time report
# end_time = time.time()
# print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")

# # Optional: Only run full training if needed
# if len(reviews) < 10000:  # For smaller datasets
#     rf.fit(X_vectorized, y)
#     y_pred = rf.predict(X_vectorized)
#     print("\nClassification Report:")
#     print(classification_report(y, y_pred))
# else:
#     print("\nSkipping full training report for large dataset")