from sklearn.feature_extraction.text import TfidfVectorizer

# Sample corpus
corpus = [
    "This is the first document.",
    "This document is the second document.",
    "And this is the third one.",
    "Is this the first document?",
    "The last document is here."
]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)

# Display feature names and TF-IDF scores
print("Feature names:", vectorizer.get_feature_names_out())
print("\nTF-IDF matrix:")
print(X.toarray())

# Handle new document
new_doc = ["This is a brand new document"]
new_vector = vectorizer.transform(new_doc)
print("\nTF-IDF for new document:", new_vector.toarray())

"""
Explanation:
- TF-IDF is better than simple word counts because:
  1. It considers term frequency (TF) within a document
  2. It weights terms by inverse document frequency (IDF), reducing importance of common words
  3. It normalizes the vectors, making them comparable across documents
  4. It helps highlight distinctive words that are important to specific documents
"""