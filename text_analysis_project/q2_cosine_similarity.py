import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def manual_cosine_sim(vec1, vec2):
    """Manual implementation of cosine similarity"""
    dot_product = np.dot(vec1, vec2.T)
    norm1 = np.sqrt(np.sum(vec1**2))
    norm2 = np.sqrt(np.sum(vec2**2))
    return dot_product / (norm1 * norm2)

# Sample documents
doc1 = "Machine learning is fascinating"
doc2 = "Deep learning is a subset of machine learning"
doc3 = "I enjoy hiking in the mountains"

# TF-IDF vectorization
vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform([doc1, doc2, doc3]).toarray()

# Calculate similarities
print("Manual cosine similarity between doc1 and doc2:", manual_cosine_sim(vectors[0], vectors[1]))
print("Manual cosine similarity between doc1 and doc3:", manual_cosine_sim(vectors[0], vectors[2]))

# Compare with sklearn's implementation
sklearn_sim = cosine_similarity([vectors[0]], [vectors[1]])[0][0]
print("\nSklearn cosine similarity between doc1 and doc2:", sklearn_sim)

"""
Explanation:
- Cosine similarity is preferred over Euclidean distance for text because:
  1. It measures angle between vectors rather than magnitude, making it length-invariant
  2. Text documents of different lengths can still be compared meaningfully
  3. It focuses on the orientation (word distribution) rather than the size
  4. Works well with sparse vectors common in text data
"""