import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import learning_curve
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

def load_data():
    """Load and prepare the dataset"""
    try:
        reviews = pd.read_csv('data/movie_reviews/reviews.csv')
        print(f"Loaded {len(reviews)} reviews")
        
        # Use appropriate columns
        X = reviews['reviews'].fillna('')
        
        # Encode sentiment labels
        le = LabelEncoder()
        y = le.fit_transform(reviews['sentiment'])
        print("Class distribution:", np.bincount(y))
        
        return X, y
        
    except Exception as e:
        print(f"Error loading data: {e}")
        # Fallback to small example data
        X = pd.Series([
            "This movie was great", "I hated this film",
            "Awesome experience", "Terrible acting",
            "Highly recommended", "Worst movie ever",
            "Brilliant direction", "Poor screenplay"
        ])
        y = np.array([1, 0, 1, 0, 1, 0, 1, 0])  # 1=positive, 0=negative
        return X, y

def main():
    start_time = time.time()
    
    # Load data
    print("Loading data...")
    X, y = load_data()
    
    # TF-IDF Vectorization
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(
        max_features=800,       # Reduced for faster processing
        ngram_range=(1, 2),     # Using unigrams and bigrams
        stop_words='english',
        min_df=5,               # Ignore rare words
        max_df=0.7              # Ignore too common words
    )
    X_vectorized = vectorizer.fit_transform(X)
    print(f"Vectorized shape: {X_vectorized.shape}")
    
    # Initialize models with optimized parameters
    models = {
        'AdaBoost': AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=30,
            learning_rate=0.8,
            random_state=42
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=30,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.8,       # Stochastic gradient boosting
            random_state=42
        ),
        'XGBoost': XGBClassifier(
            n_estimators=30,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss',
            # Removed deprecated use_label_encoder
            enable_categorical=False
        )
    }
    
    # Train and evaluate models
    results = []
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model_start = time.time()
        
        model.fit(X_vectorized, y)
        train_time = time.time() - model_start
        
        y_pred = model.predict(X_vectorized)
        acc = accuracy_score(y, y_pred)
        
        # Learning curve with reduced computation
        train_sizes, train_scores, test_scores = learning_curve(
            model, X_vectorized, y, cv=3, n_jobs=-1,
            train_sizes=[0.3, 0.6, 1.0],  # Fewer points
            scoring='accuracy',
            random_state=42
        )
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Training Time': train_time,
            'Learning Curve': (train_sizes, train_scores, test_scores)
        })
    
    # Display results
    print("\n=== Performance Comparison ===")
    for res in results:
        print(f"{res['Model']}:")
        print(f"  Accuracy: {res['Accuracy']:.2f}")
        print(f"  Training Time: {res['Training Time']:.2f}s")
    
    # Plot learning curves
    plt.figure(figsize=(10, 6))
    for res in results:
        train_sizes, train_scores, test_scores = res['Learning Curve']
        plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', 
                label=f"{res['Model']} (Train)")
        plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o--',
                label=f"{res['Model']} (Val)")
    
    plt.title('Learning Curves Comparison')
    plt.xlabel('Training Examples')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('boosting_learning_curves.png', dpi=300)
    print("\nSaved learning curves plot to boosting_learning_curves.png")
    
    # Total time
    total_time = time.time() - start_time
    print(f"\nTotal execution time: {total_time:.2f} seconds")

if __name__ == "__main__":
    main()