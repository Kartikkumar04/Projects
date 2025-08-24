import nltk
import os

# Add this before any NLTK operations
nltk_data_path = os.path.join(os.environ['USERPROFILE'], 'nltk_data')
nltk.data.path.append(nltk_data_path)

#use NLTK
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# usage
print(stopwords.words('english'))  # Should work now