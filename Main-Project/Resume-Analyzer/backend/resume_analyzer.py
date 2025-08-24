import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import spacy
from pathlib import Path
import nltk

#NLTK data
import nltk
import os

#NLTK data path
nltk.data.path.append("C:/Users/karti/nltk_data")  # Forward slashes work better in Python


nltk.download('stopwords')
nltk.download('punkt')
import nltk
nltk.download('punkt_tab')

class ResumeAnalyzer:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words('english'))
        
        try:
            self.jobs = pd.read_csv(self.data_dir / 'jobs.csv')
            self.resumes = pd.read_csv(self.data_dir / 'resumes.csv')
            print("Data files loaded successfully!")
        except Exception as e:
            print(f"Error loading data files: {e}")
            raise

    def preprocess_text(self, text):
       
        text = text.lower()
        
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        text = re.sub(r'\d+', '', text)
        # Tokenize
        tokens = word_tokenize(text)
        # Remove stopwords
        tokens = [word for word in tokens if word not in self.stop_words]
       
        doc = self.nlp(" ".join(tokens))
        tokens = [token.lemma_ for token in doc]
        return " ".join(tokens)

    def extract_skills(self, text):
        
        skills = []
        #skills section
        skills_section = re.search(r'skills?[:\.]?\s*(.*?)(?:\n\n|\n\s*\n|$)', text, re.IGNORECASE | re.DOTALL)
        if skills_section:
            skills_text = skills_section.group(1)
        
            skills = re.findall(r'[•\-*]\s*(.*?)\n|\b([a-z]+)\b', skills_text, re.IGNORECASE)
            skills = [skill[0] or skill[1] for skill in skills if any(skill)]
        return skills

    def analyze_resume(self, resume_text):
        try:
            # Preprocess resume text
            processed_resume = self.preprocess_text(resume_text)
            
            # Extract skills
            skills = self.extract_skills(resume_text)
            
            # Calculate job matches
            job_matches = []
            for _, job in self.jobs.iterrows():
                processed_job = self.preprocess_text(job['text'])
                
                # Calculate similarity
                vectorizer = TfidfVectorizer()
                tfidf_matrix = vectorizer.fit_transform([processed_resume, processed_job])
                similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
                
                job_matches.append({
                    "title": job.get('title', ''),
                    "company": job.get('company', ''),
                    "description": job.get('description', ''),
                    "required_skills": job.get('skills', '').split(','),
                    "match_score": float(similarity)
                })
            
            # Sort jobs by match score
            job_matches.sort(key=lambda x: x['match_score'], reverse=True)
            
            return {
                "skills": skills[:10],  # Return top 10 skills
                "matches": job_matches[:5]  # Return top 5 matches
            }
            
        except Exception as e:
            print(f"Error in analysis: {e}")
            raise