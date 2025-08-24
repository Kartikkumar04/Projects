import time
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from typing import Tuple

class HybridChatbot:
    def __init__(self, ml_threshold: float = 0.3):
        self.ml_threshold = ml_threshold
        self.performance_metrics = {
            'total_queries': 0,
            'ml_responses': 0,
            'api_responses': 0,
            'response_times': [],
            'last_source': None
        }
        self._initialize_ml_model()

    def _initialize_ml_model(self):
        self.intents = ['greeting', 'question', 'complaint', 'compliment', 'goodbye']
        
        training_texts = [
            # Greetings
            "hello", "hi", "hey", "good morning", "good afternoon", "howdy", "yo", "hi there",
            "good evening", "hi friend",
            
            # Questions
            "what is", "how to", "why does", "when will", "can you", "where is", 
            "who are you", "explain", "tell me", "help with", "what's the time", "who r u",
            "how are you", "what's your name",
            
            # Complaints
            "bad", "terrible", "awful", "horrible", "not working", "this sucks", "i'm angry", "poor service",
            
            # Compliments
            "good", "great", "excellent", "awesome", "amazing", "wonderful", "fantastic", "you're smart",
            
            # Goodbyes
            "bye", "goodbye", "see you", "later", "farewell", "see ya", "take care", "good night"
        ]
        
        training_labels = (
            [0]*10 + [1]*14 + [2]*8 + [3]*8 + [4]*8
        )
        
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        X = self.vectorizer.fit_transform(training_texts)
        self.classifier = LogisticRegression(max_iter=2000)
        self.classifier.fit(X, training_labels)

    def classify_intent(self, text: str) -> Tuple[str, float]:
        text = text.lower().strip()
        vector = self.vectorizer.transform([text])
        proba = self.classifier.predict_proba(vector)[0]
        predicted_idx = np.argmax(proba)
        return self.intents[predicted_idx], proba[predicted_idx]

    def generate_response(self, intent: str, user_input: str) -> str:
        """Friendly AI-like responses"""
        responses = {
            'greeting': [
                "Hey! Nice to see you 😊",
                "Hello there! How’s your day going?",
                "Hi! What’s up?"
            ],
            'question': [
                f"Hmm interesting 🤔, you asked: '{user_input}'. Let me explain it to you.",
                "Good question! Let me break it down for you.",
                "I like that question, here’s what I think..."
            ],
            'complaint': [
                "Oh no 😟 I’m really sorry you feel that way.",
                "I hear you. Let’s figure this out together.",
                "That doesn’t sound good, can you tell me more?"
            ],
            'compliment': [
                "Aww thanks 🥰 That means a lot!",
                "Glad you think so! You’re awesome too ✨",
                "Thanks! I try my best 💪"
            ],
            'goodbye': [
                "See you soon 👋",
                "Goodbye! Take care 🌸",
                "Catch you later 😎"
            ]
        }
        if intent in responses:
            return random.choice(responses[intent])
        return f"That's interesting! You said: '{user_input}'"

    def respond(self, user_input: str) -> str:
        start_time = time.time()
        self.performance_metrics['total_queries'] += 1
        
        intent, confidence = self.classify_intent(user_input)
        print(f"Debug: Classified '{user_input}' as '{intent}' (confidence: {confidence:.2f})")
        
        if confidence > self.ml_threshold:
            response = self.generate_response(intent, user_input)
            source = 'ml'
            self.performance_metrics['ml_responses'] += 1
        else:
            # fallback = AI-like conversational response
            response = f"That’s a good point! Let me think more about: '{user_input}'"
            source = 'api'
            self.performance_metrics['api_responses'] += 1
        
        self.performance_metrics['last_source'] = source
        self.performance_metrics['response_times'].append(time.time() - start_time)
        return response
