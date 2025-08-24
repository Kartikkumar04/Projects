import os
from dotenv import load_dotenv
import requests

load_dotenv()

class OpenRouterChatbot:
    def __init__(self):
        self.api_key = os.getenv('OPENROUTER_API_KEY')
        if not self.api_key:
            raise ValueError("API key not found. Please check your .env file")
        
        self.base_url = "https://openrouter.ai/api/v1"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Text Analysis Project"
        }
    
    def get_models(self):
        """Get list of available models"""
        try:
            response = requests.get(f"{self.base_url}/models", headers=self.headers)
            return response.json().get('data', [])
        except Exception as e:
            print(f"Error fetching models: {e}")
            return []

    def chat(self, prompt, model="openrouter/auto"):
        """Send a chat message"""
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}]
                }
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as err:
            print(f"HTTP Error: {err}")
            print(f"Response: {err.response.text}")
            return None
        except Exception as e:
            print(f"Error: {e}")
            return None

if __name__ == "__main__":
    print("Testing OpenRouter API...")
    bot = OpenRouterChatbot()
    
    # Test 1: List available models
    print("\nFetching available models...")
    models = bot.get_models()
    print(f"Found {len(models)} models")
    print("First 5 models:")
    for model in models[:5]:
        print(f"- {model['id']}")
    
    # Test 2: Simple chat
    print("\nSending test message...")
    response = bot.chat("Hello! What's 2+2?", "openai/gpt-3.5-turbo")
    
    if response:
        print("\nAI Response:")
        print(response['choices'][0]['message']['content'])
    else:
        print("Failed to get response")