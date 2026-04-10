# scripts/models.py
import os
import google.generativeai as genai
from dotenv import load_dotenv

class GoogleGemini:
    """
    A wrapper class for the Google Gemini Pro API.
    """
    def __init__(self):
        """
        Initializes the Gemini model.
        """
        load_dotenv()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env file.")
        
        genai.configure(api_key=self.api_key)
        
        # Model configuration
        self.generation_config = {
            "temperature": 0.1,
            "top_p": 0.9,
            "top_k": 32,
            "max_output_tokens": 8192,
        }
        self.safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        self.model = genai.GenerativeModel(
            model_name="gemini-2.5-pro",
            generation_config=self.generation_config,
            safety_settings=self.safety_settings
        )

    def generate_text(self, prompt):
        """
        Generates text using the gemini-2.5-pro model.
        """
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except IndexError:
            return "Error: Received an empty response from the API."
        except Exception as e:
            return f"An unexpected error occurred: {e}"