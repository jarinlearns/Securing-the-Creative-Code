# verify_key.py
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if api_key:
    print(f"✅ Success! API key found: {api_key[:5]}...{api_key[-4:]}")
else:
    print("❌ Error: API key not found. Check your .env file's name and location.")
