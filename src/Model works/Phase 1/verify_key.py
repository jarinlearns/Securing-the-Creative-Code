
import os
from dotenv import load_dotenv


load_dotenv()


api_key = os.getenv("GOOGLE_API_KEY")

if api_key:
    
    print(f"✅ Success! API key found: {api_key}")
else:
    print("❌ Error: API key not found. Check your .env file's name and location.")