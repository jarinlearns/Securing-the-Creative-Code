#scripts/test_api.py,
from models import GoogleGemini

print("--- Testing Gemini API connection ---")

try:
    
    gemini = GoogleGemini()

    
    test_prompt = "Translate the word 'hello' into French."
    print(f"Sending prompt: '{test_prompt}'")

    
    response = gemini.generate_text(test_prompt)

    
    if response:
        print(f"---  SUCCESS! API Response: {response} ---")
    else:
        print("---  FAILED: Received an empty response from the API. ---")

except Exception as e:
    print(f"---  FAILED: An error occurred. Check your API key and installation. ---")
    print(f"Error: {e}")