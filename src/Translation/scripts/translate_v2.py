
import os
import time
from tqdm import tqdm
from models import GoogleGemini 



SOURCE_DIR = "../data/FormAI V2 C files/"
TARGET_DIR = "../data/FormAI V2 Python files/"


def get_processed_files(directory):
    """Gets a set of filenames that already exist in the target directory."""
    if not os.path.exists(directory):
        os.makedirs(directory)
        return set()
    return set(os.listdir(directory))

def translate_c_to_python(c_code_content):
    """Builds the prompt and calls the Gemini model."""
    prompt = f"""
    Translate the following C code into Python.
    The Python code should be functionally equivalent to the C code.
    Ensure the Python code is well-structured and follows Pythonic conventions (e.g., PEP 8).
    Do not include any conversational preamble or explanations in your response, only the Python code itself.
    If the C code includes comments, try to preserve them or create equivalent Python comments.

    C Code:
    ```c
    {c_code_content}
    ```

    Python Code:
    """
    
    gemini = GoogleGemini()
    python_code = gemini.generate_text(prompt)
    
    
    if python_code.startswith("```python"):
        python_code = python_code[9:]
    if python_code.endswith("```"):
        python_code = python_code[:-3]
        
    return python_code.strip()


def main():
    """Main function to run the translation process."""
    print("--- Starting Translation for FormAI v2 ---")
    
    
    processed_files = get_processed_files(TARGET_DIR)
    print(f"Found {len(processed_files)} already-translated files. Resuming...")

    
    source_files = [f for f in os.listdir(SOURCE_DIR) if f.endswith('.c')]
    
    
    files_to_translate = [f for f in source_files if f.replace('.c', '.py') not in processed_files]
    
    if not files_to_translate:
        print("--- All files have already been translated. Nothing to do. ---")
        return

    print(f"--- Translating {len(files_to_translate)} new files... ---")

    
    for filename in tqdm(files_to_translate, desc="Translating files"):
        source_path = os.path.join(SOURCE_DIR, filename)
        target_filename = filename.replace('.c', '.py')
        target_path = os.path.join(TARGET_DIR, target_filename)

        try:
            with open(source_path, 'r', errors='ignore') as f:
                c_content = f.read()

            if not c_content.strip():
                continue

            
            python_content = translate_c_to_python(c_content)

            
            with open(target_path, 'w', encoding='utf-8') as f:
                f.write(python_content)
            
            
            time.sleep(.3)

        except Exception as e:
            print(f"Could not process {filename}. Error: {e}")
            continue

    print("\n--- ✅ Translation process complete! ---")


if __name__ == "__main__":
    main()