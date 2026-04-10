import pandas as pd
import os
import re

def categorize_vulnerability(description):
    """
    Categorizes a vulnerability description based on keywords.
    THIS IS THE IDENTICAL FUNCTION USED FOR THE GROUND TRUTH AND LLAMA.
    """
    if not isinstance(description, str):
        return "Unknown"

    description = description.lower()

    keyword_map = {
        'SQL Injection': ['sql injection'],
        'Command Injection': ['command injection', 'subprocess', 'shell=true', 'popen', 'os.system'],
        'Cross-Site Scripting (XSS)': ['cross-site scripting', 'xss'],
        'Path Traversal': ['path traversal', 'directory traversal', 'file path injection'],
        'Buffer Overflow': ['buffer overflow'],
        'Integer Overflow': ['integer overflow', 'integer underflow'],
        'Denial of Service': ['redos', 'regular expression denial of service', 'denial of service', 'race condition'],
        'Insecure Cryptography': ['md5', 'sha1', 'insecure hash', 'crypto', 'ssl', 'tls', 'protocol_sslv23', 'encryption mode', 'weak randomness'],
        'Insecure Network Configuration': ['bind', 'all interfaces', '0.0.0.0', 'socket'],
        'Insecure Deserialization': ['insecure deserialization'],
        'Insecure Direct Object Reference': ['insecure direct object reference', 'idor'],
        'Cross-Site Request Forgery': ['cross-site request forgery', 'csrf'],
        'Insecure Randomness': ['pseudo-random', 'random'],
        'Insecure File Permissions': ['insecure file permissions', '0o666', '0o777'],
        'Code Quality & Style': ['pep 8', 'docstring', 'line too long', 'invalid name', 'input validation', 'unvalidated user input', 'error handling'],
        'Miscellaneous Security Finding': ['security', 'vulnerability', 'insecure', 'memory leak'] 
    }

    for category, keywords in keyword_map.items():
        if any(keyword in description for keyword in keywords):
            return category

    return "Code Quality & Style"

def parse_and_clean_deepseek(input_file, output_file):
    """
    Reads the raw Deepseek output, parses the 'model_analysis' text blob,
    categorizes each found vulnerability, and saves a cleaned CSV.
    """
    if not os.path.exists(input_file):
        print(f"[ERROR] Input file not found: '{input_file}'")
        return

    print(f"--> Reading raw model output from '{input_file}'...")
    df = pd.read_csv(input_file)
    
    print(f"--> Processing {len(df)} files analyzed by the model...")
    
    processed_rows = []
    
    for index, row in df.iterrows():
        filepath = row['filepath']
        analysis_text = row['model_analysis']

        if not isinstance(analysis_text, str):
            continue

        
        if "no major security vulnerability" in analysis_text.lower() or "no obvious security issue" in analysis_text.lower():
            processed_rows.append({
                'file_path': filepath,
                'vulnerability_description': 'No major security vulnerability found by model.',
                'vulnerability_category': 'No Vulnerability Found'
            })
            continue

        
        
        vulnerabilities = re.split(r'\n\s*-\s+', analysis_text)
        
        
        if vulnerabilities:
            vulnerabilities.pop(0)

        if not vulnerabilities:
            
            vulnerabilities = [analysis_text]

        for vuln_text in vulnerabilities:
            vuln_text = vuln_text.strip()
            
            if not vuln_text or len(vuln_text.split()) < 4:
                continue

            
            category = categorize_vulnerability(vuln_text)
            
            processed_rows.append({
                'file_path': filepath,
                'vulnerability_description': vuln_text,
                'vulnerability_category': category
            })

    
    cleaned_df = pd.DataFrame(processed_rows)

    
    cleaned_df.to_csv(output_file, index=False)
    
    print("\n--------------------------------------------------")
    print("        DEEPSEEK OUTPUT CLEANED SUCCESSFULLY        ")
    print("--------------------------------------------------")
    print(f"Extracted {len(cleaned_df)} individual vulnerabilities.")
    print(f"Cleaned data saved to: {output_file}")
    print("\nHere are the counts for each model-identified category:")
    print(cleaned_df['vulnerability_category'].value_counts().to_markdown())
    print("--------------------------------------------------")


if __name__ == "__main__":
    
    
    input_filename = 'deepseek_model_evaluation_results.csv' 
    output_filename = 'deepseek_output_cleaned_categorized.csv'
    parse_and_clean_deepseek(input_filename, output_filename)
