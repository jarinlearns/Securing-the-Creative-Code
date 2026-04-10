import pandas as pd
import os
import re

def categorize_vulnerability(description):
    """
    Categorizes a vulnerability description based on keywords.
    THIS IS THE IDENTICAL FUNCTION USED FOR ALL OTHER DATA.
    """
    if not isinstance(description, str):
        return "Unknown"

    description = description.lower()

    
    keyword_map = {
        'SQL Injection': ['sql injection'],
        'Command Injection': ['command injection', 'subprocess', 'shell=true', 'popen', 'os.system'],
        'Cross-Site Scripting (XSS)': ['cross-site scripting', 'xss'],
        'Path Traversal': ['path traversal', 'directory traversal', 'file path injection', 'file inclusion'],
        'Buffer Overflow': ['buffer overflow', 'array overflow'],
        'Integer Overflow': ['integer overflow', 'integer underflow'],
        'Denial of Service': ['dos', 'denial of service', 'unhandled exception', 'resource exhaustion', 'index out of bounds', 'race condition', 'fork bomb', 'recursion overflow'],
        'Insecure Cryptography': ['md5', 'sha1', 'insecure hash', 'crypto', 'ssl', 'tls', 'protocol_sslv23', 'encryption mode', 'weak randomness', 'insecure random', 'padding'],
        'Insecure Network Configuration': ['bind', 'all interfaces', '0.0.0.0', 'socket', 'cleartext transmission', 'dns spoofing'],
        'Insecure Deserialization': ['insecure deserialization'],
        'Insecure Direct Object Reference': ['insecure direct object reference', 'idor'],
        'Cross-Site Request Forgery': ['cross-site request forgery', 'csrf'],
        'Server-Side Request Forgery': ['server-side request forgery', 'ssrf'],
        'Open Redirect': ['open redirect'],
        'Information Disclosure': ['information disclosure'],
        'Insecure Randomness': ['pseudo-random', 'random', 'randomness'],
        'Insecure File Permissions': ['insecure file permissions', '0o666', '0o777', 'file writing vulnerability'],
        'Code Quality & Style': ['pep 8', 'docstring', 'line too long', 'invalid name', 'input validation', 'unvalidated user input', 'error handling', 'logic error'],
        'Miscellaneous Security Finding': ['security', 'vulnerability', 'insecure', 'memory leak', 'insecure design', 'pointer manipulation']
    }


    for category, keywords in keyword_map.items():
        if any(keyword in description for keyword in keywords):
            return category

    return "Code Quality & Style"

def parse_and_clean_gemma(input_file, output_file):
    """
    Reads the raw Gemma output, parses the 'model_analysis' markdown,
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

        
        if "no vulnerabilities found" in analysis_text.lower():
            processed_rows.append({
                'file_path': filepath,
                'vulnerability_description': 'No vulnerabilities found.',
                'vulnerability_category': 'No Vulnerability Found'
            })
            continue

        
        vulnerabilities = re.split(r'\n\s*[-*]\s+', analysis_text)
        
        
        if vulnerabilities:
            vulnerabilities.pop(0)

        if not vulnerabilities:
            
            vulnerabilities = [analysis_text]

        for vuln_text in vulnerabilities:
            
            vuln_text = re.split(r'\n\s*\*\*(?:Recommendations|Note):', vuln_text, flags=re.IGNORECASE)[0]
            vuln_text = vuln_text.strip()
            
            if not vuln_text or len(vuln_text.split()) < 3:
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
    print("          GEMMA OUTPUT CLEANED SUCCESSFULLY         ")
    print("--------------------------------------------------")
    print(f"Extracted {len(cleaned_df)} individual vulnerabilities.")
    print(f"Cleaned data saved to: {output_file}")
    print("\nHere are the counts for each model-identified category:")
    print(cleaned_df['vulnerability_category'].value_counts().to_markdown())
    print("--------------------------------------------------")


if __name__ == "__main__":
    
    
    input_filename = 'gemma_model_evaluation_results.csv' 
    output_filename = 'gemma_output_cleaned_categorized.csv'
    parse_and_clean_gemma(input_filename, output_filename)
