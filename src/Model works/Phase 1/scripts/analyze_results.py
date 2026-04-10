
import pandas as pd


RESULTS_PATH = "../data/processed/model_evaluation_results.csv"


print(f"--- Loading your model's results from {RESULTS_PATH} ---")
try:
    model_results_df = pd.read_csv(RESULTS_PATH)
    print("--- ✅ Results loaded successfully ---\n")
except FileNotFoundError:
    print(f"--- ❌ Error: Could not find the results file at {RESULTS_PATH} ---")
    exit()



model_results_df.dropna(subset=['model_analysis'], inplace=True)

model_results_df = model_results_df[model_results_df['model_analysis'].str.len() > 20]

vulnerability_found_count = len(model_results_df)
total_files_scanned = 100 

print(f"Total files scanned in test run: {total_files_scanned}")
print(f"Files where your model found and described a potential vulnerability: {vulnerability_found_count}")
if total_files_scanned > 0:
    detection_rate = (vulnerability_found_count / total_files_scanned) * 100
    print(f"Model Detection Rate on this sample: {detection_rate:.2f}%")


if vulnerability_found_count > 0:
    print("\n--- Top 5 Most Common Vulnerability Analyses ---")
    
    model_results_df['analysis_summary'] = model_results_df['model_analysis'].str.slice(0, 60)
    print(model_results_df['analysis_summary'].value_counts().nlargest(5))

    print("\n--- Example of a Detailed Analysis ---")
    
    example_row = model_results_df.iloc[0]
    print(f"File: {example_row['filepath']}")
    print("Model's full analysis:")
    print(example_row['model_analysis'])