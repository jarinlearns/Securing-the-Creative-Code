# Securing the Creative Code: An Investigation into the Security Aspects of AI-Generated Code

## Overview
Large Language Models (LLMs) are transforming software development, but they inherently learn and reproduce insecure coding patterns from their public training data. This project investigates the unique security vulnerabilities embedded in AI-generated code, evaluates the effectiveness of existing Static Application Security Testing (SAST) tools, and demonstrates a methodology for fine-tuning open-source LLMs to act as specialized, highly accurate vulnerability detectors.

## Datasets & Data Preparation
The research relied on creating a rich, cross-language dataset with verified ground truth:
* **Base Datasets:** Utilized the **FormAI v1** (112,000 C programs) and **FormAI v2** (306,000 C programs) datasets. These are crucial because they include high-fidelity "ground truth" vulnerability labels derived from formal verification, effectively eliminating false positives.
* **Cross-Language Translation:** To simulate a realistic AI workflow and study vulnerability inheritance, the entire C codebase was programmatically translated into Python using the **Gemini 2.0 Flash** model.
* **Contextual Training Dataset:** For the final model fine-tuning phase, we constructed a balanced, high-quality dataset of **7,778 full Python code files**. This dataset included both vulnerable files (with categorized flaws) and verified secure files, capped at the 95th percentile of token length to accommodate hardware constraints.

## Models Evaluated
We evaluated and fine-tuned several prominent open-source models using Supervised Fine-Tuning (SFT) with QLoRA, and compared them against a state-of-the-art general-purpose model:
* **Code Llama 7B Instruct**
* **Deepseek Coder 6.7B Instruct**
* **Gemma 7B Instruct**
* **Baseline:** **Gemini 2.5 Pro** (used for zero-shot baseline comparison)

## Key Results & Metrics

### 1. SAST Tool Effectiveness (AST vs. AI-Driven)
Our analysis of the translated Python dataset using a suite of 5 tools (Cppcheck, Flawfinder, Pylint, Bandit, Semgrep, Snyk, and Vulnhuntr) revealed a massive difference in tool behavior:
* **AST-Based Tools:** Detected **1,648,326 issues (86.5%)**, consisting of a massive volume of code quality and style warnings (high noise).
* **AI-Driven/Hybrid Tools:** Detected **257,546 issues (13.5%)**, demonstrating significantly better precision in identifying high-severity, context-dependent vulnerabilities (e.g., Insecure Cryptography, Path Traversal, Command Injection) with less noise.

### 2. Fine-Tuning Performance: Naive vs. Contextual Training
* **The Naive Approach:** Initially training models on isolated, vulnerable snippets (~40,000 snippets) failed. While optimization improved Recall (e.g., Llama's recall jumped to 0.6434), Precision remained completely unusable (0.0734). The models learned to find flaws but could not distinguish them from false positives because they lacked examples of secure code.
* **The Contextual Approach:** Training on the 7,778 full, balanced code files yielded drastically better results. 

### 3. Final Model Comparison (Llama vs. Gemini)
Our best fine-tuned model (**Llama Filtered**) was compared against the **Gemini 2.5 Pro** general-purpose model. The specialized 7B model significantly outperformed the massive general model across all key metrics:

| Metric | Code Llama 7B (Filtered) | Gemini 2.5 Pro (Zero-Shot) |
| :--- | :--- | :--- |
| **Precision** | **0.2940** | 0.1118 |
| **Recall** | **0.7155** | 0.2001 |
| **F1-Score** | **0.4168** | 0.1434 |

*(Note: "Filtered" indicates that if the model explicitly outputted the word "secure", hallucinated vulnerability tags were ignored, providing the true measure of its classification performance).*

## Discussion & Conclusions
* **Single Tools are Insufficient:** A layered, multi-tool SAST approach is strictly necessary to properly audit AI-generated code.
* **Vulnerability Transformation:** When AI translates code between languages (e.g., C to Python), some memory vulnerabilities (like Buffer Overflows) are mitigated by the new language, but the AI often introduces entirely new, language-specific flaws (like Command Injection or Insecure Deserialization).
* **Specialization Wins:** For specialized tasks like security auditing, a smaller, 7B parameter model that is intelligently fine-tuned on a high-quality, contextual dataset is far more effective than a much larger, general-purpose LLM.

## Future Work
* Scale up the methodology by replicating the study with larger open-source models (e.g., 70B+ parameters) and more extensive datasets.
* Investigate advanced training methods like Reinforcement Learning from Human Feedback (RLHF) for further refinement.
* Expand the vulnerability mapping and analysis to other popular programming languages such as JavaScript, Java, and C++.
