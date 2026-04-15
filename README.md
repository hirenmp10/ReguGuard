# ReguGuard: AI Compliance Auditor

ReguGuard is an Agentic Retrieval-Augmented Generation (RAG) framework designed for automated EU AI Act compliance auditing. It evaluates plain-language descriptions of AI systems, checks for prohibited practices, assesses risk levels, and generates formal, structured audit reports.

## 🚀 Key Features
- **Runtime Governance**: Immediate "Hard Blocks" for prohibited AI practices (Article 5).
- **Dual-Agent Architecture**: An Auditor Agent and a Judge Agent iteratively score and refine audits.
- **RAG-Powered Legal Grounding**: Uses FAISS vector search over the official EU AI Act to ground generation in actual law, avoiding LLM hallucination.
- **Commercial PDF Reports**: Outputs a highly professional, formatted `AI_Compliance_Report.pdf` ready for executive review.
- **Machine-Readable Metadata**: Generates `compliance_card.json` artifact for programmatic AI auditing pipelines.

## 🛠️ Setup Instructions

### 1. Pre-requisites
- **Python 3.10+**
- A **Groq API Key** for agentic reasoning (Llama 3 models are used via Groq).

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Create a file named `.env` in the root of your project directory and add your Groq API key:
```env
GROQ_API_KEY=your_actual_groq_api_key_here
```

## 🏃 Running the Application

To run the full end-to-end audit pipeline, execute `main.py` in your terminal:

```bash
# Windows (Powershell) Users may want to force UTF-8 encoding for emojis
$env:PYTHONIOENCODING="utf-8"
$env:TRANSFORMERS_NO_TF="1"
python main.py
```

When prompted `Enter AI system description:`, you can enter scenarios such as:
- *An AI system for recruitment that scores candidate CVs and predicts job performance for hiring decisions.* (High Risk)
- *A social scoring system deployed by the government based on citizen behavior.* (Unacceptable / Hard Block)

## 📡 Version Control & Pushing to GitHub

To push this finalized project to your GitHub repository, follow these steps in your terminal:

1. **Create the Initial Commit (All necessary files are tracked):**
```bash
git add .
git commit -m "feat: initial commit of ReguGuard final golden version"
```

2. **Link Your GitHub Repository (Replace `<YOUR_GITHUB_URL>` with your actual empty repo URL):**
```bash
git remote add origin <YOUR_GITHUB_URL>
```

3. **Set the main branch and push:**
```bash
git branch -M main
git push -u origin main
```
