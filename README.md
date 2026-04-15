# ReguGuard: Automated EU AI Act Compliance Auditor

ReguGuard is an Agentic Retrieval-Augmented Generation (RAG) framework designed to automate compliance auditing for the EU AI Act (Regulation 2024/1689). It uses a dual-agent pipeline (Auditor & Judge) and FAISS-based dense vector retrieval to generate highly accurate, legally grounded compliance reports in both human-readable (PDF) and machine-readable (JSON) formats.

## 🚀 Key Features

*   **Agentic RAG**: Grounds LLM reasoning directly in the text of the official EU AI Act.
*   **Dual-Agent Architecture**: Iterative critique via an Auditor and a Judge agent ensures low hallucination and high accuracy.
*   **Runtime Governance**: Enforces hard-blocks for Article 5 prohibited practices before any LLM inference.
*   **Commercial Reporting**: Automatically generates professional Corporate Audit Certificates (PDF).
*   **Compliance Cards**: Emits structured machine-readable validation metadata (JSON).

## 🛠️ Installation & Setup

1. **Clone the repository** (or extract the project folder):
   ```bash
   git clone <your-repository-url>
   cd MiniProject
   ```

2. **Create a Virtual Environment** (Recommended):
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```
   *(Note: You can copy `.env.example` to `.env` and replace the placeholder).*

## 🏃 Usage

To run the compliance pipeline, simply execute:

```bash
python main.py
```

1. The system will load the vector index.
2. You will be prompted: `📝 Enter AI system description:`
3. **Example Input**: *"An AI system for recruitment that scores candidate CVs and predicts job performance for hiring decisions."*
4. ReguGuard will execute the risk classification, generate the report, and output two files:
   *   `AI_Compliance_Report.pdf` (Commercial-grade audit report)
   *   `compliance_card.json` (Machine-readable compliance artifact)

## 📁 Core Structure

*   `main.py`: Core Pipeline Orchestration
*   `rag/`: Dense Vector Retrieval Subsystem (Sentence Transformers & FAISS)
*   `auditor_agent.py`: Dual-Agent Logic & Runtime Governance (Article 5 blocks)
*   `generator.py`: Corporate PDF Report Rendering
*   `evaluator.py`: Validation Metrics Builder (Faithfulness, Relevance, Precision)
*   `finetuner.py`: PEFT/LoRA adaptation pipeline (Unit 4)

---
*Developed for GenAI Mini-Project (SEM-6) by Achyuth, Hiren M P, and Gowtham.*
