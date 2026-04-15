from rag.rag_pipeline import run_rag
from auditor_agent import run_auditor
from generator import generate_report_text, generate_pdf
from evaluator import evaluate
from finetuner import get_finetuning_rationale
import json

print("\n" + "=" * 60)
print("  🛡️  ReguGuard — AI Compliance Auditor")
print("  Agentic RAG System for EU AI Act Compliance")
print("=" * 60 + "\n")

# ─────────────────────────────────────────────────────────────
# Step 1: Input
# ─────────────────────────────────────────────────────────────
system_description = input("📝 Enter AI system description:\n> ").strip()
print()

# ─────────────────────────────────────────────────────────────
# Step 2: RAG — Retrieve Relevant EU AI Act Articles
# ─────────────────────────────────────────────────────────────
print("📚 [1/4] Retrieving relevant EU AI Act articles via RAG...")
rag_output = run_rag(system_description)
laws = [f"{i['id']}: {i['summary']}" for i in rag_output["laws"]]
print(f"   ↳ Retrieved {len(laws)} relevant article(s).\n")

# ─────────────────────────────────────────────────────────────
# Step 3: Dual-Agent Audit (Auditor + Judge)
# ─────────────────────────────────────────────────────────────
print("🤖 [2/4] Running Dual-Agent Compliance Audit...")
audit_output = run_auditor(system_description, rag_output)
print()

# Handle Hard Block (Article 5 Prohibited Practice)
if audit_output.get("HARD_BLOCK"):
    print("🚨 AUDIT HALTED — PROHIBITED PRACTICE")
    print(f"   Article: {audit_output['article']}")
    print(f"   Reason : {audit_output['reason']}\n")
    print("⚠️  No report generated for prohibited systems.")
    print("📄 Compliance Card saved to: compliance_card.json")
    exit(0)

# ─────────────────────────────────────────────────────────────
# Step 4: Evaluate (Validation Metrics)
# ─────────────────────────────────────────────────────────────
print("📊 [3/4] Computing Validation Metrics...")
retrieved_laws_text = [f"{i['id']}: {i['summary']}" for i in rag_output["laws"]]
metrics = evaluate(
    system_description=system_description,
    risk_level=audit_output["risk"],
    issues=audit_output.get("issues", []),
    retrieved_laws=retrieved_laws_text,
    confidence=audit_output.get("confidence"),
)
print(f"   ↳ Faithfulness:      {metrics['faithfulness']:.2f}")
print(f"   ↳ Answer Relevance:  {metrics['answer_relevance']:.2f}")
print(f"   ↳ Context Precision: {metrics['context_precision']:.2f}")
print(f"   ↳ Overall Score:     {metrics['overall_score']:.2f} ({metrics['grade']})")
print()

# Update Compliance Card with Metrics
try:
    with open("compliance_card.json", "r") as f:
        card = json.load(f)
    card["validation_metrics"] = {
        "faithfulness": metrics["faithfulness"],
        "answer_relevance": metrics["answer_relevance"],
        "context_precision": metrics["context_precision"],
        "overall_score": metrics["overall_score"],
        "grade": metrics["grade"]
    }
    with open("compliance_card.json", "w") as f:
        json.dump(card, f, indent=2)
except Exception:
    pass

# ─────────────────────────────────────────────────────────────
# Step 5: Generate Report + PDF
# ─────────────────────────────────────────────────────────────
print("📄 [4/4] Generating Compliance Report and PDF...")
report = generate_report_text(
    audit_output["risk"],
    audit_output["reasoning"],
    audit_output["issues"],
    audit_output["mitigation"],
    laws,
    audit_output["confidence"],
    metrics=metrics
)

print("\n" + "─" * 60)
print("  📋 FINAL COMPLIANCE REPORT")
print("─" * 60)
print(report)

generate_pdf(report, system_description, metrics=metrics)

# ─────────────────────────────────────────────────────────────
# Step 6: Display Compliance Card
# ─────────────────────────────────────────────────────────────
try:
    with open("compliance_card.json", "r") as f:
        card = json.load(f)
    print("\n" + "─" * 60)
    print("  🗂️  COMPLIANCE CARD (Machine-Readable JSON)")
    print("─" * 60)
    print(json.dumps(card, indent=2))
except FileNotFoundError:
    pass

# ─────────────────────────────────────────────────────────────
# Step 7: Fine-Tuning Module Summary (Unit 4)
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("  🔧 UNIT 4: Fine-Tuning Rationale (PEFT/LoRA)")
print("─" * 60)
ft = get_finetuning_rationale()
print(f"  Approach     : {ft['approach']}")
print(f"  Base Model   : {ft['base_model']}")
print(f"  Rationale    : {ft['rationale']}")

print("\n" + "=" * 60)
print("  ✅ ReguGuard Pipeline Complete")
print("  📄 PDF  → AI_Compliance_Report.pdf")
print("  🗂️  JSON → compliance_card.json")
print("=" * 60 + "\n")