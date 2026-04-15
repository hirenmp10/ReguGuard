import os
import json
from enum import Enum
from typing import List
from pydantic import BaseModel, field_validator
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

# ==========================================
# API KEY (from .env)
# ==========================================
REAL_API_KEY = os.getenv("GROQ_API_KEY")

# ==========================================
# ARTICLE 5 — RUNTIME GOVERNANCE (HARD BLOCK)
# Based on: Abouelmehdi et al. (2024), Governance-as-a-Service
# If a system description matches prohibited practices, the system
# refuses to audit and issues a HARD BLOCK response immediately.
# ==========================================
PROHIBITED_PATTERNS = [
    "social scoring",
    "real-time biometric identification in public",
    "subliminal manipulation",
    "exploit vulnerabilities",
    "emotion recognition in workplace",
    "emotion recognition in school",
    "indiscriminate scraping of facial images",
    "predictive policing based on profiling",
]

def check_prohibited_practices(system_description: str) -> dict | None:
    """
    Checks if the system description triggers Article 5 prohibited practices.
    Returns a hard-block dict if prohibited, or None if safe to proceed.
    """
    desc_lower = system_description.lower()
    for pattern in PROHIBITED_PATTERNS:
        if pattern in desc_lower:
            return {
                "HARD_BLOCK": True,
                "article": "Article 5 — EU AI Act",
                "reason": (
                    f"The described system matches a prohibited AI practice: '{pattern}'. "
                    "Deployment of this system within the EU is strictly forbidden. "
                    "ReguGuard cannot process an audit for prohibited-practice systems."
                ),
                "risk": "Unacceptable Risk",
                "reasoning": (
                    "This system falls under prohibited AI practices per Article 5 of the EU AI Act. "
                    "Real-time biometric surveillance, social scoring, and subliminal manipulation "
                    "are categorically banned irrespective of safeguards."
                ),
                "issues": [
                    f"System matches prohibited pattern: '{pattern}'",
                    "Deployment is illegal under Article 5 of the EU AI Act",
                    "No conformity pathway exists for this system category",
                ],
                "mitigation": [
                    "Discontinue the system immediately",
                    "Consult legal counsel specializing in EU AI law",
                    "Redesign the system to exclude prohibited capabilities",
                ],
                "confidence": 0.99,
            }
    return None


# ==========================================
# DATA STRUCTURES
# ==========================================
class RiskLevel(str, Enum):
    UNACCEPTABLE = "Unacceptable Risk"
    HIGH = "High Risk"
    LIMITED = "Limited Risk"
    MINIMAL = "Minimal Risk"


class ComplianceIssue(BaseModel):
    flagged_item: str
    explanation: str


class AIAuditResult(BaseModel):
    risk_level: RiskLevel
    data_type: str
    compliance_issues: List[ComplianceIssue]
    reasoning: str
    mitigation_steps: List[str]
    confidence_score: float

    @field_validator("risk_level", mode="before")
    @classmethod
    def normalize_risk_level(cls, v):
        mapping = {
            "UNACCEPTABLE RISK": "Unacceptable Risk",
            "HIGH RISK": "High Risk",
            "LIMITED RISK": "Limited Risk",
            "MINIMAL RISK": "Minimal Risk"
        }
        if isinstance(v, str):
            return mapping.get(v.strip().upper(), v)
        return v


# ==========================================
# PROMPTS
# ==========================================
AUDITOR_PROMPT = """
You are an expert EU AI Act Auditor.

CRITICAL RISK CLASSIFICATION RULES:
- Unacceptable Risk: Real-time biometric surveillance in public, social scoring, cognitive behavioral manipulation, exploiting vulnerabilities.
- High Risk: Biometrics, critical infrastructure, education, employment (hiring/recruitment), credit scoring, essential private/public services, law enforcement.
- Limited Risk: GenAI, chatbots, deepfakes, emotion recognition (requires transparency only).
- Minimal Risk: Spam filters, video games, inventory management, basic data processing (no specific obligations).

Your tasks:
1. Classify the exact risk tier based strictly on the rules above and retrieved laws.
2. Identify at least 3 relevant compliance issues. (If Minimal Risk, list minor best-practice issues).
3. Provide mitigation steps.
4. Provide a confidence score (0.0 to 1.0).

Return ONLY the structured output.
"""

JUDGE_PROMPT = """
You are a strict EU AI Act Compliance Judge reviewing an Auditor's draft.

Review the Auditor's classification carefully against these definitions:
- High Risk MUST be strictly limited to critical infrastructure, employment, credit scoring, law enforcement, education, or healthcare.
- Regular IT systems (spam filters, inventory) are MINIMAL RISK. Do not over-classify them as High Risk.
- Chatbots and synthetic media are LIMITED RISK.

Your tasks:
1. Fix any over-classification (e.g. downgrading a spam filter from High to Minimal Risk).
2. Refine the reasoning to be robust and legally sound.
3. Ensure the final output is extremely accurate. 

Return ONLY the FINAL structured output.
"""


# ==========================================
# CORE FUNCTION (DUAL AGENT)
# ==========================================
def run_dual_agent(ai_system_description: str, rag_output: dict):

    # Convert laws to text
    laws_text = "\n".join(
        [f"{i['id']}: {i['summary']}" for i in rag_output.get("laws", [])]
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        api_key=REAL_API_KEY
    )

    structured_llm = llm.with_structured_output(AIAuditResult)

    auditor_prompt = ChatPromptTemplate.from_messages([
        ("system", AUDITOR_PROMPT),
        ("human",
         "Relevant Laws:\n{laws}\n\nAudit:\n{system_desc}")
    ])

    judge_prompt = ChatPromptTemplate.from_messages([
        ("system", JUDGE_PROMPT),
        ("human",
         "System:\n{system_desc}\n\nAudit:\n{audit_output}\n\nLaws:\n{laws}")
    ])

    auditor_chain = auditor_prompt | structured_llm
    judge_chain = judge_prompt | structured_llm

    # Step 1: Auditor
    print("  🔍 Auditor Agent analysing system...")
    audit_result = auditor_chain.invoke({
        "system_desc": ai_system_description,
        "laws": laws_text
    })

    # Step 2: Judge
    print("  ⚖️  Judge Agent reviewing findings...")
    final_result = judge_chain.invoke({
        "system_desc": ai_system_description,
        "audit_output": audit_result,
        "laws": laws_text
    })

    return final_result


# ==========================================
# COMPLIANCE CARD GENERATOR
# Based on: Marino et al. (2024) — Compliance Cards
# Produces a machine-readable JSON artifact alongside the PDF report.
# ==========================================
def generate_compliance_card(
    system_description: str,
    result,
    laws: List[str],
) -> dict:
    """
    Generates a machine-readable Compliance Card (JSON) as proposed by
    Marino et al. (2024). This structured metadata artifact enables
    downstream automated compliance tooling to parse and act on the audit.
    """
    return {
        "compliance_card_version": "1.0",
        "standard": "EU AI Act (Regulation 2024/1689)",
        "system_description": system_description,
        "risk_classification": result.risk_level.value,
        "data_type": result.data_type,
        "confidence_score": result.confidence_score,
        "reasoning_summary": result.reasoning[:300],
        "compliance_issues": [
            {
                "item": issue.flagged_item,
                "explanation": issue.explanation,
            }
            for issue in result.compliance_issues
        ],
        "mitigation_steps": result.mitigation_steps,
        "relevant_articles": laws[:5],
        "audit_status": "COMPLIANT" if result.risk_level in [
            RiskLevel.MINIMAL, RiskLevel.LIMITED
        ] else "NON_COMPLIANT_REQUIRES_ACTION",
    }


# ==========================================
# CONVERT OUTPUT TO DICTIONARY
# ==========================================
def convert_to_dict(result: AIAuditResult):
    return {
        "risk": result.risk_level.value,
        "reasoning": result.reasoning,
        "issues": [i.flagged_item for i in result.compliance_issues],
        "mitigation": result.mitigation_steps,
        "confidence": result.confidence_score,
        "data_type": result.data_type,
    }


# ==========================================
# FINAL FUNCTION FOR MAIN.PY
# ==========================================
def run_auditor(system_description, rag_output):
    """
    Entry point for the auditing pipeline.
    Step 0: Check for Article 5 prohibited practices (Hard Block).
    Step 1: Run dual-agent audit.
    Step 2: Generate compliance card.
    Returns audit dict + compliance card.
    """
    # --- RUNTIME GOVERNANCE CHECK (Article 5) ---
    hard_block = check_prohibited_practices(system_description)
    if hard_block:
        print("\n🚨 HARD BLOCK TRIGGERED — PROHIBITED PRACTICE DETECTED")
        print(f"   {hard_block['reason']}\n")

        # Still generate a compliance card for the blocked system
        card = {
            "compliance_card_version": "1.0",
            "standard": "EU AI Act (Regulation 2024/1689)",
            "system_description": system_description,
            "risk_classification": "Unacceptable Risk",
            "audit_status": "HARD_BLOCKED_ARTICLE_5",
            "reason": hard_block["reason"],
        }
        # Save the card
        with open("compliance_card.json", "w") as f:
            json.dump(card, f, indent=2)

        return hard_block

    # --- DUAL AGENT AUDIT ---
    laws = rag_output.get("laws", [])
    result = run_dual_agent(system_description, rag_output)
    audit_dict = convert_to_dict(result)

    # --- COMPLIANCE CARD GENERATION ---
    law_strings = [f"{l['id']}: {l['summary']}" for l in laws]
    card = generate_compliance_card(system_description, result, law_strings)

    with open("compliance_card.json", "w") as f:
        json.dump(card, f, indent=2)

    print("\n✅ Compliance Card saved to: compliance_card.json")
    return audit_dict