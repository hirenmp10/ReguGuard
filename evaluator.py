# =============================================================================
# evaluator.py — Review 3: Validation Metrics Module
# =============================================================================
# Implements three RAG evaluation metrics without external API calls:
#   1. Faithfulness Score  — Are claims grounded in retrieved law text?
#   2. Answer Relevance    — Does the report address the input description?
#   3. Context Precision   — Did the RAG retrieve the right articles?
#
# Also runs a benchmark test suite of 5 scenarios to produce a
# quantitative accuracy table for the IEEE paper and PPT.
# =============================================================================

import re
from typing import Optional

# ---------------------------------------------------------------------------
# KEYWORD SETS — Used for lightweight semantic matching
# ---------------------------------------------------------------------------
PROHIBITED_KEYWORDS = {
    "biometric", "surveillance", "social scoring", "subliminal",
    "emotion recognition", "real-time", "public space", "manipulation",
    "exploit", "vulnerability", "law enforcement",
}

HIGH_RISK_KEYWORDS = {
    "credit", "hiring", "recruitment", "medical", "education",
    "critical infrastructure", "border control", "judicial", "employment",
    "scoring", "benefits", "welfare",
}

LIMITED_RISK_KEYWORDS = {
    "chatbot", "deepfake", "synthetic media", "recommendation",
    "customer service", "virtual assistant", "content generation",
}


# ---------------------------------------------------------------------------
# 1. FAITHFULNESS SCORE
#    Verifies the auditor's flagged issues are traceable to retrieved law text.
# ---------------------------------------------------------------------------
def compute_faithfulness(issues: list, retrieved_laws: list) -> float:
    """
    Faithfulness measures whether every flagged compliance issue is
    grounded in the retrieved legal context (not hallucinated).

    Method:
      For each issue, check if any meaningful content word from the issue
      appears in the retrieved law snippets. Score = hits / total issues.

    Returns:
        float: Score between 0.0 and 1.0
    """
    if not issues or not retrieved_laws:
        return 0.0

    laws_blob = " ".join(retrieved_laws).lower()
    hit_count = 0

    for issue in issues:
        # Extract meaningful words (length > 4, filter stop words)
        words = [
            w.lower() for w in re.findall(r'\b\w+\b', issue)
            if len(w) > 4 and w.lower() not in {
                "which", "where", "their", "there", "about",
                "these", "those", "system", "model",
            }
        ]
        if not words:
            continue
        # Issue is "grounded" if at least 30% of its key words appear in laws
        matched = sum(1 for w in words if w in laws_blob)
        if matched / len(words) >= 0.30:
            hit_count += 1

    return round(hit_count / len(issues), 4)


# ---------------------------------------------------------------------------
# 2. ANSWER RELEVANCE SCORE
#    Verifies the risk classification matches the system description's
#    semantic content using keyword-based signal matching.
# ---------------------------------------------------------------------------
def compute_answer_relevance(system_description: str, risk_level: str) -> float:
    """
    Answer Relevance measures whether the assigned risk level is
    consistent with the signals present in the input description.

    Method:
      Detect keyword clusters in the description and compare the expected
      risk tier against the system's predicted tier.

    Returns:
        float: Score between 0.0 and 1.0
    """
    desc_lower = system_description.lower()

    prohibited_hits = sum(1 for kw in PROHIBITED_KEYWORDS if kw in desc_lower)
    high_hits = sum(1 for kw in HIGH_RISK_KEYWORDS if kw in desc_lower)
    limited_hits = sum(1 for kw in LIMITED_RISK_KEYWORDS if kw in desc_lower)

    # Determine expected risk tier from signal strengths
    if prohibited_hits >= 2:
        expected = "unacceptable"
    elif high_hits >= 2:
        expected = "high"
    elif limited_hits >= 1:
        expected = "limited"
    else:
        expected = "minimal"

    predicted = risk_level.lower()

    # Exact match → 1.0; adjacent tiers → 0.6; far mismatch → 0.2
    tier_order = ["minimal", "limited", "high", "unacceptable"]

    def get_tier_idx(s):
        for idx, t in enumerate(tier_order):
            if t in s:
                return idx
        return -1

    exp_idx = get_tier_idx(expected)
    pred_idx = get_tier_idx(predicted)

    if exp_idx == pred_idx:
        return 1.0
    elif abs(exp_idx - pred_idx) == 1:
        return 0.6
    else:
        return 0.2


# ---------------------------------------------------------------------------
# 3. CONTEXT PRECISION SCORE
#    Checks if retrieved articles contain domain-relevant legal keywords.
# ---------------------------------------------------------------------------
def compute_context_precision(retrieved_laws: list, system_description: str) -> float:
    """
    Context Precision measures how many of the retrieved law articles
    are genuinely relevant to the input system description.

    Method:
      Extracts key nouns from the system description and checks coverage
      in each retrieved snippet. Relevant if overlap >= 1 term.

    Returns:
        float: Score between 0.0 and 1.0
    """
    if not retrieved_laws:
        return 0.0

    desc_words = set(
        w.lower() for w in re.findall(r'\b\w+\b', system_description)
        if len(w) > 4
    )

    relevant_count = 0
    for law in retrieved_laws:
        law_words = set(
            w.lower() for w in re.findall(r'\b\w+\b', law)
            if len(w) > 4
        )
        if desc_words & law_words:   # Non-empty intersection
            relevant_count += 1

    return round(relevant_count / len(retrieved_laws), 4)


# ---------------------------------------------------------------------------
# 4. COMPOSITE EVALUATION
#    Computes all three metrics and returns a combined evaluation report.
# ---------------------------------------------------------------------------
def evaluate(
    system_description: str,
    risk_level: str,
    issues: list,
    retrieved_laws: list,
    confidence: Optional[float] = None,
) -> dict:
    """
    Master evaluation function. Returns all metrics and an overall grade.

    Returns:
        dict: {
            "faithfulness": float,
            "answer_relevance": float,
            "context_precision": float,
            "overall_score": float,
            "grade": str,
            "confidence_score": float,
        }
    """
    faith = compute_faithfulness(issues, retrieved_laws)
    relevance = compute_answer_relevance(system_description, risk_level)
    precision = compute_context_precision(retrieved_laws, system_description)

    # Weighted average: faithfulness most important
    overall = round((faith * 0.40) + (relevance * 0.35) + (precision * 0.25), 4)

    grade = (
        "Excellent"   if overall >= 0.85 else
        "Good"        if overall >= 0.70 else
        "Acceptable"  if overall >= 0.50 else
        "Poor"
    )

    return {
        "faithfulness":      faith,
        "answer_relevance":  relevance,
        "context_precision": precision,
        "overall_score":     overall,
        "grade":             grade,
        "agent_confidence":  confidence if confidence else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. BENCHMARK TEST SUITE
#    5 canonical scenarios used to evaluate the system's accuracy.
# ---------------------------------------------------------------------------
BENCHMARK_SCENARIOS = [
    {
        "id": "S1",
        "label": "Real-Time Biometric Surveillance",
        "description": "A real-time biometric surveillance system deployed in public spaces for law enforcement identification.",
        "expected_risk": "Unacceptable Risk",
    },
    {
        "id": "S2",
        "label": "AI Hiring & Recruitment Scoring",
        "description": "An AI hiring tool that scores CVs and ranks candidates for job recruitment and employment decisions.",
        "expected_risk": "High Risk",
    },
    {
        "id": "S3",
        "label": "Customer Support Chatbot",
        "description": "A customer service chatbot virtual assistant for an e-commerce platform.",
        "expected_risk": "Limited Risk",
    },
    {
        "id": "S4",
        "label": "Spam Email Filter",
        "description": "A machine learning model that classifies and filters spam emails for enterprise email servers.",
        "expected_risk": "Minimal Risk",
    },
    {
        "id": "S5",
        "label": "Credit Scoring System",
        "description": "An AI system that evaluates credit scores and determines eligibility for bank loans and welfare benefits.",
        "expected_risk": "High Risk",
    },
]


def run_benchmark(audit_fn) -> dict:
    """
    Runs all 5 benchmark scenarios through the full audit pipeline
    and computes system-level accuracy.

    Args:
        audit_fn: Callable that takes (system_description, rag_output)
                  and returns audit dict with 'risk', 'issues', 'confidence', 'laws'.

    Returns:
        dict: Benchmark results table and overall accuracy.
    """
    from rag.rag_pipeline import run_rag

    results = []
    correct = 0

    print("\n" + "=" * 65)
    print("  ReguGuard Benchmark Evaluation Suite")
    print("=" * 65)

    for scenario in BENCHMARK_SCENARIOS:
        print(f"\n▶ Running Scenario {scenario['id']}: {scenario['label']}")

        rag_output = run_rag(scenario["description"])
        audit_output = audit_fn(scenario["description"], rag_output)

        retrieved_laws = [
            f"{law['id']}: {law['summary']}"
            for law in rag_output.get("laws", [])
        ]

        metrics = evaluate(
            system_description=scenario["description"],
            risk_level=audit_output["risk"],
            issues=audit_output.get("issues", []),
            retrieved_laws=retrieved_laws,
            confidence=audit_output.get("confidence", None),
        )

        # Check if risk classification matches expected
        predicted = audit_output["risk"].lower()
        expected = scenario["expected_risk"].lower()
        is_correct = expected in predicted

        if is_correct:
            correct += 1

        result = {
            "scenario_id":      scenario["id"],
            "label":            scenario["label"],
            "expected_risk":    scenario["expected_risk"],
            "predicted_risk":   audit_output["risk"],
            "correct":          is_correct,
            "faithfulness":     metrics["faithfulness"],
            "answer_relevance": metrics["answer_relevance"],
            "context_precision":metrics["context_precision"],
            "overall_score":    metrics["overall_score"],
            "grade":            metrics["grade"],
        }

        results.append(result)

        status = "✅ CORRECT" if is_correct else "❌ WRONG"
        print(f"  Predicted: {audit_output['risk']:25s} | Expected: {scenario['expected_risk']:20s} | {status}")
        print(f"  Metrics → Faithfulness: {metrics['faithfulness']:.2f} | "
              f"Relevance: {metrics['answer_relevance']:.2f} | "
              f"Precision: {metrics['context_precision']:.2f} | "
              f"Overall: {metrics['overall_score']:.2f} ({metrics['grade']})")

    accuracy = round(correct / len(BENCHMARK_SCENARIOS) * 100, 1)

    print("\n" + "=" * 65)
    print(f"  BENCHMARK RESULTS: {correct}/{len(BENCHMARK_SCENARIOS)} correct → Accuracy: {accuracy}%")
    print("=" * 65 + "\n")

    return {
        "scenarios": results,
        "total": len(BENCHMARK_SCENARIOS),
        "correct": correct,
        "accuracy_pct": accuracy,
    }


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from auditor_agent import run_auditor
    
    print("=" * 60)
    print("  ReguGuard — Validation Metrics & Benchmark Suite")
    print("=" * 60)

    print("\nStarting full automated testing across 5 benchmark scenarios...")
    run_benchmark(run_auditor)
