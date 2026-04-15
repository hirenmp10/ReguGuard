from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.lib.colors import grey, HexColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from datetime import datetime
import re

# ==========================================
# 🔥 BRANDING CONSTANTS
# ==========================================
PRIMARY_COLOR = HexColor("#1A237E")  # Deep Navy Blue
SECONDARY_COLOR = HexColor("#455A64") # Slate Grey
ACCENT_COLOR = HexColor("#2E7D32")    # Audit Green

# ==========================================
# 🔥 HEADER & FOOTER
# ==========================================
def draw_header_footer(canvas_obj, doc):
    canvas_obj.saveState()
    
    # Header: Top Bar
    canvas_obj.setFillColor(PRIMARY_COLOR)
    canvas_obj.rect(0, 810, 600, 40, fill=1)
    
    # Company Name in Header
    canvas_obj.setFont("Helvetica-Bold", 14)
    canvas_obj.setFillColor(colors.white)
    canvas_obj.drawString(50, 825, "REGUGUARD AI GOVERNANCE — OFFICIAL AUDIT REPORT")
    
    # Footer: Bottom Bar
    canvas_obj.setFillColor(SECONDARY_COLOR)
    canvas_obj.rect(0, 0, 600, 30, fill=1)
    
    # Footer Text
    canvas_obj.setFont("Helvetica", 9)
    canvas_obj.setFillColor(colors.white)
    canvas_obj.drawCentredString(300, 10, "COMMERCIAL CONFIDENTIAL | © 2024 ReguGuard Systems. All Rights Reserved.")
    
    # Certified Audit Watermark
    canvas_obj.setFont("Helvetica-Bold", 60)
    canvas_obj.setFillColor(grey, alpha=0.05)
    canvas_obj.translate(300, 400)
    canvas_obj.rotate(45)
    canvas_obj.drawCentredString(0, 0, "CERTIFIED AUDIT")
    
    canvas_obj.restoreState()

# ==========================================
# 🔹 TEXT GENERATION (FOR CONSOLE DISPLAY)
# ==========================================
def generate_report_text(risk, reasoning, issues, mitigation, laws, confidence, metrics=None):
    confidence_percent = int(confidence * 100) if isinstance(confidence, (int, float)) else confidence

    report = "AI COMPLIANCE REPORT\nReguGuard AI System\n\n"
    report += f"AI IMPACT ASSESSMENT:\nRisk Level: {risk}\nConfidence Score: {confidence_percent}%\n{reasoning}\n\n"
    report += "COMPLIANCE ISSUES:\n"
    for i, issue in enumerate(issues, 1):
        report += f"{i}. {issue}\n"
    report += "\nMITIGATION:\n"
    for i, m in enumerate(mitigation, 1):
        report += f"{i}. {m}\n"
    report += "\nLAWS:\n"
    for i, law in enumerate(laws, 1):
        report += f"{i}. {law[:120]}...\n"
        
    if metrics:
        report += f"\nRELIABILITY METRICS:\n"
        for k, v in metrics.items():
            report += f"{k}: {v}\n"
            
    return report

# ==========================================
# 🔹 PDF GENERATION (COMMERCIAL GRADE)
# ==========================================
def generate_pdf(report_text, system_description, metrics=None):
    doc = SimpleDocTemplate(
        "AI_Compliance_Report.pdf",
        pagesize=A4,
        rightMargin=50, leftMargin=50, topMargin=60, bottomMargin=50
    )

    styles = getSampleStyleSheet()
    
    # Custom Corporate Styles
    title_style = ParagraphStyle(
        name="CorpTitle", fontSize=26, textColor=PRIMARY_COLOR, 
        spaceAfter=10, fontName="Helvetica-Bold", leading=32
    )
    subtitle_style = ParagraphStyle(
        name="CorpSubtitle", fontSize=12, textColor=SECONDARY_COLOR, 
        spaceAfter=30, fontName="Helvetica", leading=14
    )
    section_title = ParagraphStyle(
        name="SectionHeading", fontSize=14, textColor=PRIMARY_COLOR, 
        spaceAfter=10, spaceBefore=18, fontName="Helvetica-Bold"
    )
    normal_style = ParagraphStyle(name="Normal", fontSize=10.5, leading=16, textColor=colors.black)
    
    content = []
    lines = report_text.split("\n")

    # 1. HEADER SECTION
    content.append(Paragraph("Compliance Audit Report", title_style))
    content.append(Paragraph(f"Issued by ReguGuard Governance Service | Date: {datetime.now().strftime('%Y-%m-%d')}", subtitle_style))

    # 2. SYSTEM IDENTIFICATION
    content.append(Paragraph("SYSTEM OVERVIEW", section_title))
    content.append(Paragraph(f"<b>Audit Target:</b> {system_description.strip()}", normal_style))
    content.append(Spacer(1, 15))

    # 3. PARSE DATA FROM TEXT
    risk, confidence, reasoning = "", "", ""
    issues, mitigation, laws = [], [], []
    perf_metrics = {}
    current = None

    for line in lines:
        line = line.strip()
        if not line: continue
        if "Risk Level" in line: risk = line.split(":", 1)[-1].strip()
        elif "Confidence Score" in line: confidence = line.split(":", 1)[-1].strip()
        elif "AI IMPACT ASSESSMENT" in line: current = "impact"; continue
        elif "COMPLIANCE ISSUES" in line: current = "issues"; continue
        elif "MITIGATION" in line: current = "mitigation"; continue
        elif "LAWS" in line: current = "laws"; continue
        elif "RELIABILITY METRICS" in line or "TECHNICAL VALIDATION" in line: current = "metrics"; continue

        if current == "impact" and "Risk Level" not in line and "Confidence" not in line: reasoning += line + " "
        elif current == "issues": issues.append(line.split(". ", 1)[-1])
        elif current == "mitigation": mitigation.append(line.split(". ", 1)[-1])
        elif current == "laws": laws.append(line.split(". ", 1)[-1])
        elif current == "metrics" and ":" in line:
            k, v = line.split(":", 1); perf_metrics[k.strip()] = v.strip()

    # 4. EXECUTIVE SUMMARY (Audit Certificate Style)
    content.append(Paragraph("EXECUTIVE SUMMARY", section_title))
    
    risk_display = risk.upper()
    risk_color = ACCENT_COLOR if "Minimal" in risk or "Limited" in risk else colors.red
    
    certification_box = [
        [Paragraph(f"<b>CLASSIFICATION TIER:</b> <font color='{risk_color}'>{risk_display}</font>", normal_style),
         Paragraph(f"<b>AUDIT CONFIDENCE:</b> {confidence}", normal_style)]
    ]
    t = Table(certification_box, colWidths=[250, 250])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), HexColor("#F5F5F5")),
        ('BOX', (0,0), (-1,-1), 0.5, PRIMARY_COLOR),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
    ]))
    content.append(t)
    content.append(Spacer(1, 15))
    content.append(Paragraph(reasoning.strip(), normal_style))

    # 5. COMPLIANCE GAPS
    content.append(Paragraph("REGULATORY NON-COMPLIANCE ISSUES", section_title))
    if issues:
        for i in issues:
            content.append(Paragraph(f"• {i}", normal_style))
    else:
        content.append(Paragraph("• No significant compliance gaps detected.", normal_style))

    # 6. MITIGATION PLAN
    content.append(Paragraph("REMEDIATION STRATEGY", section_title))
    if mitigation:
        for m in mitigation:
            content.append(Paragraph(f"• {m}", normal_style))
    else:
        content.append(Paragraph("• Standard operational transparency recommended.", normal_style))

    # 7. INTEGRITY METRICS
    content.append(Paragraph("AUDIT INTEGRITY & RELIABILITY METRICS", section_title))
    m = metrics if (metrics and isinstance(metrics, dict)) else perf_metrics
    if m:
        # Professional terminology for technical metrics
        data_table = [
            ["Metric Component", "Reliability Score", "Interpretation"],
            ["Legal Grounding", str(m.get('faithfulness', m.get('Faithfulness Score', '0.00'))), "Traceability to Annexes"],
            ["Audit Relevance", str(m.get('answer_relevance', m.get('Answer Relevance', '0.00'))), "Context Alignment"],
            ["Legal Precision", str(m.get('context_precision', m.get('Context Precision', '0.00'))), "Citation Accuracy"],
            ["Overall Audit Grade", str(m.get('grade', m.get('Overall Score', 'N/A'))), "Confidence Rank"]
        ]
        met_t = Table(data_table, colWidths=[150, 100, 250])
        met_t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), PRIMARY_COLOR),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('GRID', (0,0), (-1,-1), 0.5, grey),
            ('ALIGN', (1,0), (1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
        ]))
        content.append(met_t)
    else:
        content.append(Paragraph("<i>Detailed integrity metrics for this system were not available for this run.</i>", normal_style))
    content.append(Spacer(1, 20))

    # 8. LEGAL FRAMEWORK (APPENDIX)
    content.append(Paragraph("REFERENCED LEGAL ARTICLES (EU AI ACT)", section_title))
    if laws:
        for l in laws:
            content.append(Paragraph(f"<font color='{PRIMARY_COLOR}'>•</font> {l[:150]}...", normal_style))
            content.append(Spacer(1, 4))
    else:
        content.append(Paragraph("• General EU AI Act provisions apply.", normal_style))

    # BUILD DOCUMENT
    doc.build(content, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
    print("✅ Professional Commercial Report Generated Successfully.")