"""
LLM Report Generation - Uses Ollama for AI-powered inspection reports.
Falls back to a structured template if Ollama is unavailable.
"""
import json
import requests
from typing import Dict


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"


def generate_report(prediction: str, confidence: float, quality_score: int,
                    result: str, defect_info: Dict, defect_count: Dict) -> str:
    """
    Generate a professional inspection report using Ollama.
    Falls back to template if Ollama is not available.
    """
    try:
        report = _ollama_report(prediction, confidence, quality_score,
                                result, defect_info, defect_count)
        if report:
            return report
    except Exception:
        pass
    return _template_report(prediction, confidence, quality_score,
                            result, defect_info, defect_count)


def _ollama_report(prediction, confidence, quality_score, result, defect_info, defect_count) -> str:
    prompt = f"""You are an expert industrial quality control engineer writing a formal inspection report.

Inspection Data:
- Detected Class: {prediction.upper()}
- Confidence: {confidence:.1f}%
- Quality Score: {quality_score}/100
- Inspection Result: {result}
- Defect Regions: {defect_count.get('count', 0)} ({defect_count.get('area_pct', 0)}% surface area)
- Defect Severity: {defect_info.get('severity', 'N/A')}

Write a professional 3-paragraph inspection report:
1. Summary of findings
2. Root cause analysis and risk assessment
3. Recommended corrective actions and next steps

Use formal industrial inspection language. Be specific and actionable. Do not use bullet points."""

    response = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=30
    )
    if response.status_code == 200:
        data = response.json()
        return data.get("response", "").strip()
    return None


def _template_report(prediction, confidence, quality_score, result, defect_info, defect_count) -> str:
    """Structured fallback report when Ollama is unavailable."""
    severity = defect_info.get("severity", "Unknown")
    cause = defect_info.get("cause", "Unknown")
    action = defect_info.get("action", "No action required")
    count = defect_count.get("count", 0)
    area_pct = defect_count.get("area_pct", 0)

    if result == "PASS":
        summary = (
            f"Visual inspection analysis completed with a confidence level of {confidence:.1f}%. "
            f"The component exhibits no detectable surface anomalies or structural irregularities. "
            f"Quality score of {quality_score}/100 confirms the part meets acceptance criteria."
        )
        root_cause = (
            "No defects were identified during automated inspection. "
            "Surface integrity appears intact with uniform material properties across the inspected region. "
            "The component shows characteristics consistent with a properly manufactured and handled part."
        )
        recommended = (
            "Component is cleared for deployment. Standard periodic maintenance schedule should be maintained. "
            "Re-inspection recommended after every operational cycle as per facility guidelines. "
            "No immediate corrective action required."
        )
    elif result == "UNCERTAIN":
        summary = (
            f"Automated inspection returned an inconclusive result with {confidence:.1f}% confidence, "
            f"which falls below the 60% acceptance threshold. Quality score: {quality_score}/100. "
            "Manual verification is required before making a disposition decision."
        )
        root_cause = (
            "The low confidence reading may be attributable to suboptimal image capture conditions, "
            "including inadequate lighting, image blur, or occlusion of the inspection surface. "
            "Alternatively, the defect signature may not match trained patterns closely enough for reliable classification."
        )
        recommended = (
            "Proceed with manual visual inspection by a certified quality engineer. "
            "Re-capture image under controlled lighting conditions with appropriate focal distance. "
            "Do not approve or reject the component based on this automated result alone."
        )
    else:
        region_text = f" Approximately {count} distinct defect region(s) covering {area_pct}% of the inspected surface." if count > 0 else ""
        summary = (
            f"Inspection analysis detected {prediction.upper()} with {confidence:.1f}% confidence.{region_text} "
            f"Quality score of {quality_score}/100 indicates the component does not meet acceptance standards. "
            f"Severity classification: {severity}."
        )
        root_cause = (
            f"Probable cause: {cause} "
            f"This type of defect may compromise component performance, dimensional tolerance, or structural integrity depending on application. "
            "Further material analysis may be required to determine if the defect is surface-level or sub-surface."
        )
        recommended = (
            f"{action} "
            "Document defect with reference photographs and record in quality management system. "
            "Investigate upstream process steps to identify and eliminate the root cause of this defect pattern."
        )

    return f"**SUMMARY OF FINDINGS**\n\n{summary}\n\n**ROOT CAUSE ANALYSIS**\n\n{root_cause}\n\n**RECOMMENDED ACTIONS**\n\n{recommended}"
