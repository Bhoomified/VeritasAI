from io import BytesIO
import json
from textwrap import wrap

from reportlab.pdfgen.canvas import Canvas

from ml.explain import grounded_explanation


def report_pdf(r):
    out = BytesIO()
    pdf = Canvas(out)
    pdf.setTitle(f"VeritasAI analysis {r.pk}")
    case = getattr(r, "review", None)
    lines = [f"Analysis #{r.pk}   /   {r.media_type}   /   {r.created_at:%Y-%m-%d %H:%M UTC}",
             f"Stored SHA-256: {r.file_hash}", f"Model: {r.model_version or 'Unavailable'}",
             f"Model result: {r.get_result_state_display()}" + (" - " + r.report["message"] if r.report.get("forensics") else ""),
             f"Human review: {case.get_status_display() if case else 'None'}"]
    if r.report.get("owner_review"):
        lines.append("Uploader opinion (unverified): " + r.report["owner_review"])
    if r.calibrated and r.probability_fake is not None:
        lines.append(f"Manipulation {r.probability_fake:.2%}    Authenticity {1-r.probability_fake:.2%}")
    if r.threshold is not None:
        lines.append(f"Threshold {r.threshold}   Band +/- {r.report.get('band')}   "
                     f"Calibration: {r.report.get('calibration', {}).get('method', 'unspecified')}")
    lines += ["Evidence", *grounded_explanation(r.report)["sentences"]]
    if r.report.get("forensics"):
        ev = r.report["forensics"]
        lines.extend([f"{k}: {v:.2%}" for k, v in ev["scores"].items()])
        lines += ["Component votes: " + json.dumps(ev["votes"]),
                  f"High frequency share {ev['high_frequency']}, residual SD {ev['residual_sd']}, sharpness {ev['blur']}",
                  "Local residuals (row order): " + str(ev["patch_residual"])]
    if r.report.get("metadata"):
        lines.append("Original metadata indicators: " + json.dumps(r.report["metadata"]))
    if r.report.get("streams"):
        lines.append("Auxiliary streams (uncalibrated): " + json.dumps(r.report["streams"]))
    lines += ["Limitations", *r.report.get("limitations", []), "Automated detection is not definitive proof."]
    y = 0
    for paragraph in lines:
        for line in wrap(paragraph, 84):
            if y < 55:
                if y:
                    pdf.showPage()
                pdf.setFont("Helvetica-Bold", 18)
                pdf.drawString(48, 785, "VeritasAI   /   Forensic report")
                pdf.setFont("Helvetica", 10)
                y = 745
            pdf.drawString(48, y, line)
            y -= 15
        y -= 7
    pdf.save()
    out.seek(0)
    return out
