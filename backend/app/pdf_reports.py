from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.units import inch


def create_disease_report(directory: Path, row, knowledge: dict) -> Path:
    path = directory / f"disease_report_{row.id}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph("AGRIWISE AI - Disease Detection Report", styles["Title"]), Spacer(1, 12)]
    story.append(Paragraph(f"Crop: {row.crop_name or 'Unknown'}", styles["Heading2"]))
    story.append(Paragraph(f"Predicted disease: {row.predicted_disease}", styles["Heading2"]))
    story.append(Paragraph(f"Confidence: {row.confidence:.1%}", styles["Normal"]))
    story.append(Paragraph(f"Date: {row.created_at.strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
    if knowledge:
        for title, key in (("Symptoms", "symptoms"), ("Possible causes", "causes"), ("Preventive measures", "prevention"), ("Management", "management"), ("Reference sources", "sources")):
            story.append(Spacer(1, 8))
            story.append(Paragraph(title, styles["Heading3"]))
            story.append(Paragraph(str(knowledge.get(key, "Not available")), styles["Normal"]))
    try:
        if Path(row.image_path).exists():
            story.append(Spacer(1, 12))
            story.append(Image(str(row.image_path), width=3 * inch, height=3 * inch))
    except Exception:
        pass
    story.append(Spacer(1, 12))
    story.append(Paragraph("Disclaimer: Preliminary guidance only. Consult a qualified local agricultural expert for diagnosis and registered treatment options.", styles["Normal"]))
    doc.build(story)
    return path


def create_soil_report(directory: Path, row, result: dict) -> Path:
    path = directory / f"soil_report_{row.id}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("AGRIWISE AI - Soil Analysis Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph(f"Crop: {row.crop}", styles["Heading2"]),
        Paragraph(f"pH: {row.ph} | Nitrogen: {row.nitrogen} | Phosphorus: {row.phosphorus} | Potassium: {row.potassium}", styles["Normal"]),
        Paragraph(f"Soil type: {row.soil_type} | Moisture: {row.moisture}%", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Assessment", styles["Heading2"]),
        Paragraph(result.get("condition", ""), styles["Normal"]),
    ]
    for indicator in result.get("indicators", []):
        story.append(Paragraph(f"- {indicator}", styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(result.get("disclaimer", ""), styles["Normal"]))
    doc.build(story)
    return path
