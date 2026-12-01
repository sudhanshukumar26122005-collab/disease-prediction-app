"""
pdf_generator.py
================
Generates downloadable, clinical-style PDF reports for predictions
using ReportLab with clean typography, tables, and medical disclaimers.
"""

import io
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

def generate_pdf_report(prediction_data):
    """
    Builds a PDF report in memory for a given prediction dictionary
    and returns a BytesIO buffer.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#1e3a8a'),
        alignment=TA_LEFT
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#64748b'),
        alignment=TA_LEFT
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#1e40af'),
        spaceBefore=10,
        spaceAfter=4
    )
    
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#1e293b')
    )

    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#b91c1c'),
        alignment=TA_CENTER
    )

    story = []

    # Header section
    story.append(Paragraph("MEDIPREDICT AI - CLINICAL ASSESSMENT REPORT", title_style))
    story.append(Paragraph("Summer Training Healthcare Informatics Project | Automated Disease Prediction System", subtitle_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#2563eb'), spaceBefore=2, spaceAfter=12))

    # Patient / Assessment Metadata Table
    p_name = prediction_data.get("patient_name") or "Anonymous Patient"
    p_age = str(prediction_data.get("patient_age") or "Not Specified")
    p_gender = str(prediction_data.get("patient_gender") or "Not Specified")
    report_id = f"RPT-{prediction_data.get('id', 1001):05d}"
    timestamp = prediction_data.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    meta_data = [
        [
            Paragraph("<b>Report ID:</b> " + report_id, body_style),
            Paragraph("<b>Date & Time:</b> " + timestamp, body_style)
        ],
        [
            Paragraph("<b>Patient Name:</b> " + p_name, body_style),
            Paragraph(f"<b>Age / Gender:</b> {p_age} / {p_gender}", body_style)
        ],
        [
            Paragraph("<b>Module:</b> " + prediction_data.get("prediction_type", "Symptom Analysis").title(), body_style),
            Paragraph("<b>Severity Assessment:</b> " + (prediction_data.get("severity_level") or "Standard"), body_style)
        ]
    ]

    meta_table = Table(meta_data, colWidths=[270, 270])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # Primary Diagnosis Result Box
    primary_condition = prediction_data.get("primary_condition", "Inconclusive")
    confidence = float(prediction_data.get("confidence", 0.0))
    
    result_data = [
        [
            Paragraph("<b>PRIMARY ML PREDICTION</b>", ParagraphStyle('res_h', fontName='Helvetica-Bold', fontSize=10, textColor=colors.HexColor('#1e3a8a'))),
            Paragraph("<b>CONFIDENCE SCORE</b>", ParagraphStyle('res_c', fontName='Helvetica-Bold', fontSize=10, textColor=colors.HexColor('#1e3a8a'), alignment=TA_RIGHT))
        ],
        [
            Paragraph(f"<font size=14 color='#0f172a'><b>{primary_condition}</b></font>", body_style),
            Paragraph(f"<font size=14 color='#2563eb'><b>{confidence:.1f}%</b></font>", ParagraphStyle('conf_val', alignment=TA_RIGHT))
        ]
    ]
    result_table = Table(result_data, colWidths=[360, 180])
    result_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#eff6ff')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#3b82f6')),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 14))

    # Differential Diagnosis Table (Top 3)
    differential = prediction_data.get("differential") or []
    if differential:
        story.append(Paragraph("Differential Diagnosis Probabilities (Top 3 Candidates)", section_heading))
        diff_table_data = [
            [
                Paragraph("<b>Rank</b>", body_style),
                Paragraph("<b>Potential Condition</b>", body_style),
                Paragraph("<b>Calculated Probability</b>", ParagraphStyle('r_align', parent=body_style, alignment=TA_RIGHT))
            ]
        ]
        for idx, item in enumerate(differential[:3], 1):
            disease = item.get("disease", "Unknown")
            conf = float(item.get("confidence", 0.0))
            diff_table_data.append([
                Paragraph(f"#{idx}", body_style),
                Paragraph(disease, body_style),
                Paragraph(f"{conf:.2f}%", ParagraphStyle('r_align2', parent=body_style, alignment=TA_RIGHT))
            ])
            
        diff_table = Table(diff_table_data, colWidths=[60, 360, 120])
        diff_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e2e8f0')),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(diff_table)
        story.append(Spacer(1, 14))

    # Reported Symptoms / Input Summary
    story.append(Paragraph("Clinical Indicators & Input Parameters", section_heading))
    input_text = prediction_data.get("input_summary", "No inputs provided.")
    story.append(Paragraph(input_text, body_style))
    story.append(Spacer(1, 12))

    # Clinical Description
    description = prediction_data.get("description")
    if description:
        story.append(Paragraph("Clinical Overview of the Condition", section_heading))
        story.append(Paragraph(description, body_style))
        story.append(Spacer(1, 12))

    # Recommended Precautions
    precautions = prediction_data.get("precautions") or []
    if precautions:
        story.append(Paragraph("Recommended Precautions & Preventative Measures", section_heading))
        prec_items = []
        for p in precautions:
            prec_items.append([Paragraph("•", body_style), Paragraph(str(p), body_style)])
        prec_table = Table(prec_items, colWidths=[20, 520])
        prec_table.setStyle(TableStyle([
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 2),
            ('RIGHTPADDING', (0, 0), (-1, -1), 2),
        ]))
        story.append(prec_table)
        story.append(Spacer(1, 14))

    # Medical Disclaimer Footer Banner
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#fca5a5'), spaceBefore=5, spaceAfter=8))
    disclaimer_text = (
        "<b>MEDICAL DISCLAIMER:</b> This report is generated by a computer-based machine learning model for educational "
        "and informational purposes only. It does not constitute a certified medical diagnosis, clinical opinion, or treatment plan. "
        "If you are experiencing severe symptoms or a medical emergency, immediately seek professional healthcare or emergency services."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))

    doc.build(story)
    buffer.seek(0)
    return buffer
