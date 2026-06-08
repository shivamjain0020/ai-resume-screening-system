"""
app.py - ResumeIQ: AI-Powered Resume Screening
Gradio 4.x — HuggingFace Spaces ready
"""

# ── NLTK bootstrap (must run before any import that triggers utils) ───────────
import nltk, os
_D = os.path.join(os.path.expanduser("~"), "nltk_data")
os.makedirs(_D, exist_ok=True)
for _p in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try: nltk.download(_p, download_dir=_D, quiet=True)
    except Exception: pass

import io, re
import gradio as gr
import PyPDF2
import plotly.graph_objects as go
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable

from utils import compute_match_score, get_match_label, extract_top_keywords, detect_resume_sections
from skill_extractor import extract_skills, analyse_skills, generate_recommendations, SKILL_TAXONOMY


# ─────────────────────────────────────────────────────────────────────────────
# PDF EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def extract_pdf_text(pdf_path: str) -> str:
    if not pdf_path:
        return ""
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            pages  = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        return text
    except Exception as e:
        return f"ERROR: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# CHART BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
BG = "rgba(15,12,41,1)"
GRID = "rgba(255,255,255,0.08)"

def build_radar_chart(resume_skills, jd_skills):
    cats = list(SKILL_TAXONOMY.keys())
    rs, js = set(resume_skills), set(jd_skills)
    rv, jv = [], []
    for skills in SKILL_TAXONOMY.values():
        ss = set(skills); t = max(len(ss), 1)
        rv.append(round(len(rs & ss) / t * 100, 1))
        jv.append(round(len(js & ss) / t * 100, 1))
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=rv+[rv[0]], theta=cats+[cats[0]], fill="toself",
        name="Your Resume", line_color="#a78bfa", fillcolor="rgba(167,139,250,0.25)",
        hovertemplate="<b>%{theta}</b><br>Resume: %{r:.1f}%<extra></extra>"
    ))
    fig.add_trace(go.Scatterpolar(
        r=jv+[jv[0]], theta=cats+[cats[0]], fill="toself",
        name="Job Description", line_color="#60a5fa", fillcolor="rgba(96,165,250,0.18)",
        hovertemplate="<b>%{theta}</b><br>JD: %{r:.1f}%<extra></extra>"
    ))
    fig.update_layout(
        polar=dict(bgcolor="rgba(255,255,255,0.03)",
                   radialaxis=dict(visible=True, range=[0,100], gridcolor=GRID, color="rgba(255,255,255,0.35)", ticksuffix="%"),
                   angularaxis=dict(gridcolor=GRID, color="rgba(255,255,255,0.65)")),
        showlegend=True, paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color="rgba(255,255,255,0.8)", size=11),
        legend=dict(bgcolor="rgba(255,255,255,0.06)", bordercolor="rgba(255,255,255,0.1)"),
        height=460, margin=dict(l=70, r=70, t=50, b=50),
        title=dict(text="Skill Coverage by Category", font=dict(color="rgba(255,255,255,0.7)", size=13), x=0.5)
    )
    return fig


def build_bar_chart(matching, missing):
    rows = []
    for cat, skills in SKILL_TAXONOMY.items():
        ss = set(skills)
        m  = len(set(matching) & ss)
        ms = len(set(missing)  & ss)
        if m or ms:
            rows.append({"Category": cat, "Matched": m, "Missing": ms})
    if not rows:
        fig = go.Figure()
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG,
                          font=dict(color="rgba(255,255,255,0.5)"),
                          title="No skill data to display")
        return fig
    df = pd.DataFrame(rows).sort_values("Matched", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["Category"], x=df["Matched"], name="✅ Matched",
        orientation="h", marker_color="#4ade80",
        hovertemplate="%{y}<br>Matched: %{x}<extra></extra>"
    ))
    fig.add_trace(go.Bar(
        y=df["Category"], x=df["Missing"], name="❌ Missing",
        orientation="h", marker_color="#f87171",
        hovertemplate="%{y}<br>Missing: %{x}<extra></extra>"
    ))
    fig.update_layout(
        barmode="stack", paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color="rgba(255,255,255,0.8)", size=11),
        xaxis=dict(gridcolor=GRID, color="rgba(255,255,255,0.5)", title="Skill Count"),
        yaxis=dict(gridcolor=GRID, color="rgba(255,255,255,0.75)"),
        legend=dict(bgcolor="rgba(255,255,255,0.06)", bordercolor="rgba(255,255,255,0.1)"),
        height=420, margin=dict(l=20, r=20, t=50, b=30),
        title=dict(text="Skills Matched vs Missing by Category",
                   font=dict(color="rgba(255,255,255,0.7)", size=13), x=0.5)
    )
    return fig


def build_score_gauge(score: float, label: str, colour: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score * 100, 1),
        number={"suffix": "%", "font": {"size": 48, "color": colour}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "rgba(255,255,255,0.4)",
                     "tickfont": {"color": "rgba(255,255,255,0.5)"}},
            "bar":  {"color": colour, "thickness": 0.28},
            "bgcolor": "rgba(255,255,255,0.04)",
            "bordercolor": "rgba(255,255,255,0.12)",
            "steps": [
                {"range": [0,  40], "color": "rgba(239,68,68,0.12)"},
                {"range": [40, 60], "color": "rgba(245,158,11,0.12)"},
                {"range": [60, 80], "color": "rgba(132,204,22,0.12)"},
                {"range": [80,100], "color": "rgba(34,197,94,0.12)"},
            ],
            "threshold": {"line": {"color": colour, "width": 3}, "value": score*100}
        },
        title={"text": label, "font": {"size": 16, "color": colour}},
        domain={"x": [0,1], "y": [0,1]}
    ))
    fig.update_layout(
        paper_bgcolor=BG, font=dict(color="rgba(255,255,255,0.8)"),
        height=300, margin=dict(l=30, r=30, t=30, b=10)
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# HTML HELPERS
# ─────────────────────────────────────────────────────────────────────────────
CHIP_CSS = """
.chip { display:inline-block; padding:.25rem .7rem; border-radius:999px;
        font-size:.76rem; font-weight:600; margin:.18rem .12rem;
        font-family:'JetBrains Mono',monospace; }
.cm { background:#16a34a22; color:#4ade80; border:1px solid #16a34a55; }
.cx { background:#dc262622; color:#f87171; border:1px solid #dc262655; }
.ce { background:#2563eb22; color:#60a5fa; border:1px solid #2563eb55; }
.cw { background:#92400e22; color:#fbbf24; border:1px solid #92400e55; }
"""

def _chips(skills, cls):
    if not skills:
        return '<span style="color:rgba(255,255,255,0.3);font-size:.82rem;">None detected</span>'
    return "".join(f'<span class="chip {cls}">{s}</span>' for s in skills)


def build_score_html(score, label, lc, resume_skills, jd_skills, analysis, sections):
    coverage = round(score * 100, 1)
    sec_rows = "".join(
        f'<div style="display:flex;justify-content:space-between;align-items:center;'
        f'padding:.3rem 0;border-bottom:1px solid rgba(255,255,255,0.06);">'
        f'<span style="color:rgba(255,255,255,0.7);font-size:.83rem;">{k}</span>'
        f'<span style="font-size:.9rem;">{"✅" if v else "❌"}</span></div>'
        for k, v in sections.items()
    )
    return f"""
<style>{CHIP_CSS}</style>
<div style="font-family:'Plus Jakarta Sans',sans-serif;">

  <!-- Score hero -->
  <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);
              border-radius:18px;padding:1.8rem 2rem;text-align:center;margin-bottom:1rem;">
    <div style="font-size:4rem;font-weight:800;
                background:linear-gradient(135deg,#a78bfa,#60a5fa);
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                background-clip:text;line-height:1;">{coverage}%</div>
    <div style="font-size:1.2rem;font-weight:700;color:{lc};margin-top:.5rem;">{label}</div>
    <div style="margin-top:1rem;background:rgba(255,255,255,0.08);border-radius:99px;height:8px;overflow:hidden;">
      <div style="width:{min(coverage,100)}%;height:100%;background:{lc};border-radius:99px;
                  transition:width .8s ease;"></div>
    </div>
    <div style="font-size:.75rem;color:rgba(255,255,255,0.35);margin-top:.4rem;">{coverage}% overall match</div>
  </div>

  <!-- Metric cards -->
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem;margin-bottom:1rem;">
    {''.join(f'''<div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);
    border-radius:12px;padding:.9rem;text-align:center;">
    <div style="font-size:.68rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
    color:rgba(255,255,255,0.4);margin-bottom:.3rem;">{lb}</div>
    <div style="font-size:1.7rem;font-weight:800;color:{co};">{vl}</div></div>'''
    for lb,vl,co in [
      ("Resume Skills", len(resume_skills), "#a78bfa"),
      ("JD Skills",     len(jd_skills),     "#60a5fa"),
      ("✅ Matched",    len(analysis["matching"]), "#4ade80"),
      ("❌ Missing",    len(analysis["missing"]),  "#f87171"),
    ])}
  </div>

  <!-- Resume sections checklist -->
  <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
              border-radius:12px;padding:1rem 1.2rem;">
    <div style="font-weight:700;color:rgba(255,255,255,0.8);margin-bottom:.6rem;font-size:.9rem;">
      📋 Resume Section Checklist
    </div>
    {sec_rows}
  </div>
</div>
"""


def build_skills_html(analysis):
    return f"""
<style>{CHIP_CSS}</style>
<div style="font-family:'Plus Jakarta Sans',sans-serif;display:flex;flex-direction:column;gap:1.2rem;">

  <div style="background:rgba(34,197,94,0.06);border:1px solid rgba(34,197,94,0.2);
              border-radius:12px;padding:1rem 1.2rem;">
    <div style="font-weight:700;color:#4ade80;margin-bottom:.6rem;font-size:.9rem;">
      ✅ Matching Skills &nbsp;<span style="color:rgba(255,255,255,0.3);font-weight:400;font-size:.8rem;">({len(analysis['matching'])} skills found in both)</span>
    </div>
    {_chips(analysis['matching'], 'cm')}
  </div>

  <div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.2);
              border-radius:12px;padding:1rem 1.2rem;">
    <div style="font-weight:700;color:#f87171;margin-bottom:.6rem;font-size:.9rem;">
      ❌ Missing Skills &nbsp;<span style="color:rgba(255,255,255,0.3);font-weight:400;font-size:.8rem;">({len(analysis['missing'])} required by JD)</span>
    </div>
    {_chips(analysis['missing'], 'cx')}
  </div>

  <div style="background:rgba(96,165,250,0.06);border:1px solid rgba(96,165,250,0.2);
              border-radius:12px;padding:1rem 1.2rem;">
    <div style="font-weight:700;color:#60a5fa;margin-bottom:.6rem;font-size:.9rem;">
      🌟 Bonus Skills &nbsp;<span style="color:rgba(255,255,255,0.3);font-weight:400;font-size:.8rem;">({len(analysis['extra'])} extra skills you have)</span>
    </div>
    {_chips(analysis['extra'], 'ce')}
  </div>

</div>
"""


def build_recs_html(recommendations):
    items = "".join(
        f'<div style="background:rgba(255,255,255,0.04);border-left:3px solid #7c3aed;'
        f'border-radius:0 10px 10px 0;padding:.8rem 1.1rem;margin-bottom:.6rem;'
        f'color:rgba(255,255,255,0.85);font-size:.88rem;line-height:1.6;">'
        f'<span style="color:#a78bfa;font-weight:700;margin-right:.5rem;">{i}.</span>{rec}</div>'
        for i, rec in enumerate(recommendations, 1)
    )
    return f"""
<style>{CHIP_CSS}</style>
<div style="font-family:'Plus Jakarta Sans',sans-serif;">
  <div style="font-weight:700;color:rgba(255,255,255,0.8);margin-bottom:.8rem;font-size:.9rem;">
    💡 Personalised Recommendations
  </div>
  {items}
</div>
"""


def build_keywords_html(resume_kw, jd_kw):
    return f"""
<style>{CHIP_CSS}</style>
<div style="font-family:'Plus Jakarta Sans',sans-serif;display:grid;grid-template-columns:1fr 1fr;gap:1.2rem;">
  <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
              border-radius:12px;padding:1rem;">
    <div style="font-weight:700;color:rgba(255,255,255,0.75);margin-bottom:.6rem;font-size:.88rem;">
      📄 Top Resume Keywords
    </div>
    {_chips(resume_kw, 'ce')}
  </div>
  <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
              border-radius:12px;padding:1rem;">
    <div style="font-weight:700;color:rgba(255,255,255,0.75);margin-bottom:.6rem;font-size:.88rem;">
      💼 Top JD Keywords
    </div>
    {_chips(jd_kw, 'cm')}
  </div>
</div>
"""


def build_score_breakdown_html(score, tfidf_s, keyword_s, skill_s):
    bars = [
        ("TF-IDF Similarity",    tfidf_s,   "#a78bfa", "40%"),
        ("Keyword Coverage",     keyword_s, "#60a5fa", "35%"),
        ("Skill Coverage",       skill_s,   "#4ade80", "25%"),
    ]
    rows = ""
    for name, val, colour, weight in bars:
        pct = round(val * 100, 1)
        rows += f"""
<div style="margin-bottom:.9rem;">
  <div style="display:flex;justify-content:space-between;margin-bottom:.25rem;">
    <span style="font-size:.83rem;color:rgba(255,255,255,0.7);">{name} <span style="color:rgba(255,255,255,0.3);font-size:.75rem;">(weight {weight})</span></span>
    <span style="font-size:.83rem;font-weight:700;color:{colour};">{pct}%</span>
  </div>
  <div style="background:rgba(255,255,255,0.08);border-radius:99px;height:7px;overflow:hidden;">
    <div style="width:{min(pct,100)}%;height:100%;background:{colour};border-radius:99px;"></div>
  </div>
</div>"""
    return f"""
<div style="font-family:'Plus Jakarta Sans',sans-serif;background:rgba(255,255,255,0.04);
            border:1px solid rgba(255,255,255,0.1);border-radius:14px;padding:1.2rem 1.4rem;">
  <div style="font-weight:700;color:rgba(255,255,255,0.8);margin-bottom:.9rem;font-size:.9rem;">
    🔬 Score Breakdown
  </div>
  {rows}
  <div style="border-top:1px solid rgba(255,255,255,0.08);padding-top:.8rem;margin-top:.3rem;
              display:flex;justify-content:space-between;align-items:center;">
    <span style="font-size:.83rem;color:rgba(255,255,255,0.5);">Final weighted score</span>
    <span style="font-size:1.1rem;font-weight:800;color:#a78bfa;">{round(score*100,1)}%</span>
  </div>
</div>"""


# ─────────────────────────────────────────────────────────────────────────────
# PDF REPORT
# ─────────────────────────────────────────────────────────────────────────────
def generate_pdf_report(score, label, resume_skills, jd_skills, analysis, recommendations, sections):
    buf  = io.BytesIO()
    doc  = SimpleDocTemplate(buf, pagesize=A4,
                             leftMargin=2*cm, rightMargin=2*cm,
                             topMargin=2*cm, bottomMargin=2*cm)
    S    = getSampleStyleSheet()
    dark = colors.HexColor("#1e1b4b")
    gray = colors.HexColor("#6b7280")
    pur  = colors.HexColor("#7c3aed")
    sc   = (colors.HexColor("#22c55e") if score>=.8 else
            colors.HexColor("#84cc16") if score>=.6 else
            colors.HexColor("#f59e0b") if score>=.4 else
            colors.HexColor("#ef4444"))

    def P(name, **kw): return ParagraphStyle(name, **kw)
    body_s = P("B", fontSize=10, fontName="Helvetica",
               textColor=colors.HexColor("#374151"), leading=14)
    h2_s   = P("H2", fontSize=13, fontName="Helvetica-Bold",
               textColor=dark, spaceBefore=14, spaceAfter=6)
    rec_s  = P("R", fontSize=9.5, fontName="Helvetica",
               textColor=colors.HexColor("#374151"), leftIndent=12, leading=14)

    story = [
        Paragraph("ResumeIQ — Resume Match Report",
                  P("T", fontSize=22, fontName="Helvetica-Bold", textColor=pur, spaceAfter=4)),
        Paragraph("AI-Powered Resume Screening & Job Matching System",
                  P("S", fontSize=10, fontName="Helvetica", textColor=gray, spaceAfter=14)),
        HRFlowable(width="100%", thickness=2, color=pur, spaceAfter=14),
    ]

    # Summary table
    summary = Table([
        ["Match Score", "Label", "Resume Skills", "JD Skills", "Matched", "Missing"],
        [Paragraph(f'<font size="17"><b>{score*100:.1f}%</b></font>', S["Normal"]),
         Paragraph(f'<b>{label}</b>', S["Normal"]),
         str(len(resume_skills)), str(len(jd_skills)),
         str(len(analysis["matching"])), str(len(analysis["missing"]))],
    ], colWidths=[2.7*cm, 4.5*cm, 2.4*cm, 2.2*cm, 2.2*cm, 2.4*cm])
    summary.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,0), dark),
        ("TEXTCOLOR",    (0,0),(-1,0), colors.white),
        ("FONTNAME",     (0,0),(-1,0), "Helvetica-Bold"),
        ("FONTSIZE",     (0,0),(-1,0), 9),
        ("ALIGN",        (0,0),(-1,-1), "CENTER"),
        ("VALIGN",       (0,0),(-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.HexColor("#f5f3ff"), colors.white]),
        ("GRID",         (0,0),(-1,-1), 0.4, colors.HexColor("#e5e7eb")),
        ("TOPPADDING",   (0,0),(-1,-1), 9),
        ("BOTTOMPADDING",(0,0),(-1,-1), 9),
    ]))
    story += [summary, Spacer(1,14)]

    # Resume sections
    story.append(Paragraph("📋 Resume Section Checklist", h2_s))
    for k, v in sections.items():
        tick = "✅" if v else "❌"
        story.append(Paragraph(f"{tick}  {k}", body_s))
    story.append(Spacer(1, 10))

    # Skills
    for heading, items in [
        ("✅ Matching Skills", analysis["matching"]),
        ("❌ Missing Skills",  analysis["missing"]),
        ("🌟 Bonus Skills",   analysis["extra"]),
    ]:
        story.append(Paragraph(heading, h2_s))
        story.append(Paragraph(
            "  •  ".join(s.title() for s in items) if items else "None", body_s))
        story.append(Spacer(1, 8))

    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#e5e7eb"), spaceAfter=8))
    story.append(Paragraph("💡 AI Recommendations", h2_s))
    for i, rec in enumerate(recommendations, 1):
        clean = re.sub(r"<[^>]+>", "", rec)  # strip HTML tags for PDF
        story.append(Paragraph(f"{i}.  {clean}", rec_s))
        story.append(Spacer(1, 4))

    story += [
        Spacer(1, 18),
        HRFlowable(width="100%", thickness=1,
                   color=colors.HexColor("#e5e7eb"), spaceAfter=5),
        Paragraph("Generated by ResumeIQ — AI-Powered Resume Screening System",
                  P("F", fontSize=8, textColor=gray, alignment=1)),
    ]
    doc.build(story)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ANALYSIS FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def analyse(pdf_file, jd_text):
    # ── Validation ──
    if pdf_file is None:
        err = "<p style='color:#f87171;font-weight:600;'>⚠️ Please upload a PDF resume.</p>"
        empty = go.Figure()
        empty.update_layout(paper_bgcolor=BG, plot_bgcolor=BG)
        return err, empty, empty, empty, "", "", "", "", None

    if not jd_text or not jd_text.strip():
        err = "<p style='color:#f87171;font-weight:600;'>⚠️ Please paste a job description.</p>"
        empty = go.Figure()
        empty.update_layout(paper_bgcolor=BG, plot_bgcolor=BG)
        return err, empty, empty, empty, "", "", "", "", None

    # ── Extract text ──
    resume_text = extract_pdf_text(pdf_file)
    if not resume_text or resume_text.startswith("ERROR"):
        err = f"<p style='color:#f87171;'>❌ Could not read PDF. Please use a text-based (not scanned) PDF.<br>{resume_text}</p>"
        empty = go.Figure()
        empty.update_layout(paper_bgcolor=BG, plot_bgcolor=BG)
        return err, empty, empty, empty, "", "", "", "", None

    # ── Skills & scoring ──
    resume_skills = extract_skills(resume_text)
    jd_skills     = extract_skills(jd_text)
    analysis      = analyse_skills(resume_skills, jd_skills)
    sections      = detect_resume_sections(resume_text)

    # Compute individual components for breakdown display
    from utils import _tfidf_similarity, _keyword_overlap, _skill_coverage
    tfidf_s   = _tfidf_similarity(resume_text, jd_text)
    keyword_s = _keyword_overlap(resume_text, jd_text)
    skill_s   = _skill_coverage(resume_skills, jd_skills)
    score     = compute_match_score(resume_text, jd_text, resume_skills, jd_skills)

    label, lc = get_match_label(score)
    recommendations = generate_recommendations(analysis["missing"], score)
    resume_kw = extract_top_keywords(resume_text, top_n=18)
    jd_kw     = extract_top_keywords(jd_text, top_n=18)

    # ── Build outputs ──
    score_html     = build_score_html(score, label, lc, resume_skills, jd_skills, analysis, sections)
    breakdown_html = build_score_breakdown_html(score, tfidf_s, keyword_s, skill_s)
    combined_score = score_html + "<br>" + breakdown_html

    skills_html = build_skills_html(analysis)
    recs_html   = build_recs_html(recommendations)
    kw_html     = build_keywords_html(resume_kw, jd_kw)

    radar_fig = build_radar_chart(resume_skills, jd_skills)
    bar_fig   = build_bar_chart(analysis["matching"], analysis["missing"])
    gauge_fig = build_score_gauge(score, label, lc)

    preview = (f"📄 Extracted {len(resume_text)} characters from resume\n"
               f"📊 Skills found in resume: {len(resume_skills)}\n"
               f"🎯 Skills required by JD: {len(jd_skills)}\n\n"
               "─── RESUME TEXT PREVIEW (first 3000 chars) ───\n\n"
               + resume_text[:3000] + ("…" if len(resume_text) > 3000 else ""))

    # ── PDF report ──
    pdf_bytes = generate_pdf_report(score, label, resume_skills, jd_skills,
                                    analysis, recommendations, sections)
    pdf_path = "/tmp/ResumeIQ_Report.pdf"
    with open(pdf_path, "wb") as f:
        f.write(pdf_bytes)

    return (combined_score, gauge_fig, radar_fig, bar_fig,
            skills_html, recs_html, kw_html, preview, pdf_path)


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
* { font-family: 'Plus Jakarta Sans', sans-serif !important; box-sizing: border-box; }
body, .gradio-container {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%) !important;
    min-height: 100vh;
}
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
.gr-panel, .gr-box, [class*="block"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 14px !important;
}
label { color: rgba(255,255,255,0.75) !important; font-weight: 600 !important; font-size: .85rem !important; }
textarea, input[type=text] {
    background: rgba(255,255,255,0.06) !important;
    color: rgba(255,255,255,0.9) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 10px !important;
    font-size: .88rem !important;
}
button.primary, button[variant="primary"] {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 700 !important;
    font-size: 1rem !important; padding: .7rem 2rem !important;
}
button.primary:hover { opacity: .88 !important; }
.tab-nav button { color: rgba(255,255,255,0.6) !important; font-weight: 600 !important; }
.tab-nav button.selected { color: #a78bfa !important; border-bottom: 2px solid #a78bfa !important; }
.output-html { background: transparent !important; border: none !important; }
"""

INTRO_HTML = """
<div style="text-align:center;padding:1.8rem 0 .8rem;font-family:'Plus Jakarta Sans',sans-serif;">
  <div style="font-size:3rem;margin-bottom:.4rem;">🎯</div>
  <div style="font-size:2rem;font-weight:800;
              background:linear-gradient(135deg,#e879f9,#a78bfa,#60a5fa);
              -webkit-background-clip:text;-webkit-text-fill-color:transparent;
              background-clip:text;line-height:1.2;margin-bottom:.5rem;">
    ResumeIQ — AI Resume Screener
  </div>
  <div style="color:rgba(255,255,255,.45);font-size:.95rem;max-width:600px;margin:0 auto;">
    Upload your PDF resume, paste a job description, and get an instant AI-powered
    match score, skill gap analysis, and personalised recommendations.
  </div>
</div>
"""

PIPELINE_HTML = """
<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);
            border-radius:12px;padding:1rem 1.2rem;font-family:'Plus Jakarta Sans',sans-serif;">
  <div style="font-weight:700;color:rgba(255,255,255,.7);margin-bottom:.6rem;font-size:.85rem;">🧠 How It Works</div>
  """ + "".join(
    f'<div style="color:rgba(255,255,255,.5);font-size:.78rem;padding:.2rem 0;">'
    f'<span style="color:#a78bfa;font-weight:700;">{i+1}.</span> {s}</div>'
    for i, s in enumerate([
        "PDF text extraction via PyPDF2",
        "Text cleaning + lemmatisation (NLTK)",
        "TF-IDF vectorisation (40% weight)",
        "JD keyword coverage scoring (35%)",
        "Skill taxonomy matching (25%)",
        "Weighted hybrid score → 0–100%",
        "AI recommendations + PDF report",
    ])
) + "</div>"

with gr.Blocks(css=CSS, title="ResumeIQ — AI Resume Screener") as demo:
    gr.HTML(INTRO_HTML)

    with gr.Row(equal_height=False):

        # ── LEFT PANEL: inputs ──────────────────────────────────────────────
        with gr.Column(scale=4, min_width=320):
            pdf_input = gr.File(
                label="📄 Upload Resume (PDF)",
                file_types=[".pdf"],
                type="filepath",
            )
            jd_input = gr.Textbox(
                label="💼 Job Description",
                placeholder="Paste the full job description here (the more detail the better)…",
                lines=12,
            )
            analyse_btn = gr.Button("🚀 Analyse Match", variant="primary", size="lg")
            gr.HTML(PIPELINE_HTML)

        # ── RIGHT PANEL: outputs ────────────────────────────────────────────
        with gr.Column(scale=7):
            with gr.Tabs():

                with gr.Tab("📊 Score & Summary"):
                    score_out = gr.HTML(label="Match Score")
                    gauge_out = gr.Plot(label="Score Gauge")

                with gr.Tab("🔬 Skill Analysis"):
                    skills_out = gr.HTML()

                with gr.Tab("📈 Radar Chart"):
                    radar_out = gr.Plot()

                with gr.Tab("📊 Category Breakdown"):
                    bar_out = gr.Plot()

                with gr.Tab("💡 Recommendations"):
                    recs_out = gr.HTML()

                with gr.Tab("🔑 Keywords"):
                    kw_out = gr.HTML()

                with gr.Tab("📝 Resume Text"):
                    text_out = gr.Textbox(
                        label="Extracted text + stats",
                        lines=16,
                        interactive=False,
                    )

            pdf_out = gr.File(label="⬇️ Download PDF Report")

    analyse_btn.click(
        fn=analyse,
        inputs=[pdf_input, jd_input],
        outputs=[score_out, gauge_out, radar_out, bar_out,
                 skills_out, recs_out, kw_out, text_out, pdf_out],
    )

if __name__ == "__main__":
    demo.launch()
