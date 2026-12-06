from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]

BG = RGBColor(9, 15, 28)
PANEL = RGBColor(18, 29, 49)
PANEL2 = RGBColor(23, 38, 63)
CYAN = RGBColor(56, 189, 248)
VIOLET = RGBColor(129, 140, 248)
GREEN = RGBColor(52, 211, 153)
RED = RGBColor(251, 113, 133)
WHITE = RGBColor(235, 243, 252)
MUTED = RGBColor(148, 166, 192)


def shape(s, kind, x, y, w, h, color, line=None):
    sp = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = color
    if line: sp.line.color.rgb = line; sp.line.width = Pt(1)
    else: sp.line.fill.background()
    return sp


def text(s, x, y, w, h, value, size=18, color=WHITE, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font="Aptos"):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, line in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align
        p.font.size = Pt(size); p.font.bold = bold
        p.font.color.rgb = color; p.font.name = font
        p.space_after = Pt(4)
    return box


def base(title, kicker, n):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
    shape(s, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, 0.09, CYAN)
    shape(s, MSO_SHAPE.OVAL, 11.6, -0.7, 2.4, 2.4, RGBColor(20, 45, 75))
    shape(s, MSO_SHAPE.OVAL, 12.2, -0.1, 1.4, 1.4, RGBColor(26, 60, 95))
    text(s, 0.75, 0.42, 9, 0.3, kicker.upper(), 11, CYAN, True)
    text(s, 0.75, 0.78, 11.5, 0.7, title, 31, WHITE, True)
    shape(s, MSO_SHAPE.RECTANGLE, 0.75, 1.58, 1.1, 0.055, CYAN)
    text(s, 0.75, 7.05, 9, 0.3, "NEXUSGUARD  ·  MLOps FALL 2026  ·  GROUP 7 (23i-0703)", 9, MUTED)
    text(s, 12.1, 7.02, 0.6, 0.3, f"0{n}", 10, CYAN, True, PP_ALIGN.RIGHT)
    return s


def card(s, x, y, w, h, accent, label, body, num=None):
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, PANEL)
    shape(s, MSO_SHAPE.RECTANGLE, x, y, 0.07, h, accent)
    if num:
        shape(s, MSO_SHAPE.OVAL, x + 0.28, y + 0.26, 0.5, 0.5, accent)
        text(s, x + 0.28, y + 0.28, 0.5, 0.42, num, 15, BG, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        lx = x + 0.95
    else:
        lx = x + 0.32
    text(s, lx, y + 0.26, w - (lx - x) - 0.25, 0.45, label, 17, WHITE, True)
    text(s, x + 0.32, y + 0.85, w - 0.65, h - 1.0, body, 13, MUTED)


# 1 — Cover
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
shape(s, MSO_SHAPE.RECTANGLE, 0, 0, 0.18, 7.5, CYAN)
shape(s, MSO_SHAPE.OVAL, 9.4, 0.9, 3.2, 3.2, RGBColor(17, 36, 62))
shape(s, MSO_SHAPE.OVAL, 10.1, 1.6, 1.8, 1.8, RGBColor(23, 55, 88))
text(s, 10.35, 2.05, 1.3, 1.0, "N", 48, CYAN, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.9, 1.15, 3.2, 0.42, RGBColor(20, 60, 90))
text(s, 1.05, 1.19, 3.0, 0.32, "MLOps  ·  FALL 2026  ·  GROUP 7", 11, CYAN, True)
text(s, 0.9, 2.0, 10.5, 1.6, "NexusGuard", 54, WHITE, True)
text(s, 0.9, 3.35, 10.5, 1.0, "Continuous Adversarial Robustness\nMonitoring & Auto-Retraining", 25, CYAN)
shape(s, MSO_SHAPE.RECTANGLE, 0.9, 4.85, 2.2, 0.05, VIOLET)
text(s, 0.9, 5.2, 9, 0.5, "Syed Hasan Nawaz  ·  23i-0703", 17, WHITE)
text(s, 0.9, 5.8, 10.5, 0.4, "github.com/SyedHasanNawaz/NexusGuard", 13, MUTED)
text(s, 0.9, 7.02, 9, 0.3, "A security-first MLOps system that treats robustness as a live health metric.", 11, MUTED)

# 2 — Problem / idea
s = base("The problem, and our idea", "01  ·  Why this matters", 2)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.75, 1.9, 5.6, 4.6, PANEL)
shape(s, MSO_SHAPE.RECTANGLE, 0.75, 1.9, 0.07, 4.6, RED)
text(s, 1.1, 2.2, 4.9, 0.5, "THE PROBLEM", 15, RED, True)
text(s, 1.1, 2.85, 4.9, 3.3,
     "Tiny, invisible input changes can fool a model with high confidence.\n\n"
     "Standard pipelines check accuracy once, before deployment — robustness then quietly decays as attacks evolve.", 16, WHITE)
shape(s, MSO_SHAPE.CHEVRON, 6.5, 3.6, 0.55, 0.7, CYAN)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 7.2, 1.9, 5.35, 4.6, PANEL)
shape(s, MSO_SHAPE.RECTANGLE, 7.2, 1.9, 0.07, 4.6, GREEN)
text(s, 7.55, 2.2, 4.6, 0.5, "NEXUSGUARD", 15, GREEN, True)
text(s, 7.55, 2.85, 4.6, 3.3,
     "Treat robustness as a continuously monitored health metric.\n\n"
     "On a breach: generate data → retrain → evaluate against the champion → promote safely or roll back.", 16, WHITE)

# 3 — Core features
s = base("Core features", "02  ·  What the system does", 3)
card(s, 0.75, 1.95, 5.75, 2.3, CYAN, "Serving API + UI",
     "FastAPI inference with live inputs, 10-class confidence, SHAP explanations and an FGSM / PGD / CW attack simulator.", "1")
card(s, 6.8, 1.95, 5.75, 2.3, VIOLET, "Eval-gated CI/CD",
     "Every PR runs tests, data validation and a benchmark gate. A worse model blocks deployment automatically.", "2")
card(s, 0.75, 4.45, 5.75, 2.3, GREEN, "Live observability",
     "Prometheus + Grafana track latency, errors and drift; alerts feed the self-healing controller.", "3")
card(s, 6.8, 4.45, 5.75, 2.3, RED, "Closed loop + security",
     "Drift → retrain → champion comparison → promote or rollback. API keys, rate limits, integrity pins and audit logs.", "4")

# 4 — Tech stack
s = base("Complete technology stack", "03  ·  Built with", 4)
stacks = [
    (CYAN, "MODEL & DATA", "Python 3.12 · PyTorch · NumPy\nscikit-learn · SHAP · FGSM / PGD / CW\nDVC + Amazon S3 (versioned data)"),
    (VIOLET, "SERVING & UI", "FastAPI · Uvicorn · Pydantic\nHTML / CSS / JavaScript dashboard\nDocker · Docker Compose · AWS EC2"),
    (GREEN, "MLOPS & TRACKING", "MLflow Tracking + Model Registry\nChampion / challenger aliases\nGitHub Actions (PR gate + release)"),
    (RED, "OBSERVABILITY", "Prometheus · Grafana · Alertmanager\nPSI drift detection · Evidently\npytest · static security scanning"),
]
for i, (c, title, body) in enumerate(stacks):
    x = 0.75 + (i % 2) * 6.05
    y = 1.95 + (i // 2) * 2.5
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, 5.75, 2.25, PANEL)
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x + 0.25, y + 0.25, 2.5, 0.42, c)
    text(s, x + 0.35, y + 0.28, 2.3, 0.32, title, 12, BG, True)
    text(s, x + 0.3, y + 0.85, 5.2, 1.2, body, 14, WHITE)

# 5 — Results
s = base("Results & deliverables", "04  ·  Proof it works", 5)
metrics = [(CYAN, "0.9622", "Clean test accuracy"), (GREEN, "0.7589", "FGSM robustness"),
           (VIOLET, "0.6367", "PGD robustness"), (RED, "v5", "Registered champion")]
for i, (c, value, label) in enumerate(metrics):
    x = 0.75 + i * 3.05
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.0, 2.8, 1.9, PANEL)
    shape(s, MSO_SHAPE.RECTANGLE, x, 2.0, 2.8, 0.07, c)
    text(s, x + 0.15, 2.35, 2.5, 0.75, value, 34, c, True, PP_ALIGN.CENTER)
    text(s, x + 0.15, 3.25, 2.5, 0.4, label, 12, MUTED, False, PP_ALIGN.CENTER)
card(s, 0.75, 4.25, 5.75, 2.35, CYAN, "Closed loop proven",
     "Drift injected → drift alert → challenger retrained → gated against frozen test → promote or safe rollback.")
card(s, 6.8, 4.25, 5.75, 2.35, GREEN, "What we submit",
     "Updated GitHub repo · live deployment URL · 5-minute demo (live prediction, drift alert, retraining trigger, promotion).")

prs.save("docs/NexusGuard_Slide_Deck.pptx")
print("saved")
