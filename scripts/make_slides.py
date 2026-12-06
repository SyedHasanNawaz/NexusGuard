from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
BG = RGBColor(11, 18, 32)
WHITE = RGBColor(230, 237, 247)
ACCENT = RGBColor(56, 189, 248)
MUTED = RGBColor(147, 164, 189)


def slide(title, lines, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    box = s.shapes.add_textbox(Inches(0.8), Inches(0.6), Inches(11.8), Inches(1.0))
    p = box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = ACCENT
    if subtitle:
        p2 = box.text_frame.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(15)
        p2.font.color.rgb = MUTED
    body = s.shapes.add_textbox(Inches(0.8), Inches(1.9), Inches(11.8), Inches(5.0))
    tf = body.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(19 if not line.startswith("  ") else 15)
        p.font.color.rgb = WHITE
        p.space_after = Pt(10)
    return s


slide("NexusGuard", [
    "Continuous Adversarial Robustness Monitoring & Auto-Retraining",
    "",
    "MLOps Course Project — Fall 2026",
    "Group 7 (23i-0703)",
    "Syed Hasan Nawaz",
    "",
    "Repository: https://github.com/SyedHasanNawaz/NexusGuard",
], "Security-first MLOps — treating robustness as a live health metric")

slide("The Problem & The Idea", [
    "Small, invisible input changes (FGSM / PGD / CW) can fool a model with high confidence.",
    "Traditional MLOps checks accuracy once, before deployment — robustness then silently decays.",
    "",
    "NexusGuard treats adversarial robustness as a continuously monitored operational metric.",
    "When it drops below threshold, the system automatically retrains, evaluates and safely promotes a challenger — or rolls back.",
    "",
    "Analogy: a smoke alarm + automatic repair crew for an AI model.",
])

slide("Core Features", [
    "1. Serving API + UI — FastAPI inference, live inputs, 10-class confidence, SHAP heatmaps, FGSM/PGD/CW attack simulator, Nexus card.",
    "2. Eval-gated CI/CD — every PR runs unit tests, data validation and a model evaluation gate against a frozen benchmark; regressions block release.",
    "3. Live observability — Prometheus + Grafana for latency, error rate, prediction drift, plus PSI / Evidently drift reports and alerts.",
    "4. Closed-loop self-healing — simulate drift, retrain challenger, compare to champion in MLflow registry, promote or roll back safely.",
    "5. Security layer — API keys, rate limiting, hardened headers, input validation, adversarial-input detection, model-integrity pins, audit log.",
])

slide("Complete Technology Stack", [
    "Python 3.12 · PyTorch · NumPy · scikit-learn · SHAP",
    "FastAPI · Uvicorn · Pydantic · HTML/CSS/JS UI",
    "MLflow Tracking + Model Registry (aliases, champion/challenger)",
    "DVC + S3 for versioned data lineage · GitHub Actions for CI/CD",
    "Docker · Docker Compose · AWS EC2 for containerized deployment",
    "Prometheus · Grafana · Alertmanager · Evidently / PSI drift detection",
    "pytest · static security scanning · model evaluation gate",
])

slide("Results & Deliverables", [
    "Champion: NexusGuard-CNN-Robust v5 (registered in MLflow).",
    "Clean test accuracy: 0.9622  |  FGSM: 0.7589  |  PGD: 0.6367  |  latency: ~0.1 ms/sample.",
    "Frozen test set + SHA-256 benchmark protects the gate from tampering.",
    "Closed loop demonstrated: drift detected → challenger trained → gated → promoted / rolled back.",
    "",
    "Deliverables: updated GitHub repository, live deployment URL, 5-minute demo video (live prediction, drift alert, retraining trigger, promotion).",
    "Repo: https://github.com/SyedHasanNawaz/NexusGuard",
])

prs.save("docs/NexusGuard_Slide_Deck.pptx")
print("saved docs/NexusGuard_Slide_Deck.pptx")
