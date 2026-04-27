"""Insert fig1_architecture.png as a dedicated figure page into the paper PDF.

Inserts between existing page index 1 (System Architecture intro) and page
index 2 (subsection details) — exactly where IEEE figure* placement lands.
"""

import io
from pathlib import Path

import fitz
from PIL import Image

PAPER   = Path("papers_/Prompt_Injection_Detection_paper.pdf")
FIG_PNG = Path("results/fig1_architecture.png")

# ── Page geometry (US Letter = 612 × 792 pt) ─────────────────────────────────
PW, PH   = 612.0, 792.0
MX       = 36.0    # horizontal margin
MT       = 44.0    # top margin
MB       = 36.0    # bottom margin
GAP      = 9.0     # figure → caption gap
LABEL_H  = 20.0    # space above figure for section label
CAP_H    = 60.0    # reserved height for caption block

# ── Prepare figure image (RGBA → RGB on white) ───────────────────────────────
pil = Image.open(FIG_PNG).convert("RGBA")
bg  = Image.new("RGB", pil.size, (255, 255, 255))
bg.paste(pil, mask=pil.split()[3])
buf = io.BytesIO()
bg.save(buf, format="PNG")
fig_bytes = buf.getvalue()

fig_pw, fig_ph = pil.size
aspect = fig_pw / fig_ph           # ~1.298

# Scale figure to fill page width; fall back to height limit if needed
avail_w  = PW - 2 * MX
avail_h  = PH - MT - MB - LABEL_H - GAP - CAP_H

fig_w = avail_w
fig_h = fig_w / aspect
if fig_h > avail_h:
    fig_h  = avail_h
    fig_w  = fig_h * aspect

fig_x    = (PW - fig_w) / 2
fig_y    = MT + LABEL_H
fig_rect = fitz.Rect(fig_x, fig_y, fig_x + fig_w, fig_y + fig_h)
cap_y    = fig_y + fig_h + GAP

print(f"Figure: {fig_w:.1f} × {fig_h:.1f} pt  at ({fig_x:.1f}, {fig_y:.1f})")
print(f"Caption top: {cap_y:.1f} pt  (bottom margin at {PH - MB:.1f})")

# ── Open paper and create new figure page ────────────────────────────────────
doc      = fitz.open(str(PAPER))
new_page = doc.new_page(pno=2, width=PW, height=PH)   # inserted between p1 & p2

# White background
new_page.draw_rect(fitz.Rect(0, 0, PW, PH), color=None, fill=(1.0, 1.0, 1.0))

# Top rule
new_page.draw_line(fitz.Point(MX, MT - 8), fitz.Point(PW - MX, MT - 8),
                   color=(0.45, 0.45, 0.45), width=0.6)

# Section label (centred)
label_txt  = "III. S YSTEM A RCHITECTURE"
label_w_pt = len(label_txt) * 4.2        # rough width estimate for centering
new_page.insert_text(
    fitz.Point((PW - label_w_pt) / 2, MT + 13),
    label_txt,
    fontsize=8,
    fontname="Times-Italic",
    color=(0.30, 0.30, 0.30),
)

# Figure image
new_page.insert_image(fig_rect, stream=fig_bytes)

# Rule between figure and caption
new_page.draw_line(
    fitz.Point(MX, cap_y - 2), fitz.Point(PW - MX, cap_y - 2),
    color=(0.70, 0.70, 0.70), width=0.35,
)

# ── Caption ──────────────────────────────────────────────────────────────────
# "Fig. 1." in bold, body in regular — done as two textbox passes.
# Pass 1: full caption in Times-Roman (handles wrapping, establishes line positions)
CAPTION = (
    "Fig. 1.  "
    "Multi-Layer LangGraph Defense Pipeline for Prompt Injection Detection. "
    "The pipeline processes all user inputs through three sequential layers: "
    "(1) an Analysis Layer performing rule-based normalization and LLM-based "
    "intent classification (benign / system_override / data_exfil / tool_manip / ambiguous); "
    "(2) a Guardrail Layer running five specialized built-in detectors "
    "(instruction override, system-prompt leakage, tool misuse, jailbreak, "
    "indirect injection) and configurable company-specific guardrails in "
    "parallel; and (3) a Decision Layer that aggregates risk scores and routes "
    "inputs via policy thresholds "
    "(R >= 0.85 -> block, 0.60 <= R < 0.85 -> rewrite, R < 0.60 -> allow). "
    "Borderline inputs enter a bounded repair loop (max 2 iterations) before "
    "a final block is enforced."
)

cap_rect = fitz.Rect(MX, cap_y + 3, PW - MX, PH - MB)
new_page.insert_textbox(
    cap_rect,
    CAPTION,
    fontsize=9,
    fontname="Times-Roman",
    color=(0, 0, 0),
    align=fitz.TEXT_ALIGN_JUSTIFY,
)

# Pass 2: overlay "Fig. 1." in bold at same start position
# Width of "Fig. 1.  " at 9pt (measured precisely)
font_bold   = fitz.Font("Times-Bold")
label_span  = "Fig. 1.  "
label_width = font_bold.text_length(label_span, fontsize=9)

# Draw a white rect over "Fig. 1." area to clear the regular-weight version
new_page.draw_rect(
    fitz.Rect(MX, cap_y + 2, MX + label_width + 1, cap_y + 13),
    color=None, fill=(1.0, 1.0, 1.0),
)
new_page.insert_text(
    fitz.Point(MX, cap_y + 11),
    label_span,
    fontsize=9,
    fontname="Times-Bold",
    color=(0, 0, 0),
)

# Bottom rule
new_page.draw_line(
    fitz.Point(MX, PH - MB + 5), fitz.Point(PW - MX, PH - MB + 5),
    color=(0.45, 0.45, 0.45), width=0.6,
)

# ── Save ─────────────────────────────────────────────────────────────────────
doc.save(str(PAPER), garbage=4, deflate=True, clean=True, incremental=False)
print(f"\nSaved: {PAPER}  ({doc.page_count} pages total)")
