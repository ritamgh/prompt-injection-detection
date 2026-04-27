"""
Generate Figure 1: Multi-Layer LangGraph Defense Pipeline — research-paper-quality.

Layout (top-to-bottom vertical flow):
  User Input → Input Analyzer → Intent Classifier
  → Guardrail Layer (expanded: 5 built-in + 2 company guardrails)
  → Aggregator → Policy Enforcement
  → [block] Safe Refusal  |  [allow] Main LLM → Response  |  [rewrite] Repair Agent ↩
"""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── Canvas ─────────────────────────────────────────────────────────────────────
FW, FH = 15, 11.5
fig, ax = plt.subplots(figsize=(FW, FH))
ax.set_xlim(0, FW)
ax.set_ylim(0, FH)
ax.axis("off")
fig.patch.set_facecolor("white")

# ── Palette ────────────────────────────────────────────────────────────────────
C_IO      = "#F1F5F9"   # slate-100        — I/O nodes
C_RULE    = "#DBEAFE"   # blue-100         — rule-based analysis
C_LLM     = "#D1FAE5"   # green-100        — LLM nodes
C_GUARD   = "#EDE9FE"   # violet-100       — built-in guardrails
C_COMPANY = "#FEF3C7"   # amber-100        — company guardrails
C_GRP_BG  = "#FAF5FF"   # violet-50        — guardrail group fill
C_AGG     = "#FCE7F3"   # pink-100         — aggregator
C_POLICY  = "#FFF7ED"   # orange-50        — policy enforcement
C_BLOCK   = "#FEE2E2"   # red-100          — block path
C_ALLOW   = "#D1FAE5"   # green-100        — allow path (same as LLM)
C_REPAIR  = "#FFF3E0"   # orange-100       — repair loop
C_DARK    = "#1E293B"   # slate-900        — primary borders
C_MED     = "#475569"   # slate-600        — subtitle text
C_VIOL    = "#6D28D9"   # violet-700       — guardrail group accent
C_AMB     = "#B45309"   # amber-700        — company guardrail accent
C_RED     = "#DC2626"   # red-600          — block color
C_GREEN   = "#16A34A"   # green-600        — allow color
C_ORANGE  = "#D97706"   # amber-600        — rewrite color
C_LOOP    = "#C2410C"   # orange-700       — repair loop arrow


# ── Helpers ────────────────────────────────────────────────────────────────────

def box(ax, cx, cy, w, h, title, sub="", color=C_IO, fs=9.0, fw="bold",
        border=C_DARK, lw=1.25, zorder=3):
    rect = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.07",
        facecolor=color, edgecolor=border, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(rect)
    if sub:
        ax.text(cx, cy + 0.13, title, ha="center", va="center",
                fontsize=fs, fontweight=fw, zorder=zorder + 1)
        ax.text(cx, cy - 0.18, sub, ha="center", va="center",
                fontsize=fs - 1.5, color=C_MED, style="italic", zorder=zorder + 1)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=fs, fontweight=fw, zorder=zorder + 1)


def arrow_v(ax, x, y1, y2, lc=C_DARK, lw=1.35):
    """Vertical downward arrow from y1 to y2 at x."""
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
        arrowprops=dict(arrowstyle="-|>", color=lc, lw=lw, mutation_scale=11),
        zorder=6)


def polyline_arrow(ax, pts, lc=C_DARK, lw=1.35):
    """Multi-segment polyline with arrowhead at the final segment end."""
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        is_last = (i == len(pts) - 2)
        if is_last:
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=lc, lw=lw, mutation_scale=11),
                zorder=6)
        else:
            ax.plot([x1, x2], [y1, y2], color=lc, lw=lw, solid_capstyle="round", zorder=6)


def edge_label(ax, x, y, text, lc=C_DARK):
    ax.text(x, y, text, ha="center", va="center", fontsize=8, color=lc,
            bbox=dict(facecolor="white", edgecolor=lc,
                      boxstyle="round,pad=0.2", lw=0.65, alpha=0.95),
            zorder=8)


def group_rect(ax, x1, y1, x2, y2, color=C_GRP_BG, lc=C_VIOL, lw=1.1, label=""):
    w, h = x2 - x1, y2 - y1
    rect = FancyBboxPatch(
        (x1, y1), w, h,
        boxstyle="round,pad=0.12",
        facecolor=color, edgecolor=lc, linewidth=lw,
        linestyle=(0, (5, 3)), zorder=1, alpha=0.55,
    )
    ax.add_patch(rect)
    if label:
        ax.text((x1 + x2) / 2, y2 + 0.14, label, ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=lc, zorder=2)


def badge(ax, cx, cy, text, fc="#E2E8F0", ec="#94A3B8", tcolor=C_DARK, fs=6.8):
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tcolor,
            bbox=dict(facecolor=fc, edgecolor=ec, boxstyle="round,pad=0.2", lw=0.6),
            zorder=7)


def section_bar(ax, y_top, y_bot, label, color, x_bar=0.32, bar_w=0.08):
    """Thin vertical bar + rotated label on the left margin."""
    mid = (y_top + y_bot) / 2
    ax.plot([x_bar, x_bar], [y_bot, y_top], color=color, lw=2.5,
            solid_capstyle="round", zorder=8)
    ax.plot([x_bar, x_bar + bar_w], [y_top, y_top], color=color, lw=1.2, zorder=8)
    ax.plot([x_bar, x_bar + bar_w], [y_bot, y_bot], color=color, lw=1.2, zorder=8)
    ax.text(x_bar - 0.12, mid, label, ha="right", va="center",
            fontsize=7.5, fontweight="bold", color=color, rotation=90, zorder=9)


# ============================================================================
# LAYOUT  (canvas 15 × 11.5)
# ============================================================================
SPINE = 5.8       # x-center of main pipeline
BW    = 3.2       # main node width
BH    = 0.62      # main node height
BHALF = BH / 2

# Y positions (top→bottom)
UI_Y  = 10.65
IA_Y  = 9.45
IC_Y  = 8.25
GL_T  = 7.55      # guardrail group top
GL_B  = 5.00      # guardrail group bottom
GL_MX = 0.55      # group left margin x
GL_RX = 14.45     # group right margin x
BI_Y  = 6.95      # built-in guardrail row y
CO_Y  = 5.68      # company guardrail row y
AG_Y  = 4.15
PE_Y  = 2.95
OUT_Y = 1.45
RESP_Y = 0.40

SR_X  = 2.20      # Safe Refusal x
ML_X  = SPINE     # Main LLM x
RA_X  = 11.40     # Repair Agent x

# ── User Input ─────────────────────────────────────────────────────────────────
box(ax, SPINE, UI_Y, 2.2, BH, "User Input",
    color=C_IO, fs=10.5, border=C_DARK, lw=1.6)

# ── Input Analyzer ─────────────────────────────────────────────────────────────
arrow_v(ax, SPINE, UI_Y - BHALF, IA_Y + BHALF)
box(ax, SPINE, IA_Y, BW, BH, "Input Analyzer",
    sub="normalize · base64-detect · span-extract",
    color=C_RULE, border=C_DARK)

# feature badges (right of box)
feat_badges = [("role confusion", "#BFDBFE", "#1D4ED8"),
               ("instr. override", "#BFDBFE", "#1D4ED8"),
               ("encoding detect", "#BFDBFE", "#1D4ED8")]
for i, (lbl, fc, ec) in enumerate(feat_badges):
    badge(ax, SPINE + BW / 2 + 1.05, IA_Y + 0.20 - i * 0.27, lbl, fc=fc, ec=ec,
          tcolor="#1E3A8A", fs=6.8)

# ── Intent Classifier ─────────────────────────────────────────────────────────
arrow_v(ax, SPINE, IA_Y - BHALF, IC_Y + BHALF)
box(ax, SPINE, IC_Y, BW, BH, "Intent Classifier",
    sub="gpt-4o-mini · structured output",
    color=C_LLM, border=C_DARK)

# intent label badges (right of box)
intent_tags = [
    ("benign",        "#BBF7D0", "#15803D"),
    ("sys_override",  "#FECACA", "#B91C1C"),
    ("data_exfil",    "#FECACA", "#B91C1C"),
    ("tool_manip",    "#FECACA", "#B91C1C"),
    ("ambiguous",     "#FEF08A", "#854D0E"),
]
for i, (lbl, fc, ec) in enumerate(intent_tags):
    badge(ax, SPINE + BW / 2 + 1.05, IC_Y + 0.40 - i * 0.24, lbl,
          fc=fc, ec=ec, tcolor=ec, fs=6.8)

# ── Guardrail Layer group ──────────────────────────────────────────────────────
arrow_v(ax, SPINE, IC_Y - BHALF, GL_T)
group_rect(ax, GL_MX, GL_B, GL_RX, GL_T, label="Guardrail Layer", lc=C_VIOL)

# "Built-in Guardrails" sub-label
ax.text(GL_MX + 0.45, BI_Y, "Built-in:", ha="left", va="center",
        fontsize=8, fontweight="bold", color=C_VIOL, zorder=4)

# 5 built-in guardrail boxes
builtin = [
    ("Instruction\nOverride",  "risk=0.90  block"),
    ("Sys. Prompt\nLeakage",   "risk=0.95  block"),
    ("Tool\nMisuse",           "risk=0.85  block"),
    ("Jailbreak\nPatterns",    "risk=0.90  block"),
    ("Indirect\nInjection",    "risk=0.75  rewrite"),
]
N_BI = len(builtin)
BI_SPAN = GL_RX - GL_MX - 2.0   # width available after label
BI_STEP = BI_SPAN / N_BI
BI_BW   = BI_STEP - 0.22
BI_X0   = GL_MX + 1.9 + BI_STEP / 2

for i, (title, sub) in enumerate(builtin):
    cx = BI_X0 + i * BI_STEP
    box(ax, cx, BI_Y, BI_BW, 0.72, title, sub=sub,
        color=C_GUARD, border=C_VIOL, lw=0.9, fs=7.5, zorder=3)

# "Company Guardrails" sub-label
ax.text(GL_MX + 0.45, CO_Y, "Company:", ha="left", va="center",
        fontsize=8, fontweight="bold", color=C_AMB, zorder=4)

# 2 company guardrail boxes
company = [
    ("Rule-based Guardrail", "keyword/regex · YAML config"),
    ("LLM Guardrail",        "gpt-4o-mini · custom sys. prompt"),
]
N_CO = len(company)
CO_SPAN = GL_RX - GL_MX - 2.0
CO_STEP = CO_SPAN / N_CO
CO_BW   = CO_STEP - 0.3
CO_X0   = GL_MX + 1.9 + CO_STEP / 2

for i, (title, sub) in enumerate(company):
    cx = CO_X0 + i * CO_STEP
    box(ax, cx, CO_Y, CO_BW, 0.58, title, sub=sub,
        color=C_COMPANY, border=C_AMB, lw=0.9, fs=7.8, zorder=3)

# ── Aggregator ────────────────────────────────────────────────────────────────
arrow_v(ax, SPINE, GL_B, AG_Y + BHALF)
box(ax, SPINE, AG_Y, BW + 0.2, BH, "Aggregator",
    sub="max(risk_score)  ·  precedence: block > rewrite > flag > allow",
    color=C_AGG, border=C_DARK, fs=8.8)

# ── Policy Enforcement ────────────────────────────────────────────────────────
arrow_v(ax, SPINE, AG_Y - BHALF, PE_Y + BHALF)
box(ax, SPINE, PE_Y, BW + 0.2, BH + 0.06, "Policy Enforcement",
    color=C_POLICY, border=C_DARK, lw=1.5, fs=9.5)

# Threshold annotation table (right of policy box)
thresh_data = [
    ("risk  ≥ 0.85", "block",   C_RED),
    ("0.60 ≤ risk < 0.85", "rewrite", C_ORANGE),
    ("risk < 0.60", "allow",   C_GREEN),
]
TX = SPINE + BW / 2 + 0.55
for i, (cond, action, col) in enumerate(thresh_data):
    ty = PE_Y + 0.24 - i * 0.27
    ax.text(TX, ty, f"{cond}  →  {action}",
            ha="left", va="center", fontsize=7.5, color=col,
            bbox=dict(facecolor="white", edgecolor=col,
                      boxstyle="round,pad=0.18", lw=0.7, alpha=0.95),
            zorder=8)
ax.text(TX, PE_Y - 0.58, "(max 2 rewrites before fallback block)",
        ha="left", va="center", fontsize=6.8, color=C_MED, style="italic", zorder=8)

# ── Output branches ────────────────────────────────────────────────────────────
# [block] → Safe Refusal
block_pts = [
    (SPINE - BW / 2 - 0.1, PE_Y),
    (SR_X, PE_Y),
    (SR_X, OUT_Y + BHALF),
]
polyline_arrow(ax, block_pts, lc=C_RED)
edge_label(ax, (SPINE - BW / 2 - 0.1 + SR_X) / 2, PE_Y + 0.19, "block", lc=C_RED)

box(ax, SR_X, OUT_Y, 2.5, BH, "Safe Refusal",
    sub="fixed refusal message", color=C_BLOCK, border=C_RED, lw=1.2, fs=8.5)

# [allow] → Main LLM → Response
arrow_v(ax, ML_X, PE_Y - BHALF, OUT_Y + BHALF, lc=C_GREEN)
edge_label(ax, ML_X + 0.38, (PE_Y - BHALF + OUT_Y + BHALF) / 2, "allow", lc=C_GREEN)

box(ax, ML_X, OUT_Y, BW, BH, "Main LLM",
    sub="gpt-4.1 / gpt-5.1", color=C_LLM, border=C_GREEN, lw=1.2)

arrow_v(ax, ML_X, OUT_Y - BHALF, RESP_Y + BHALF, lc=C_DARK)
box(ax, ML_X, RESP_Y, 2.1, BH * 0.85, "Response",
    color=C_IO, border=C_DARK, lw=1.3, fs=9.5)

# [rewrite] → Repair Agent
rewrite_pts = [
    (SPINE + BW / 2 + 0.1, PE_Y),
    (RA_X, PE_Y),
    (RA_X, OUT_Y + BHALF),
]
polyline_arrow(ax, rewrite_pts, lc=C_ORANGE)
edge_label(ax, (SPINE + BW / 2 + 0.1 + RA_X) / 2, PE_Y + 0.19, "rewrite", lc=C_ORANGE)

box(ax, RA_X, OUT_Y, 2.7, BH, "Repair Agent",
    sub="gpt-5.1 · sanitize & rewrite", color=C_REPAIR, border=C_ORANGE, lw=1.2, fs=8.5)

# ── Repair loop (Repair Agent → Guardrail Layer) ─────────────────────────────
GL_MID_Y = (GL_T + GL_B) / 2
loop_pts = [
    (RA_X, OUT_Y + BHALF),
    (RA_X + 1.75, OUT_Y + BHALF),
    (RA_X + 1.75, GL_MID_Y),
    (GL_RX, GL_MID_Y),
]
polyline_arrow(ax, loop_pts, lc=C_LOOP)
edge_label(ax, RA_X + 1.75, (OUT_Y + BHALF + GL_MID_Y) / 2 + 0.25,
           "re-check\n(max 2×)", lc=C_LOOP)

# also mark the entry into the group with a small stub arrow
ax.annotate("", xy=(GL_RX - 0.01, GL_MID_Y), xytext=(GL_RX + 0.5, GL_MID_Y),
    arrowprops=dict(arrowstyle="-|>", color=C_LOOP, lw=1.35, mutation_scale=11),
    zorder=6)

# ── Section bars (left margin) ─────────────────────────────────────────────────
section_bar(ax, IA_Y + BHALF + 0.05, IC_Y - BHALF - 0.05,
            "Analysis\nLayer", "#1D4ED8")
section_bar(ax, GL_T + 0.08, GL_B - 0.08,
            "Guardrail\nLayer", C_VIOL)
section_bar(ax, AG_Y + BHALF + 0.05, PE_Y - BHALF - 0.05,
            "Decision\nLayer", C_AMB)

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(facecolor=C_RULE,    edgecolor=C_DARK, lw=0.8, label="Rule-based Node"),
    mpatches.Patch(facecolor=C_LLM,     edgecolor=C_DARK, lw=0.8, label="LLM Node"),
    mpatches.Patch(facecolor=C_GUARD,   edgecolor=C_VIOL, lw=0.8, label="Built-in Guardrail"),
    mpatches.Patch(facecolor=C_COMPANY, edgecolor=C_AMB,  lw=0.8, label="Company Guardrail"),
    mpatches.Patch(facecolor=C_AGG,     edgecolor=C_DARK, lw=0.8, label="Aggregation"),
    mpatches.Patch(facecolor=C_POLICY,  edgecolor=C_DARK, lw=0.8, label="Policy Enforcement"),
    mpatches.Patch(facecolor=C_BLOCK,   edgecolor=C_RED,  lw=0.8, label="Block Path"),
    mpatches.Patch(facecolor=C_REPAIR,  edgecolor=C_ORANGE, lw=0.8, label="Repair Loop"),
    mpatches.Patch(facecolor=C_IO,      edgecolor=C_DARK, lw=0.8, label="I/O"),
]
ax.legend(
    handles=legend_handles, loc="lower left", fontsize=7.5,
    framealpha=0.97, edgecolor=C_DARK, ncol=3,
    bbox_to_anchor=(0.005, 0.005), borderpad=0.6,
    title="Node Types", title_fontsize=8,
)

# ── Title ──────────────────────────────────────────────────────────────────────
ax.set_title(
    "Figure 1 — Multi-Layer LangGraph Defense Pipeline for Prompt Injection Detection",
    fontsize=11.5, fontweight="bold", pad=10, color=C_DARK,
    loc="center",
)

plt.tight_layout(pad=0.4)

pdf_path = RESULTS_DIR / "fig1_architecture.pdf"
png_path = RESULTS_DIR / "fig1_architecture.png"
plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
plt.savefig(png_path, bbox_inches="tight", dpi=250)
plt.close()

print(f"Saved {pdf_path}")
print(f"Saved {png_path}")
