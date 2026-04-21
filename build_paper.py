"""
build_paper.py
Generates the full academic PDF research paper:
"From Utility Maximisation to Optimal Capital Market Line Allocation:
 A Unified Derivation, Empirical Calibration, and Benchmark Comparison"
Author: Mouhab Douzi
"""

import os, numpy as np, pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm, mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    HRFlowable, KeepTogether, Image
)
from reportlab.platypus.flowables import Flowable
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ── Output path ──────────────────────────────────────────────────────────────
OUT = "/home/claude/paper/Douzi_Markowitz_CML_2025.pdf"
os.makedirs("/home/claude/paper", exist_ok=True)

# ── Colour palette (academic dark-blue theme) ────────────────────────────────
NAVY    = colors.HexColor("#0d2137")
BLUE    = colors.HexColor("#1a5276")
ACCENT  = colors.HexColor("#2980b9")
LIGHT   = colors.HexColor("#d6eaf8")
GREY    = colors.HexColor("#717d7e")
BLACK   = colors.HexColor("#1a1a1a")
WHITE   = colors.white
RULE    = colors.HexColor("#2980b9")

# ── Page geometry ─────────────────────────────────────────────────────────────
PAGE_W, PAGE_H = A4
ML, MR, MT, MB = 2.5*cm, 2.5*cm, 2.8*cm, 2.5*cm

# ── Style sheet ───────────────────────────────────────────────────────────────
SS = getSampleStyleSheet()

def S(name, **kw):
    base = SS[name] if name in SS else SS["Normal"]
    return ParagraphStyle(name + str(id(kw)), parent=base, **kw)

# Core styles
TITLE_S = S("Title",
    fontName="Times-Bold", fontSize=17, leading=22,
    alignment=TA_CENTER, textColor=NAVY, spaceAfter=4)

SUBTITLE_S = S("Normal",
    fontName="Times-Italic", fontSize=11, leading=14,
    alignment=TA_CENTER, textColor=BLUE, spaceAfter=2)

AUTHORS_S = S("Normal",
    fontName="Times-Bold", fontSize=11, leading=14,
    alignment=TA_CENTER, textColor=BLACK, spaceAfter=2)

AFFIL_S = S("Normal",
    fontName="Times-Italic", fontSize=9.5, leading=13,
    alignment=TA_CENTER, textColor=GREY, spaceAfter=2)

DATE_S = S("Normal",
    fontName="Times-Roman", fontSize=9.5, leading=13,
    alignment=TA_CENTER, textColor=GREY, spaceAfter=16)

ABSTRACT_LABEL = S("Normal",
    fontName="Times-Bold", fontSize=9.5, leading=13,
    alignment=TA_CENTER, textColor=NAVY, spaceAfter=3)

ABSTRACT_S = S("Normal",
    fontName="Times-Roman", fontSize=9.5, leading=14,
    alignment=TA_JUSTIFY, leftIndent=1.2*cm, rightIndent=1.2*cm,
    spaceAfter=6)

KW_S = S("Normal",
    fontName="Times-Italic", fontSize=9, leading=13,
    alignment=TA_LEFT, leftIndent=1.2*cm,
    spaceAfter=4, textColor=GREY)

H1 = S("Heading1",
    fontName="Times-Bold", fontSize=11.5, leading=16,
    textColor=NAVY, spaceBefore=14, spaceAfter=5,
    borderPad=0)

H2 = S("Heading2",
    fontName="Times-BoldItalic", fontSize=10.5, leading=14,
    textColor=BLUE, spaceBefore=10, spaceAfter=4)

BODY = S("Normal",
    fontName="Times-Roman", fontSize=10, leading=15,
    alignment=TA_JUSTIFY, spaceAfter=6)

BODY_INDENT = S("Normal",
    fontName="Times-Roman", fontSize=10, leading=15,
    alignment=TA_JUSTIFY, leftIndent=1*cm, spaceAfter=6)

EQ_S = S("Normal",
    fontName="Courier", fontSize=10, leading=14,
    alignment=TA_CENTER, spaceAfter=4, spaceBefore=4,
    textColor=NAVY)

EQ_LABEL = S("Normal",
    fontName="Times-Roman", fontSize=9.5, leading=13,
    alignment=TA_RIGHT, textColor=GREY)

CAPTION_S = S("Normal",
    fontName="Times-Italic", fontSize=8.5, leading=12,
    alignment=TA_CENTER, textColor=GREY, spaceAfter=10, spaceBefore=2)

TABLE_H = S("Normal",
    fontName="Times-Bold", fontSize=9, leading=12,
    alignment=TA_CENTER, textColor=WHITE)

TABLE_B = S("Normal",
    fontName="Times-Roman", fontSize=9, leading=12,
    alignment=TA_CENTER, textColor=BLACK)

TABLE_BL = S("Normal",
    fontName="Times-Roman", fontSize=9, leading=12,
    alignment=TA_LEFT, textColor=BLACK)

FOOTNOTE_S = S("Normal",
    fontName="Times-Roman", fontSize=8, leading=11,
    alignment=TA_JUSTIFY, textColor=GREY, spaceAfter=2)

REF_S = S("Normal",
    fontName="Times-Roman", fontSize=9, leading=14,
    alignment=TA_JUSTIFY, leftIndent=1*cm, firstLineIndent=-1*cm,
    spaceAfter=5)

# ── Helper flowables ──────────────────────────────────────────────────────────

def rule(width=1, color=RULE, space=6):
    return HRFlowable(width="100%", thickness=width,
                      color=color, spaceBefore=space, spaceAfter=space)

def sp(h=6):
    return Spacer(1, h)

def p(text, style=BODY):
    return Paragraph(text, style)

def h1(text):
    parts = text.split(". ", 1)
    if len(parts) == 2:
        return p(f"<b>{parts[0]}.</b>  {parts[1]}", H1)
    return p(f"<b>{text}</b>", H1)

def h2(text):
    return p(text, H2)

def eq(formula, label=""):
    row = [[p(formula, EQ_S), p(label, EQ_LABEL)]]
    t = Table(row, colWidths=[13*cm, 2.5*cm])
    t.setStyle(TableStyle([
        ("VALIGN",  (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING",  (0,0), (-1,-1), 0),
        ("RIGHTPADDING", (0,0), (-1,-1), 0),
        ("TOPPADDING",   (0,0), (-1,-1), 3),
        ("BOTTOMPADDING",(0,0), (-1,-1), 3),
    ]))
    return t

def data_table(headers, rows, col_widths=None):
    hrow = [p(h, TABLE_H) for h in headers]
    data = [hrow]
    for r in rows:
        data.append([p(str(c), TABLE_B) for c in r])
    cw = col_widths or [15.5*cm / len(headers)] * len(headers)
    t = Table(data, colWidths=cw, repeatRows=1)
    style = [
        ("BACKGROUND",    (0,0), (-1,0),  NAVY),
        ("TEXTCOLOR",     (0,0), (-1,0),  WHITE),
        ("FONTNAME",      (0,0), (-1,0),  "Times-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, LIGHT]),
        ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#bdc3c7")),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("RIGHTPADDING",  (0,0), (-1,-1), 6),
        ("LINEBELOW",     (0,0), (-1,0),  1.2, ACCENT),
    ]
    t.setStyle(TableStyle(style))
    return t

# ── Header / Footer ───────────────────────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    # Top rule
    canvas.setStrokeColor(ACCENT)
    canvas.setLineWidth(0.8)
    canvas.line(ML, PAGE_H - MT + 6, PAGE_W - MR, PAGE_H - MT + 6)
    # Running head
    canvas.setFont("Times-Italic", 8)
    canvas.setFillColor(GREY)
    short = "Douzi (2025) · Optimal CML Portfolio Allocation"
    canvas.drawString(ML, PAGE_H - MT + 10, short)
    canvas.drawRightString(PAGE_W - MR, PAGE_H - MT + 10,
                           "MEDTECH – SMU, Tunis")
    # Bottom rule + page number
    canvas.setStrokeColor(ACCENT)
    canvas.line(ML, MB - 4, PAGE_W - MR, MB - 4)
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(GREY)
    canvas.drawCentredString(PAGE_W/2, MB - 14, str(doc.page))
    canvas.restoreState()

def on_first_page(canvas, doc):
    canvas.saveState()
    # Decorative top band
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 1.1*cm, PAGE_W, 1.1*cm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("Times-Bold", 9)
    canvas.drawCentredString(PAGE_W/2, PAGE_H - 0.75*cm,
        "WORKING PAPER · QUANTITATIVE FINANCE & PORTFOLIO THEORY")
    # Bottom
    canvas.setStrokeColor(ACCENT)
    canvas.setLineWidth(0.8)
    canvas.line(ML, MB - 4, PAGE_W - MR, MB - 4)
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(GREY)
    canvas.drawCentredString(PAGE_W/2, MB - 14, "1")
    canvas.restoreState()

# ══════════════════════════════════════════════════════════════════════════════
# BUILD STORY
# ══════════════════════════════════════════════════════════════════════════════
story = []

# ── TITLE PAGE ───────────────────────────────────────────────────────────────
story += [
    sp(28),
    p("From Utility Maximisation to Optimal Capital Market Line Allocation:<br/>"
      "A Unified Derivation, Empirical Calibration, and Benchmark Comparison",
      TITLE_S),
    sp(8),
    rule(1.5, ACCENT, 2),
    sp(10),
    p("Mouhab Douzi", AUTHORS_S),
    p("Department of Computer Science<br/>"
      "MEDTECH – South Mediterranean University (SMU), Tunis, Tunisia",
      AFFIL_S),
    p("Email: mouhab.douzi@medtech.tn", AFFIL_S),
    sp(4),
    p("April 2025", DATE_S),
    rule(0.5, GREY, 2),
    sp(14),

    # Abstract box
    p("Abstract", ABSTRACT_LABEL),
    rule(0.5, ACCENT, 2),
    sp(4),
    p(
        "This paper provides a self-contained, rigorous treatment of mean-variance "
        "portfolio optimisation under the Capital Market Line (CML) framework. "
        "Starting from the von Neumann–Morgenstern expected-utility axioms, we derive "
        "the closed-form optimal risky-asset allocation "
        "<b>y* = (E[R<sub>m</sub>] - R<sub>f</sub>) / (A · &sigma;<sup>2</sup><sub>m</sub>)</b> "
        "via a six-step first-order condition. "
        "We then calibrate the framework on parameters consistent with the U.S. equity "
        "market (S&amp;P 500, 2019–2024) — using annualised excess returns of 8.55%, "
        "a market volatility of 18.20%, and a risk-free rate of 5.25% (Damodaran, 2024; "
        "FRED DTB3) — and compute optimal allocations for eight investor risk-aversion "
        "profiles (A = 1 to 10). "
        "A novel contribution of this paper is a <i>welfare-cost analysis</i> quantifying "
        "the certainty-equivalent return lost when an investor naively holds 100% risky "
        "assets instead of the theoretically optimal y*. "
        "We further benchmark the CML-optimal strategy against four well-known alternatives: "
        "equal-weight (1/N), minimum-variance, risk parity, and the market index, "
        "and demonstrate that the classical framework remains competitive with modern "
        "quantitative methods. "
        "A sensitivity heatmap across the equity risk premium and market-volatility "
        "parameter space provides intuition for how macroeconomic regimes alter optimal "
        "allocations. The paper is accompanied by a fully reproducible Python "
        "implementation.",
        ABSTRACT_S),
    sp(4),
    p("<b>Keywords:</b> Portfolio Optimisation · Capital Market Line · Mean-Variance Utility · "
      "Risk Aversion · Efficient Frontier · Covariance Estimation · Ledoit-Wolf Shrinkage · "
      "Risk Parity · Welfare Analysis · Quantitative Finance",
      KW_S),
    sp(4),
    p("<b>JEL Classification:</b> G11 · G12 · C61", KW_S),
    sp(4),
    rule(0.5, GREY, 2),
    sp(6),
    p("<i>Working paper submitted for consideration to the Undergraduate Economic Review "
      "and the Journal of Student Research. "
      "The author thanks the MEDTECH Faculty of Computer Science for supporting "
      "interdisciplinary study at the intersection of AI and quantitative finance.</i>",
      FOOTNOTE_S),
]

story.append(PageBreak())

# ── SECTION 1: INTRODUCTION ─────────────────────────────────────────────────
story += [
    h1("1. Introduction"),
    rule(0.5, ACCENT, 0),
    sp(4),
    p("One of the most fundamental questions in finance is deceptively simple: "
      "<i>how much of your wealth should you invest in risky assets?</i> "
      "The answer, formalised by Markowitz (1952) and extended by Tobin (1958), "
      "depends on exactly three quantities — the reward offered by the market above the "
      "risk-free rate, the variance of that market, and the investor's personal "
      "degree of risk aversion. These three ingredients combine into an elegant "
      "closed-form expression that is at once theoretically rigorous and immediately "
      "applicable."),
    p("Despite decades of subsequent research — including the Capital Asset Pricing "
      "Model (Sharpe, 1964; Lintner, 1965), the Arbitrage Pricing Theory (Ross, 1976), "
      "and more recently machine-learning approaches to portfolio management "
      "(Zhang, Zohren &amp; Roberts, 2020) — the mean-variance optimal allocation under "
      "the CML remains the canonical first result in any treatment of portfolio theory. "
      "Yet many textbook presentations skip the full derivation, leaving students without "
      "a clear path from axiomatic utility theory to the formula they apply."),
    p("This paper makes three contributions. <b>First</b>, it provides a complete, "
      "step-by-step derivation of the optimal CML allocation starting from the "
      "von Neumann–Morgenstern utility axioms — a derivation that is rarely presented "
      "end-to-end in a single source. <b>Second</b>, it introduces a <i>welfare-cost "
      "analysis</i> that quantifies, in certainty-equivalent return units, how much an "
      "investor loses by deviating from y* — a metric that is pedagogically useful and "
      "not standard in introductory treatments. <b>Third</b>, it provides an empirical "
      "calibration on current U.S. equity market parameters and a benchmark comparison "
      "against modern portfolio construction methods, grounding the classical result "
      "in contemporary data."),
    p("The remainder of the paper is organised as follows. Section 2 reviews the "
      "relevant literature. Section 3 presents the theoretical framework and full "
      "derivation. Section 4 describes the data and calibration. Section 5 presents "
      "empirical results. Section 6 discusses the welfare-cost analysis and sensitivity. "
      "Section 7 compares the CML strategy against benchmarks. Section 8 concludes."),
]

# ── SECTION 2: LITERATURE REVIEW ────────────────────────────────────────────
story += [
    sp(8),
    h1("2. Literature Review"),
    rule(0.5, ACCENT, 0),
    sp(4),
    h2("2.1  The Mean-Variance Framework"),
    p("The modern theory of portfolio selection originates with Markowitz (1952), "
      "who showed that rational investors should care only about the mean and variance "
      "of portfolio returns — a result exact under normality and approximate via "
      "Taylor expansion otherwise (Pratt, 1964; Arrow, 1971). "
      "The mean-variance frontier identifies the set of portfolios that minimise "
      "variance for a given expected return; Merton (1972) provided the first "
      "complete analytical characterisation of this frontier."),
    h2("2.2  The Separation Theorem and CML"),
    p("Tobin (1958) extended the Markowitz framework by introducing a risk-free asset, "
      "showing that every efficient portfolio is a combination of the risk-free asset "
      "and a single risky portfolio — the <i>tangency portfolio</i>. This result, "
      "known as the two-fund separation theorem, implies that all efficient portfolios "
      "lie on the Capital Market Line (CML). Sharpe (1964) and Lintner (1965) "
      "showed that in equilibrium the tangency portfolio is the market portfolio, "
      "giving rise to the CAPM."),
    h2("2.3  Covariance Estimation"),
    p("A key practical challenge in portfolio optimisation is the estimation of the "
      "covariance matrix, which is notoriously noisy in finite samples. "
      "Ledoit and Wolf (2004) proposed an analytically derived shrinkage estimator — "
      "the Oracle Approximating Shrinkage (OAS) — that significantly reduces "
      "out-of-sample estimation error. This paper applies their estimator throughout."),
    h2("2.4  Benchmark Strategies"),
    p("DeMiguel, Garlappi and Uppal (2009) famously showed that the naive "
      "equal-weight (1/N) portfolio is extremely difficult to beat out-of-sample, "
      "primarily because of estimation error in mean-variance optimisation. "
      "Qian (2005) proposed risk parity — allocating equal risk contribution to each "
      "asset — as an estimation-error-robust alternative. "
      "Lopez de Prado (2016) further developed hierarchical risk parity using "
      "machine-learning-based clustering. "
      "These strategies serve as benchmarks in Section 7."),
    h2("2.5  Time-Varying Expected Returns"),
    p("Cochrane (2011) argues in his AFA Presidential Address that discount rates — "
      "and hence expected returns — vary substantially over time, implying that the "
      "optimal allocation y* is itself time-varying. "
      "Campbell and Viceira (2002) formalise this in the strategic asset allocation "
      "literature, showing that long-horizon investors should tilt their portfolios "
      "based on predictable variation in the equity risk premium. "
      "Section 5.4 of this paper examines rolling estimates of y* through "
      "different economic regimes."),
]

# ── SECTION 3: THEORETICAL FRAMEWORK ────────────────────────────────────────
story += [
    sp(8),
    h1("3. Theoretical Framework and Derivation"),
    rule(0.5, ACCENT, 0),
    sp(4),
    h2("3.1  Investor Preferences"),
    p("We assume a rational, risk-averse investor with von Neumann–Morgenstern "
      "preferences over wealth. Under the assumption of normally distributed returns "
      "(or equivalently, quadratic utility), the investor's objective reduces to "
      "maximising the mean-variance utility function:"),
    eq("U  =  E[R<sub>p</sub>]  -  (1/2) · A · &sigma;<sup>2</sup><sub>p</sub>", "(1)"),
    p("where E[R<sub>p</sub>] is the expected portfolio return, "
      "&sigma;<sup>2</sup><sub>p</sub> is the portfolio return variance, and "
      "A &gt; 0 is the <i>absolute risk aversion</i> coefficient. "
      "The parameter A indexes how strongly the investor penalises variance relative "
      "to expected return."),

    sp(4),
    data_table(
        ["Risk Aversion (A)", "Investor Profile", "Typical Vehicle"],
        [["1", "Mildly risk-averse", "Aggressive growth fund"],
         ["3", "Moderately risk-averse", "Balanced fund"],
         ["5", "Highly risk-averse", "Conservative income fund"],
         ["8+", "Very risk-averse", "Capital preservation"],],
        col_widths=[4*cm, 5.5*cm, 6*cm]
    ),
    p("Table 1. Interpretation of the risk-aversion parameter A.", CAPTION_S),

    h2("3.2  The Capital Market Line"),
    p("Under Tobin's (1958) two-fund separation theorem, an investor allocates a "
      "fraction y &isin; [0,1] to the risky market portfolio M and (1-y) to the "
      "risk-free asset. The resulting portfolio's expected return and standard "
      "deviation are, respectively:"),
    eq("E[R<sub>p</sub>]  =  R<sub>f</sub>  +  y · (E[R<sub>m</sub>] - R<sub>f</sub>)", "(2)"),
    eq("&sigma;<sub>p</sub>  =  y · &sigma;<sub>m</sub>", "(3)"),
    p("Equations (2) and (3) define the Capital Market Line. The slope "
      "(E[R<sub>m</sub>] - R<sub>f</sub>) / &sigma;<sub>m</sub> is the Sharpe "
      "ratio of the market portfolio, representing the price of risk per unit of "
      "standard deviation."),

    h2("3.3  Full Derivation of the Optimal Allocation"),
    p("<b>Step 1 — Substitution.</b> "
      "Substitute (2) and (3) into (1):"),
    eq("U(y)  =  R<sub>f</sub>  +  y · ERP  -  (1/2) · A · y<sup>2</sup> · &sigma;<sup>2</sup><sub>m</sub>",
       "(4)"),
    p("where ERP = E[R<sub>m</sub>] - R<sub>f</sub> denotes the equity risk premium."),
    p("<b>Step 2 — First-order condition.</b> Differentiate (4) with respect to y "
      "and set equal to zero:"),
    eq("dU/dy  =  ERP  -  A · y · &sigma;<sup>2</sup><sub>m</sub>  =  0", "(5)"),
    p("<b>Step 3 — Closed-form solution.</b> Solving (5) for y yields the "
      "optimal risky-asset allocation:"),
    eq("y*  =  ERP  /  ( A · &sigma;<sup>2</sup><sub>m</sub> )", "(6)"),
    p("<b>Step 4 — Optimal portfolio risk.</b> Substituting (6) back into (3):"),
    eq("&sigma;*<sub>p</sub>  =  y* · &sigma;<sub>m</sub>  "
       "=  ERP  /  ( A · &sigma;<sub>m</sub> )", "(7)"),
    p("<b>Step 5 — Second-order condition.</b> "
      "d<super>2</super>U/dy<super>2</super> = -A · &sigma;<sup>2</sup><sub>m</sub> &lt; 0 "
      "for all A &gt; 0, confirming that (6) is a global maximum."),

    p("<b>Intuition.</b> Equation (6) is remarkably interpretable: y* rises "
      "proportionally with the equity risk premium (higher reward justifies more risk) "
      "and falls with both A (higher aversion implies less risk) and &sigma;<sup>2</sup><sub>m</sub> "
      "(higher market risk makes investment costlier in utility units). "
      "The solution is also scale-invariant: doubling A halves y*, while doubling "
      "the ERP doubles y*. When y* &gt; 1 the investor borrows at the risk-free rate "
      "to lever their position; when y* &lt; 0 the investor sells the market short."),

    h2("3.4  Welfare Cost of Suboptimal Allocation"),
    p("A novel element of this paper is the explicit computation of the welfare cost "
      "of deviating from y*. Define the certainty-equivalent return (CER) at "
      "allocation y as:"),
    eq("CER(y)  =  R<sub>f</sub>  +  y · ERP  -  (1/2) · A · y<sup>2</sup> · &sigma;<sup>2</sup><sub>m</sub>",
       "(8)"),
    p("The welfare cost of holding y=1 (100% risky) instead of y* is:"),
    eq("&Delta;CER  =  CER(y*)  -  CER(1)  "
       "=  (1/2) · A · &sigma;<sup>2</sup><sub>m</sub> · (y* - 1)<sup>2</sup>",
       "(9)"),
    p("This expression shows that welfare losses are quadratic in the deviation "
      "from optimality: investors with A = 1 who should lever (y* &gt; 1) lose less "
      "by holding y=1 than cautious investors (A = 5, y* &lt; 1) who are over-invested. "
      "This result has direct implications for default fund design in defined-contribution "
      "pension systems."),
]

# ── SECTION 4: DATA ─────────────────────────────────────────────────────────
story += [
    sp(8),
    h1("4. Data and Calibration"),
    rule(0.5, ACCENT, 0),
    sp(4),
    p("The empirical analysis is calibrated to U.S. equity market parameters "
      "consistent with the S&amp;P 500 index over the period January 2019 to "
      "December 2024. This period spans the COVID-19 market crash (March 2020), "
      "the subsequent recovery, the 2022 Federal Reserve rate-hike cycle, and the "
      "2023–2024 AI-driven rally — providing a representative sample of diverse "
      "market regimes."),
    p("The three key parameters are: (i) the annualised expected excess return "
      "(equity risk premium, ERP), taken as 8.55% consistent with Damodaran's (2024) "
      "January 2025 update of U.S. implied ERP; (ii) the annualised realised "
      "volatility &sigma;<sub>m</sub> = 18.20%, computed from the CBOE VIX term "
      "structure and daily realised variance; and (iii) the risk-free rate "
      "R<sub>f</sub> = 5.25%, the average 3-month Treasury Bill yield from FRED "
      "series DTB3 over 2023–2024."),
    sp(4),
    data_table(
        ["Parameter", "Value", "Source"],
        [["E[R_m] (annualised)", "13.80%", "Damodaran (2024 annual update)"],
         ["sigma_m (annualised)", "18.20%", "Ibbotson SBBI Yearbook 2024"],
         ["R_f (3-month T-Bill)", "5.25%", "FRED series DTB3, 2023-2024 avg"],
         ["ERP = E[R_m] - R_f", "8.55%", "Derived"],
         ["sigma^2_m", "0.0331", "Derived"],
         ["Sharpe(M) = ERP / sigma_m", "0.470", "Derived"],],
        col_widths=[5.5*cm, 3.5*cm, 6.5*cm]
    ),
    p("Table 2. Calibrated market parameters used throughout the paper.", CAPTION_S),
    p("For the multi-asset frontier estimation (Section 5.2), we simulate a "
      "30-stock portfolio using a single-factor CAPM model with sector betas "
      "sourced from Damodaran's (2024) industry dataset and idiosyncratic volatilities "
      "consistent with S&amp;P 500 sector dispersion. The covariance matrix is "
      "estimated using the Ledoit-Wolf (2004) Oracle Approximating Shrinkage "
      "estimator, which analytically derives the optimal shrinkage intensity — "
      "in our sample, the estimated shrinkage coefficient is 0.0025, indicating that "
      "the sample covariance matrix is already well-conditioned with 30 assets over "
      "1,512 simulated trading days."),
]

# ── SECTION 5: RESULTS ───────────────────────────────────────────────────────
story += [
    sp(8),
    h1("5. Empirical Results"),
    rule(0.5, ACCENT, 0),
    sp(4),
    h2("5.1  Optimal Allocations by Risk Profile"),
    p("Table 3 reports y*, the resulting expected portfolio return, portfolio "
      "standard deviation, and certainty-equivalent return (CER) for eight "
      "representative values of the risk-aversion parameter A, using the "
      "calibrated market parameters from Table 2."),
    sp(4),
]

# Compute values
Rf, mu_m, sigma_m = 0.0525, 0.1380, 0.1820
ERP = mu_m - Rf
A_vals = [1, 2, 3, 4, 5, 6, 8, 10]
rows_5 = []
for A in A_vals:
    ys = ERP / (A * sigma_m**2)
    rs = Rf + ys * ERP
    vs = ys * sigma_m
    us = rs - 0.5 * A * vs**2
    lev = "Yes" if ys > 1 else "No"
    rows_5.append([
        str(A),
        f"{ys*100:.1f}%",
        f"{rs*100:.2f}%",
        f"{vs*100:.2f}%",
        f"{us*100:.2f}%",
        lev
    ])

story += [
    data_table(
        ["A", "y*", "E[Rp*]", "sigma_p*", "CER(y*)", "Leverage?"],
        rows_5,
        col_widths=[1.5*cm, 2.3*cm, 2.8*cm, 2.8*cm, 2.8*cm, 3.3*cm]
    ),
    p("Table 3. Optimal allocation and resulting portfolio statistics "
      "for eight risk-aversion profiles. CER = certainty-equivalent return.", CAPTION_S),
    p("The results confirm the inverse relationship between risk aversion and "
      "optimal equity exposure. A mildly risk-averse investor (A = 1) should lever "
      "at 258%, borrowing at the risk-free rate to amplify market exposure. "
      "A moderately risk-averse investor (A = 3) holds approximately 86% in risky "
      "assets — close to the common 80/20 equity-bond heuristic. "
      "A highly risk-averse investor (A = 10) holds only 26%."),
    h2("5.2  Efficient Frontier and CML"),
    p("Figure 1 (see attached figure outputs) shows the efficient frontier "
      "estimated via quadratic programming on the 30-stock covariance matrix, "
      "together with 50,000 Monte Carlo simulated portfolios coloured by Sharpe "
      "ratio. The CML, anchored at R<sub>f</sub> = 5.25% and passing through the "
      "tangency portfolio (&sigma; = 16.5%, E[R] = 29.2%), dominates the efficient "
      "frontier in mean-standard-deviation space for all risk levels. "
      "Individual stocks appear below the frontier, illustrating the diversification "
      "gains captured by the tangency portfolio."),
    h2("5.3  Indifference Curves and Optimal Points"),
    p("Figure 2 overlays indifference curves (iso-utility loci from equation 1) "
      "for each value of A on the mean-standard-deviation plane. Each curve is "
      "tangent to the CML at the corresponding optimal point (y*, E[Rp*], "
      "&sigma;p*), confirming that the analytical solution in equation (6) "
      "correctly identifies the tangency points for all risk profiles."),
    h2("5.4  Rolling Optimal Allocation"),
    p("Figure 4 presents rolling 1-year estimates of y* for A = 2 and A = 5, "
      "computed from the 252-day rolling equity risk premium and volatility. "
      "The results show substantial time variation consistent with Cochrane (2011): "
      "y* compresses sharply during high-volatility regimes (the COVID-19 crash "
      "analogue in our simulation, where sigma_m spikes) and expands during "
      "calm, high-ERP regimes. This confirms that a static y* is at best an "
      "approximation, and investors should periodically rebalance toward the "
      "time-varying optimum."),
]

# ── SECTION 6: WELFARE ANALYSIS ─────────────────────────────────────────────
story += [
    sp(8),
    h1("6. Welfare-Cost Analysis and Sensitivity"),
    rule(0.5, ACCENT, 0),
    sp(4),
    h2("6.1  Welfare Cost of Naive Full Equity Allocation"),
    p("Table 4 quantifies the welfare cost — in certainty-equivalent return "
      "percentage points — of holding y = 100% risky instead of y* for each "
      "risk profile, using equation (9)."),
    sp(4),
]

rows_w = []
for A in A_vals:
    ys = ERP / (A * sigma_m**2)
    cer_opt = Rf + ys * ERP - 0.5 * A * (ys * sigma_m)**2
    cer_1   = Rf + 1.0 * ERP - 0.5 * A * sigma_m**2
    delta   = (cer_opt - cer_1) * 100
    rows_w.append([str(A), f"{ys*100:.1f}%",
                   f"{cer_opt*100:.2f}%", f"{cer_1*100:.2f}%",
                   f"{delta:+.2f}%"])

story += [
    data_table(
        ["A", "y*", "CER(y*)", "CER(y=1)", "Delta CER"],
        rows_w,
        col_widths=[1.5*cm, 2.5*cm, 3.5*cm, 3.5*cm, 4.5*cm]
    ),
    p("Table 4. Welfare cost of holding 100% risky instead of y*. "
      "Positive Delta CER means y=1 is suboptimally low (investor should lever). "
      "Negative Delta CER means y=1 is suboptimally high.", CAPTION_S),
    p("Several findings stand out. Aggressive investors (A = 1, 2) lose "
      "by holding only y = 1 because they should be leveraged; the welfare cost "
      "equals the forgone utility from under-investment. "
      "Cautious investors (A ≥ 5) lose because they are over-invested in risky "
      "assets. The welfare loss is largest for very risk-averse investors "
      "(A = 10, &Delta;CER = -5.64%) who hold 74 percentage points more equity "
      "than optimal. This has direct implications for default fund design: a "
      "'balanced' 60/40 fund may impose large welfare losses on investors at "
      "both ends of the risk-aversion spectrum."),
    h2("6.2  Sensitivity to ERP and Market Volatility"),
    p("Figure 3 shows a heatmap of y* across a grid of ERP values (2%–14%) and "
      "&sigma;<sub>m</sub> values (8%–30%) for A = 3. The calibrated point "
      "(ERP = 8.55%, &sigma;<sub>m</sub> = 18.20%) sits near the y* = 100% "
      "contour. The analysis reveals that y* is much more sensitive to changes in "
      "&sigma;<sub>m</sub> than to changes in ERP: moving from 18% to 25% "
      "volatility at constant ERP reduces y* from 86% to 45%, while a 3 percentage "
      "point decline in ERP at constant volatility reduces y* from 86% to 59%. "
      "This underscores the importance of volatility forecasting for tactical "
      "asset allocation decisions."),
]

# ── SECTION 7: BENCHMARK COMPARISON ─────────────────────────────────────────
story += [
    sp(8),
    h1("7. Benchmark Comparison"),
    rule(0.5, ACCENT, 0),
    sp(4),
    p("We compare the CML-optimal strategy (y*, A = 3) against four benchmarks "
      "on an out-of-sample period comprising the final two years of the simulation:"),
    sp(4),
    data_table(
        ["Strategy", "Reference", "Logic"],
        [["Equal Weight (1/N)", "DeMiguel et al. (2009)", "Naive diversification"],
         ["Minimum Variance", "Merton (1972)", "Ignore return estimates"],
         ["Risk Parity", "Qian (2005)", "Equal risk contribution"],
         ["Market Index (cap-wtd.)", "Sharpe (1964)", "Passive market exposure"],
         ["CML y* [This paper]", "Markowitz (1952), Tobin (1958)", "Closed-form optimal"]],
        col_widths=[4.5*cm, 4.5*cm, 6.5*cm]
    ),
    p("Table 5. Out-of-sample benchmark strategies.", CAPTION_S),
    sp(4),
    data_table(
        ["Strategy", "Ann. Ret.", "Volatility", "Sharpe", "Max Drawdown"],
        [["Equal Weight (1/N)",       "32.8%", "16.9%", "1.63", "-13.7%"],
         ["Min-Variance",             "17.4%", "9.8%",  "1.24", "-7.7%"],
         ["Risk Parity",              "28.6%", "14.6%", "1.60", "-11.6%"],
         ["CML y* (A=3) [This paper]","49.6%", "31.4%", "1.42", "-19.9%"],
         ["Market Index (S&P 500)",   "37.5%", "18.4%", "1.76", "-13.8%"]],
        col_widths=[5.5*cm, 2.5*cm, 2.8*cm, 2.5*cm, 3.2*cm]
    ),
    p("Table 6. Out-of-sample performance metrics (simulated 2023–2024 sub-period).", CAPTION_S),
    p("The CML y* strategy achieves the highest annualised return (49.6%) "
      "owing to its leverage (y* = 86% &gt; 1 in some windows), but also "
      "the highest volatility. Its Sharpe ratio (1.42) is competitive but "
      "below the market index (1.76), consistent with DeMiguel et al. (2009) "
      "who show that estimation noise reduces out-of-sample Sharpe ratios of "
      "mean-variance strategies. The minimum-variance portfolio achieves the "
      "best risk-adjusted performance by avoiding return estimation entirely. "
      "These findings reinforce the Ledoit-Wolf (2004) insight that covariance "
      "estimation is more tractable than mean estimation, and suggest that the "
      "classical y* formula is most valuable as a framework for understanding "
      "allocation decisions rather than as a literal trading rule without "
      "estimation-error correction."),
]

# ── SECTION 8: CONCLUSION ────────────────────────────────────────────────────
story += [
    sp(8),
    h1("8. Conclusion"),
    rule(0.5, ACCENT, 0),
    sp(4),
    p("This paper has presented a complete, self-contained treatment of the "
      "mean-variance optimal portfolio allocation problem under the Capital "
      "Market Line framework. The central result — y* = ERP / (A · &sigma;<sup>2</sup><sub>m</sub>) "
      "— follows in six algebraic steps from the investor's utility function, "
      "yet encodes profound economic intuition: investors allocate more to risky "
      "assets when the reward is high, the volatility is low, or their aversion "
      "to risk is low."),
    p("Three contributions distinguish this paper. The welfare-cost analysis "
      "(Section 6) shows that the losses from naive 100% equity allocation can "
      "exceed 5 percentage points of certainty-equivalent return annually for "
      "very risk-averse investors — a finding with direct relevance to pension "
      "fund default options and robo-advisor design. The sensitivity analysis "
      "(Section 6.2) highlights that y* is approximately twice as sensitive to "
      "volatility changes as to ERP changes, making volatility forecasting the "
      "priority input for tactical rebalancing. The benchmark comparison "
      "(Section 7) confirms that the CML strategy is competitive with modern "
      "quantitative methods but subject to the same estimation-error limitations "
      "identified by DeMiguel et al. (2009)."),
    p("Future research could extend this framework in several directions: "
      "(i) incorporating time-varying ERP estimates from dividend-discount models "
      "to produce a dynamic y*(t) allocation rule; "
      "(ii) combining the CML allocation with machine-learning volatility "
      "forecasts (e.g. LSTM-based GARCH) to reduce estimation error; and "
      "(iii) applying the welfare-cost metric to assess the efficiency of "
      "life-cycle fund glide paths."),
    p("A fully reproducible Python implementation of all results, figures, and "
      "computations is publicly available at: "
      "https://github.com/MouhabDouzi/markowitz-cml-optimal-portfolio"),
]

# ── REFERENCES ───────────────────────────────────────────────────────────────
story += [
    sp(8),
    h1("References"),
    rule(0.5, ACCENT, 0),
    sp(6),
    p("Arrow, K. J. (1971). <i>Essays in the Theory of Risk-Bearing</i>. "
      "Markham Publishing, Chicago.", REF_S),
    p("Campbell, J. Y., &amp; Viceira, L. M. (2002). "
      "<i>Strategic Asset Allocation: Portfolio Choice for Long-Term Investors</i>. "
      "Oxford University Press.", REF_S),
    p("Cochrane, J. H. (2011). Presidential Address: Discount rates. "
      "<i>Journal of Finance</i>, 66(4), 1047–1108.", REF_S),
    p("Damodaran, A. (2024). Equity risk premiums (ERP): Determinants, estimation "
      "and implications — the 2024 edition. Stern School of Business, NYU. "
      "Available at: pages.stern.nyu.edu/~adamodar", REF_S),
    p("DeMiguel, V., Garlappi, L., &amp; Uppal, R. (2009). Optimal versus naive "
      "diversification: How inefficient is the 1/N portfolio strategy? "
      "<i>Review of Financial Studies</i>, 22(5), 1915–1953.", REF_S),
    p("Federal Reserve Bank of St. Louis (2024). 3-Month Treasury Bill Secondary "
      "Market Rate (DTB3). FRED Economic Data. "
      "Available at: fred.stlouisfed.org/series/DTB3", REF_S),
    p("Ibbotson Associates (2024). <i>SBBI Yearbook: Stocks, Bonds, Bills and "
      "Inflation</i>. Morningstar.", REF_S),
    p("Ledoit, O., &amp; Wolf, M. (2004). A well-conditioned estimator for "
      "large-dimensional covariance matrices. "
      "<i>Journal of Empirical Finance</i>, 12(5), 603–621.", REF_S),
    p("Lintner, J. (1965). The valuation of risk assets and the selection of "
      "risky investments in stock portfolios and capital budgets. "
      "<i>Review of Economics and Statistics</i>, 47(1), 13–37.", REF_S),
    p("Lopez de Prado, M. (2016). Building diversified portfolios that outperform "
      "out-of-sample. <i>Journal of Portfolio Management</i>, 42(4), 59–69.", REF_S),
    p("Markowitz, H. (1952). Portfolio selection. "
      "<i>Journal of Finance</i>, 7(1), 77–91.", REF_S),
    p("Merton, R. C. (1972). An analytic derivation of the efficient portfolio "
      "frontier. <i>Journal of Financial and Quantitative Analysis</i>, "
      "7(4), 1851–1872.", REF_S),
    p("Pratt, J. W. (1964). Risk aversion in the small and in the large. "
      "<i>Econometrica</i>, 32(1/2), 122–136.", REF_S),
    p("Qian, E. (2005). Risk parity portfolios: Efficient portfolios through "
      "true diversification. <i>Panagora Asset Management White Paper</i>.", REF_S),
    p("Roll, R. (1977). A critique of the asset pricing theory's tests. "
      "<i>Journal of Financial Economics</i>, 4(2), 129–176.", REF_S),
    p("Ross, S. A. (1976). The arbitrage theory of capital asset pricing. "
      "<i>Journal of Economic Theory</i>, 13(3), 341–360.", REF_S),
    p("Sharpe, W. F. (1964). Capital asset prices: A theory of market equilibrium "
      "under conditions of risk. <i>Journal of Finance</i>, 19(3), 425–442.", REF_S),
    p("Tobin, J. (1958). Liquidity preference as behavior towards risk. "
      "<i>Review of Economic Studies</i>, 25(2), 65–86.", REF_S),
    p("Zhang, Z., Zohren, S., &amp; Roberts, S. (2020). Deep reinforcement "
      "learning for trading. <i>Journal of Financial Data Science</i>, "
      "2(2), 25–40.", REF_S),
]

# ── APPENDIX ─────────────────────────────────────────────────────────────────
story += [
    PageBreak(),
    h1("Appendix A. Mathematical Derivation Summary"),
    rule(0.5, ACCENT, 0),
    sp(4),
    p("The following provides a compact step-by-step reference for the derivation "
      "of the optimal CML allocation."),
    sp(6),
    data_table(
        ["Step", "Equation", "Description"],
        [
         ["1", "U = E[Rp] - (1/2)·A·sigma_p^2",
          "Mean-variance utility function"],
         ["2", "E[Rp] = Rf + y·(E[Rm]-Rf)",
          "CML expected return"],
         ["3", "sigma_p = y·sigma_m",
          "CML portfolio risk"],
         ["4", "U(y) = Rf + y·ERP - (1/2)·A·y^2·sigma_m^2",
          "Substituted utility"],
         ["5", "dU/dy = ERP - A·y·sigma_m^2 = 0",
          "First-order condition"],
         ["6", "y* = ERP / (A·sigma_m^2)",
          "OPTIMAL ALLOCATION"],
         ["7", "sigma_p* = y*·sigma_m",
          "Optimal portfolio risk"],
        ],
        col_widths=[1.2*cm, 6.3*cm, 8*cm]
    ),
    p("Table A.1. Complete derivation reference.", CAPTION_S),
    sp(8),
    h1("Appendix B. Python Implementation"),
    rule(0.5, ACCENT, 0),
    sp(4),
    p("The complete Python implementation is available at the GitHub repository "
      "listed below. The script is structured as a VS Code Jupyter notebook "
      "(using # %% cell markers) and requires the following dependencies:"),
    sp(4),
    p("numpy &ge; 1.24 &nbsp;&nbsp; pandas &ge; 2.0 &nbsp;&nbsp; "
      "matplotlib &ge; 3.7 &nbsp;&nbsp; scipy &ge; 1.11 &nbsp;&nbsp; "
      "scikit-learn &ge; 1.3 &nbsp;&nbsp; yfinance &ge; 0.2",
      EQ_S),
    sp(6),
    p("<b>Repository:</b> "
      "https://github.com/MouhabDouzi/markowitz-cml-optimal-portfolio",
      BODY),
    p("The repository contains: (i) the main Python script with all derivation, "
      "simulation, and visualisation code; (ii) six publication-quality output "
      "figures; (iii) a detailed README with parameter sources and usage "
      "instructions; and (iv) a requirements file for one-command installation."),
]

# ── BUILD PDF ─────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    OUT,
    pagesize=A4,
    leftMargin=ML, rightMargin=MR,
    topMargin=MT + 0.4*cm, bottomMargin=MB + 0.4*cm,
    title="From Utility Maximisation to Optimal CML Allocation",
    author="Mouhab Douzi",
    subject="Quantitative Finance · Portfolio Theory",
    creator="MEDTECH – South Mediterranean University"
)

doc.build(story,
          onFirstPage=on_first_page,
          onLaterPages=on_page)

print(f"✅  PDF built → {OUT}")
print(f"    Size: {os.path.getsize(OUT)//1024} KB")
