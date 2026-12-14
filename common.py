"""Shared constants, questionnaire items and helpers for the Student Archetypes app."""
import os, json, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go

FEATURES = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism", "ASE"]
SHORT = ["Open", "Cons", "Extr", "Agre", "Neur", "ASE"]
LABEL = {"Openness": "Openness", "Conscientiousness": "Conscientiousness", "Extraversion": "Extraversion", "Agreeableness": "Agreeableness", "Neuroticism": "Neuroticism", "ASE": "Self-efficacy"}
BFI_KEY = {"Openness": ([5, 10, 15, 20, 25, 30], [10, 20, 30]), "Conscientiousness": ([3, 8, 13, 18, 23, 28], [3, 8, 28]),
           "Extraversion": ([1, 6, 11, 16, 21, 26], [1, 21, 26]), "Agreeableness": ([2, 7, 12, 17, 22, 27], [7, 17, 27]),
           "Neuroticism": ([4, 9, 14, 19, 24, 29], [14, 19, 24])}
BFI_ITEMS = ["Tends to be quiet.", "Is compassionate, has a soft heart.", "Tends to be disorganized.", "Worries a lot.", "Is fascinated by art, music, or literature.",
             "Is dominant, acts as a leader.", "Is sometimes rude to others.", "Has difficulty getting started on tasks.", "Tends to feel depressed, blue.", "Has little interest in abstract ideas.",
             "Is full of energy.", "Assumes the best about people.", "Is reliable, can always be counted on.", "Is emotionally stable, not easily upset.", "Is original, comes up with new ideas.",
             "Is outgoing, sociable.", "Can be cold and uncaring.", "Keeps things neat and tidy.", "Is relaxed, handles stress well.", "Has few artistic interests.",
             "Prefers to have others take charge.", "Is respectful, treats others with respect.", "Is persistent, works until the task is finished.", "Feels secure, comfortable with self.",
             "Is complex, a deep thinker.", "Is less active than other people.", "Tends to find fault with others.", "Can be somewhat careless.", "Is temperamental, gets emotional easily.", "Has little creativity."]
ASES_ITEMS = ["Feels confident that I can maintain the study schedule I set for myself.", "Believes I can sustain consistent study habits even when academic demands increase.",
              "Is confident in my ability to identify and study the most important topics when preparing for an assessment.", "Believes I can organize my academic time effectively to meet deadlines.",
              "Feels confident that I can complete academic tasks within planned timeframes.", "Trusts my ability to set realistic academic goals based on my own strengths and limitations.",
              "Believes I can prepare deeply for examinations using effective study strategies.", "Feels confident that I can recall what I studied during an exam session.",
              "Believes I can express what I learned clearly in written assessments.", "Trusts my ability to manage stress when preparing for examinations.",
              "Is confident that I can participate actively during class discussions.", "Feels confident in asking for clarification when I do not understand parts of a lesson.",
              "Believes I can remain focused during lectures even in distracting environments.", "Trusts my ability to understand complex academic lessons with sufficient effort.",
              "Believes I can create meaningful connections and analogies between the subjects I take.", "Is confident in summarizing and reprocessing main ideas from a lecture.",
              "Trusts my ability to manage academic anxiety when it arises.", "Believes I can stay motivated even when academic outcomes are uncertain.",
              "Avoids feeling discouraged when I encounter academic setbacks.", "Believes I can recover academic confidence after stressful or demanding periods."]
PROGRAMS = ["AA Sports Studies", "BA Communication and Media Arts", "BA English (Creative Writing)", "BS Agribusiness Economics", "BS Anthropology", "BS Applied Mathematics",
            "BS Architecture", "BS Biology", "BS Computer Science", "BS Data Science", "BS Food Technology", "Bachelor of Sports Science"]
SEX = ["Female", "Male", "Prefer not to say"]
YEARS = ["1st year", "2nd year", "3rd year", "4th year", "5th year or above"]   # EDIT to match your Google Form options
CONSENT_TEXT = """**About this questionnaire.** This is part of a thesis study at the University of the Philippines Mindanao on student personality and academic self-efficacy.
It has 50 statements and takes about 10 minutes. It is voluntary, you may stop at any time, and you will not be asked for your name or email.

[REPLACE THIS PARAGRAPH WITH THE INFORMED-CONSENT AND DATA-PRIVACY TEXT APPROVED BY YOUR ETHICS REVIEW BOARD AND DATA PROTECTION OFFICER.]"""
CONSENT_LABEL = "I have read the information above and I agree to take part in this study."
REF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_model.json")
COLORS = ["#FF6070", "#40E890", "#FFD200", "#6EC1FF", "#C79BFF", "#FF9A4D", "#9AE6B4", "#F6AD55"]

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@400;500;700&family=DM+Mono:wght@500&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1500px}
h1,h2,h3{font-family:'Bebas Neue',sans-serif!important;letter-spacing:.05em;font-weight:400!important}
[data-testid="stSidebar"]{background:#3D0610;border-right:1px solid rgba(255,180,180,.25)}
[data-testid="stVerticalBlockBorderWrapper"]{background:#6B1020;border:1px solid rgba(255,180,180,.25)!important;border-radius:10px}
.hero{background:linear-gradient(150deg,#3D0610,#5A0C1A 55%,#3D0610);border:1px solid rgba(255,180,180,.38);border-radius:12px;padding:16px 24px;margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;gap:20px}
.eyebrow{font:500 11px 'DM Mono',monospace;letter-spacing:.2em;color:#40E890;text-transform:uppercase}
.htitle{font:38px/1.05 'Bebas Neue',sans-serif;letter-spacing:.03em;margin:4px 0}.hsub{color:#FFD8DC;font-size:13px}
.chip{font:600 10px 'DM Mono',monospace;letter-spacing:.08em;padding:3px 9px;border-radius:4px;white-space:nowrap}
.real{background:#1EBF68;color:#04210f}.demo{background:#FFD200;color:#3a2d00}
.kpi{background:#6B1020;border:1px solid rgba(255,180,180,.25);border-radius:10px;padding:12px 10px;text-align:center;height:100%}
.kn{font:40px/1 'Bebas Neue',sans-serif;color:#FF3350}.kg{color:#40E890}.ky{color:#FFD200}
.kl{font-size:11.5px;color:#FFD8DC;margin-top:4px;line-height:1.3}
.ptitle{font:600 12px 'DM Mono',monospace;letter-spacing:.14em;color:#FF6070;text-transform:uppercase;margin-bottom:2px}
.psub{font-size:12px;color:#FFD8DC;margin-bottom:6px}
.banner{background:#FFD200;color:#3a2d00;font-weight:600;font-size:13px;border-radius:8px;padding:8px 14px;margin:0 0 12px}
.take{background:rgba(255,255,255,.07);border-left:3px solid #40E890;border-radius:4px;padding:6px 10px;font-size:12.5px;color:#fff;margin-top:6px}
.scale{background:#6B1020;border:1px solid rgba(255,180,180,.25);border-radius:8px;padding:8px 12px;font-size:13px;margin:6px 0 10px}
</style>"""
def inject_css(): st.markdown(CSS, unsafe_allow_html=True)

def score_answers(b, a):
    vals = {t: float(np.mean([6 - b[q - 1] if q in rev else b[q - 1] for q in qs])) for t, (qs, rev) in BFI_KEY.items()}; vals["ASE"] = float(np.mean(a))
    return pd.Series(vals)[FEATURES]

def load_reference():
    try:
        with open(REF_PATH, encoding="utf-8") as f: return json.load(f)
    except Exception: return None

def zf(row, mu, sd, f): return (row[f] - mu[f]) / sd[f]
def considerations(row, mu, sd, fz=.5):
    t = []
    if zf(row, mu, sd, "ASE") <= -fz: t.append("Confidence-building through early, graded successes and specific feedback")
    if zf(row, mu, sd, "Conscientiousness") <= -fz: t.append("Planning, time-management and procrastination support")
    if zf(row, mu, sd, "Neuroticism") >= fz: t.append("Test-anxiety and stress-management resources")
    if zf(row, mu, sd, "Extraversion") <= -fz: t.append("Low-barrier ways to ask for help and take part (written or scheduled options)")
    return t or ["No group-specific need flagged; general evidence-based study support applies"]
def words(row, mu, sd, fz=.5):
    hi = [LABEL[f].lower() for f in FEATURES if zf(row, mu, sd, f) >= fz]; lo = [LABEL[f].lower() for f in FEATURES if zf(row, mu, sd, f) <= -fz]
    s = ("higher " + ", ".join(hi) if hi else "")
    if lo: s += (" and " if hi else "") + "lower " + ", ".join(lo)
    return ("On average, this group scores " + s + " than the sample.") if s else "On average, this group scores close to the sample average."

def radar_compare(student, sample, h=300):
    th = [LABEL[f] for f in FEATURES]
    fig = go.Figure([go.Scatterpolar(r=list(sample) + [sample[0]], theta=th + [th[0]], name="Sample average", line=dict(color="#FFFFFF", dash="dash")),
                     go.Scatterpolar(r=list(student) + [student[0]], theta=th + [th[0]], name="Your scores", fill="toself", line_color="#FFD200", fillcolor="#FFD200", opacity=.5)])
    fig.update_layout(polar=dict(radialaxis=dict(range=[1, 5], tickvals=[2, 3, 4, 5], gridcolor="rgba(255,255,255,.25)"), bgcolor="rgba(0,0,0,0)"), paper_bgcolor="rgba(0,0,0,0)",
                      font_color="#fff", margin=dict(l=40, r=40, t=10, b=30), height=h, legend=dict(orientation="h", y=-0.1)); return fig

def sheet_headers():
    return ["Timestamp", "Email", "Consent", "Sex", "Program", "Year"] + [f"{i}. {t}" for i, t in enumerate(BFI_ITEMS, 1)] + [f"{i}. {t}" for i, t in enumerate(ASES_ITEMS, 1)]
def sheets_ready():
    try: return "gcp_service_account" in st.secrets and "sheet_id" in st.secrets
    except Exception: return False
def save_response(sex, program, year, bfi, ases):
    """Append one anonymous response to the Google Sheet configured in Streamlit secrets. Same column layout as the Google Forms export."""
    import gspread
    gc = gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"])); ws = gc.open_by_key(st.secrets["sheet_id"]).sheet1
    if not ws.get_all_values(): ws.append_row(sheet_headers(), value_input_option="RAW")
    ws.append_row([dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"), "", CONSENT_LABEL, sex, program, year] + [int(x) for x in bfi] + [int(x) for x in ases], value_input_option="RAW")
