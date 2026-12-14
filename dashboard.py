"""Student Archetypes Dashboard: personality (BFI-2-S) + academic self-efficacy (ASES) profiling, UP Mindanao.
Runs the thesis pipeline live: DBSCAN screen -> K-Means -> mixture check -> stability -> explanation -> advising prototype.
Shows aggregate results only. Contact columns are never used or displayed."""
import os, io, glob, json, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score, balanced_accuracy_score)
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURES = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism", "ASE"]
SHORT = ["Open", "Cons", "Extr", "Agre", "Neur", "ASE"]
NICE = {"ASE": "self-efficacy"}
BFI_KEY = {"Openness": ([5, 10, 15, 20, 25, 30], [10, 20, 30]), "Conscientiousness": ([3, 8, 13, 18, 23, 28], [3, 8, 28]),
           "Extraversion": ([1, 6, 11, 16, 21, 26], [1, 21, 26]), "Agreeableness": ([2, 7, 12, 17, 22, 27], [7, 17, 27]),
           "Neuroticism": ([4, 9, 14, 19, 24, 29], [14, 19, 24])}
SEED, MIN_GROUP = 42, 5
COLORS = ["#FF6070", "#40E890", "#FFD200", "#6EC1FF", "#C79BFF", "#FF9A4D", "#9AE6B4", "#F6AD55"]

st.markdown("""<style>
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
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ optional password gate (set APP_PASSWORD in Streamlit secrets or environment)
def _password():
    try: return st.secrets.get("APP_PASSWORD", None)
    except Exception: return os.environ.get("APP_PASSWORD")
_pw = _password() or os.environ.get("APP_PASSWORD")
if _pw and st.session_state.get("ok") != True:
    st.markdown("### 🎓 Student Archetypes Dashboard"); entered = st.text_input("Password", type="password")
    if entered and entered == _pw: st.session_state["ok"] = True; st.rerun()
    st.stop()

# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_workbook(file_bytes):
    xl = pd.ExcelFile(io.BytesIO(file_bytes))
    sheet = "Form Responses 1" if "Form Responses 1" in xl.sheet_names else xl.sheet_names[0]
    raw = pd.read_excel(xl, sheet_name=sheet)
    if raw.shape[1] < 56 or "quiet" not in str(raw.columns[6]).lower() or "recover" not in str(raw.columns[55]).lower():
        raise ValueError("Unexpected layout: expected the Google Forms export with BFI items in columns 7-36 and ASES in 37-56.")
    src = raw["DATA_SOURCE"].astype(str).str.upper() if "DATA_SOURCE" in raw.columns else pd.Series("REAL", index=raw.index)
    consent = raw.iloc[:, 2].astype(str).str.contains("agree", case=False, na=False) | (src == "SYNTHETIC")
    B = raw.iloc[:, 6:36].apply(pd.to_numeric, errors="coerce"); B.columns = [f"B{i}" for i in range(1, 31)]
    S = raw.iloc[:, 36:56].apply(pd.to_numeric, errors="coerce"); S.columns = [f"S{i}" for i in range(1, 21)]
    keyed = {t: pd.DataFrame({f"B{q}": (6 - B[f"B{q}"] if q in rev else B[f"B{q}"]) for q in qs}) for t, (qs, rev) in BFI_KEY.items()}; keyed["ASE"] = S
    sc = pd.DataFrame({f: keyed[f].mean(axis=1).where(keyed[f].notna().all(axis=1)) for f in FEATURES})
    ok = consent & sc.notna().all(axis=1)
    meta = pd.DataFrame({"source": src, "program": raw.iloc[:, 4].astype(str).str.strip()})
    return sc[ok].reset_index(drop=True), meta[ok].reset_index(drop=True), {k: v[ok].reset_index(drop=True) for k, v in keyed.items()}, len(raw)

# ------------------------------------------------------------------ pipeline
def choose_ms(n): return max(MIN_GROUP, int(round(np.log(n))))
def screen(X, q=0.9):
    ms = choose_ms(len(X)); d = np.sort(NearestNeighbors(n_neighbors=ms + 1).fit(X).kneighbors(X)[0][:, ms])
    eps = float(np.quantile(d, q)); return DBSCAN(eps=eps, min_samples=ms).fit_predict(X), eps, ms, d
def once(vals, k):
    X = StandardScaler().fit_transform(vals); lab, _, _, _ = screen(X); kp = lab != -1
    full = np.full(len(vals), -1); full[np.where(kp)[0]] = KMeans(k, n_init=10, random_state=SEED).fit(X[kp]).labels_; return full

@st.cache_data(show_spinner=False)
def analyze(sc, k):
    vals = sc[FEATURES].values; scaler = StandardScaler().fit(vals); X = scaler.transform(vals)
    noise_lab, eps, ms, kd = screen(X); keep = noise_lab != -1; Xk = X[keep]
    km = KMeans(k, n_init=15, random_state=SEED).fit(Xk); lab = km.labels_; centers = km.cluster_centers_
    full = np.full(len(X), -1); full[np.where(keep)[0]] = lab
    scr = sc[FEATURES][keep].reset_index(drop=True)
    prof = scr.assign(g=lab).groupby("g")[FEATURES].mean(); prof["n"] = np.bincount(lab, minlength=k)
    eta = {}
    for f in FEATURES:
        x = scr[f].values; g = x.mean(); eta[f] = sum((lab == c).sum() * (x[lab == c].mean() - g) ** 2 for c in range(k)) / ((x - g) ** 2).sum()
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(2, int(.03 * len(lab))), random_state=SEED).fit(scr.values, lab)
    gm = GaussianMixture(k, covariance_type="diag", n_init=10, random_state=SEED).fit(Xk)
    pca = PCA(2, random_state=SEED).fit(Xk); P = pca.transform(X)
    def ax_text(i):
        l = pd.Series(pca.components_[i], index=FEATURES); nm = lambda f: NICE.get(f, f.lower())
        hi = [nm(f) for f in FEATURES if l[f] >= .35]; lo = [nm(f) for f in FEATURES if l[f] <= -.35]
        return f"PC{i+1} ({100*pca.explained_variance_ratio_[i]:.0f}%): higher " + (", ".join(hi) if hi else "mixed") + ("; lower " + ", ".join(lo) if lo else "")
    strat = lab if np.bincount(lab).min() >= 2 and int(np.ceil(.25 * len(lab))) >= k else None
    Xtr, Xte, ytr, yte = train_test_split(Xk, lab, test_size=.25, stratify=strat, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    pi = permutation_importance(rf, Xte, yte, scoring="balanced_accuracy", n_repeats=15, random_state=SEED)
    return dict(k=k, N=len(X), eps=eps, ms=ms, kd=kd, keep=keep, n_noise=int((~keep).sum()), Xk=Xk, lab=lab, full=full, centers=centers, scaler_mean=scaler.mean_,
                scaler_scale=scaler.scale_, prof=prof, scr=scr, eta=pd.Series(eta).sort_values(ascending=False), P=P, ax_x=ax_text(0), ax_y=ax_text(1),
                sil=silhouette_score(Xk, lab), ch=calinski_harabasz_score(Xk, lab), db=davies_bouldin_score(Xk, lab), gmm_ari=adjusted_rand_score(lab, gm.predict(Xk)),
                rf_acc=balanced_accuracy_score(yte, rf.predict(Xte)), rf_imp=pd.DataFrame({"f": FEATURES, "imp": pi.importances_mean, "sd": pi.importances_std}).sort_values("imp"),
                rules=export_text(tree, feature_names=FEATURES, class_names=[f"C{i+1}" for i in range(k)], decimals=2))

@st.cache_data(show_spinner=False)
def sweep(sc):
    A = {k: analyze(sc, k) for k in range(2, 9)}
    t = pd.DataFrame({"K": list(A), "Silhouette": [a["sil"] for a in A.values()], "Calinski_Harabasz": [a["ch"] for a in A.values()],
                      "Davies_Bouldin": [a["db"] for a in A.values()], "Smallest_group": [int(a["prof"].n.min()) for a in A.values()]})
    Xk = A[2]["Xk"]; rows = []
    for k in range(1, 9):
        g = GaussianMixture(k, covariance_type="diag", n_init=10, random_state=SEED).fit(Xk); post = g.predict_proba(Xk)
        ent = 1 - (-(post * np.log(post + 1e-12)).sum() / (len(post) * np.log(k))) if k > 1 else np.nan
        rows.append({"K": k, "BIC": g.bic(Xk), "AIC": g.aic(Xk), "Entropy": ent})
    return t, pd.DataFrame(rows)

@st.cache_data(show_spinner=False)
def stability(sc, k, n_ari=100, n_boot=200):
    A = analyze(sc, k); vals = sc[FEATURES].values; N = len(vals); ref = A["full"]; rng = np.random.default_rng(SEED); aris = []
    for _ in range(n_ari):
        idx = rng.choice(N, int(.8 * N), replace=False); lb = once(vals[idx], k); both = (lb != -1) & (ref[idx] != -1)
        if both.sum() > 2: aris.append(adjusted_rand_score(ref[idx][both], lb[both]))
    rng = np.random.default_rng(SEED); Xk, lab = A["Xk"], A["lab"]; sets = [set(np.where(lab == c)[0]) for c in range(k)]; J = np.full((n_boot, k), np.nan)
    for b in range(n_boot):
        idx = rng.choice(len(Xk), len(Xk), replace=True); lb = KMeans(k, n_init=10, random_state=int(rng.integers(1_000_000))).fit(Xk[idx]).labels_
        first = {}
        for p, i in enumerate(idx): first.setdefault(int(i), int(lb[p]))
        bs = [set(i for i, l in first.items() if l == c) for c in range(k)]; present = set(first)
        for c in range(k):
            Ci = sets[c] & present
            if Ci: J[b, c] = max(len(Ci & B) / len(Ci | B) for B in bs if len(Ci | B) > 0)
    return dict(ari_med=float(np.median(aris)), ari_p10=float(np.percentile(aris, 10)), jac=np.nanmean(J, axis=0))

@st.cache_data(show_spinner=False)
def four_runs(sc_all, source):
    rows = []
    for name, mask in [("Real", (source == "REAL").values), ("Demo", np.ones(len(sc_all), bool))]:
        sub = sc_all[mask].reset_index(drop=True)
        for k in (2, 6):
            A, S = analyze(sub, k), stability(sub, k)
            rows.append({"Run": f"{name} K={k}", "Students": len(sub), "Silhouette": round(A["sil"], 3), "Calinski-Harabasz": round(A["ch"], 1), "Smallest group": int(A["prof"].n.min()),
                         "ARI median": round(S["ari_med"], 2), "Mean Jaccard": round(S["jac"].mean(), 2), "Groups stable (>=0.75)": f"{int((S['jac'] >= .75).sum())} of {k}", "Mixture agrees (ARI)": round(A["gmm_ari"], 2)})
    return pd.DataFrame(rows).set_index("Run").T.astype(str)

def verdict(j): return "highly stable" if j >= .85 else "stable" if j >= .75 else "pattern, not firm" if j >= .6 else "UNSTABLE"
def zf(row, mu, sd, f): return (row[f] - mu[f]) / sd[f]
def considerations(row, mu, sd, fz):
    t = []
    if zf(row, mu, sd, "ASE") <= -fz: t.append("Confidence-building through early, graded successes and specific feedback")
    if zf(row, mu, sd, "Conscientiousness") <= -fz: t.append("Planning, time-management and procrastination support")
    if zf(row, mu, sd, "Neuroticism") >= fz: t.append("Test-anxiety and stress-management resources")
    if zf(row, mu, sd, "Extraversion") <= -fz: t.append("Low-barrier ways to ask for help and take part (written or scheduled options)")
    return t or ["No group-specific need flagged; general evidence-based study support applies"]
def describe(row, mu, sd, fz=.5):
    hi = [s for f, s in zip(FEATURES, SHORT) if zf(row, mu, sd, f) >= fz]; lo = [s for f, s in zip(FEATURES, SHORT) if zf(row, mu, sd, f) <= -fz]
    return ("Higher: " + ", ".join(hi) if hi else "Near average") + (" | Lower: " + ", ".join(lo) if lo else "")
def style(fig, h=320, title=None):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#fff", height=h, margin=dict(l=8, r=8, t=30 if title else 8, b=8), title=dict(text=title, font=dict(size=13)) if title else None)
    fig.update_xaxes(gridcolor="rgba(255,255,255,.12)"); fig.update_yaxes(gridcolor="rgba(255,255,255,.12)"); return fig
def radar(vals, color, h=230):
    fig = go.Figure(go.Scatterpolar(r=list(vals) + [vals[0]], theta=SHORT + [SHORT[0]], fill="toself", line_color=color, fillcolor=color, opacity=.55))
    fig.update_layout(polar=dict(radialaxis=dict(range=[1, 5], tickvals=[2, 3, 4, 5], gridcolor="rgba(255,255,255,.25)"), bgcolor="rgba(0,0,0,0)"),
                      paper_bgcolor="rgba(0,0,0,0)", font_color="#fff", margin=dict(l=28, r=28, t=8, b=8), height=h, showlegend=False); return fig
def panel(title, sub=None):
    c = st.container(border=True); c.markdown(f'<div class="ptitle">{title}</div>' + (f'<div class="psub">{sub}</div>' if sub else ""), unsafe_allow_html=True); return c


# ------------------------------------------------------------------ decision tree helpers
@st.cache_data(show_spinner=False)
def fit_tree(scr, lab, depth):
    t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(2, int(.03 * len(lab))), random_state=SEED).fit(scr.values, lab); tr = t.tree_
    c = tr.value[:, 0, :]; c = c / c.sum(1, keepdims=True) * tr.n_node_samples[:, None]
    return dict(left=tr.children_left, right=tr.children_right, feat=tr.feature, thr=tr.threshold, n=tr.n_node_samples, counts=c, classes=t.classes_)
def tree_pos(T):
    pos, cnt = {}, [0]
    def walk(n, d):
        if T["left"][n] == -1: x = float(cnt[0]); cnt[0] += 1
        else: x = (walk(T["left"][n], d + 1) + walk(T["right"][n], d + 1)) / 2
        pos[n] = (x, -float(d)); return x
    walk(0, 0); return pos
def tree_path(T, vals):
    n, path = 0, [0]
    while T["left"][n] != -1:
        n = T["left"][n] if vals[T["feat"][n]] <= T["thr"][n] else T["right"][n]; path.append(n)
    return path
def tree_figure(T, names, path=None):
    pos = tree_pos(T); path = set(path or []); depth = int(-min(p[1] for p in pos.values())); nleaf = sum(1 for n in pos if T["left"][n] == -1)
    fs = 12 if nleaf <= 8 else 10; fig = go.Figure(); W, H = 0.46, 0.32
    for n, (x, y) in pos.items():
        if T["left"][n] == -1: continue
        for ch, lab in ((T["left"][n], "Yes"), (T["right"][n], "No")):
            x2, y2 = pos[ch]; fig.add_shape(type="line", x0=x, y0=y - H, x1=x2, y1=y2 + H, line=dict(color="#FFD8DC", width=2 if not (n in path and ch in path) else 4))
            fig.add_annotation(x=x + 0.4 * (x2 - x), y=y + 0.45 * (y2 - y), text=f"<b>{lab}</b>", showarrow=False, font=dict(size=fs, color="#FFD200" if lab == "Yes" else "#FF9A9A"), bgcolor="#5A0C1A")
    for n, (x, y) in pos.items():
        leaf = T["left"][n] == -1; cnts = T["counts"][n]; g = int(np.argmax(cnts)); pct = 100 * cnts[g] / cnts.sum()
        fill = COLORS[g % 8] if leaf else "#FFF3F3"
        fig.add_shape(type="rect", x0=x - W, x1=x + W, y0=y - H, y1=y + H, fillcolor=fill, line=dict(color="#FFD200" if n in path else "#3D0610", width=5 if n in path else 1.5))
        txt = (f"<b>{names[g]}</b><br>{int(round(cnts[g]))} of {int(T['n'][n])}<br>({pct:.0f}%)" if leaf else f"<b>{NICE.get(FEATURES[T['feat'][n]], FEATURES[T['feat'][n]]).capitalize()}</b><br>at or below {T['thr'][n]:.2f}?<br>n = {int(T['n'][n])}")
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, font=dict(size=fs, color="#1a0006"))
    fig.update_xaxes(visible=False, range=[-0.7, nleaf - 0.3]); fig.update_yaxes(visible=False, range=[-depth - 0.55, 0.55])
    return style(fig, 230 * (depth + 1))
def tree_rules(T, names):
    out = []
    def walk(n, conds):
        if T["left"][n] == -1:
            cnts = T["counts"][n]; g = int(np.argmax(cnts)); out.append({"Rule": " AND ".join(conds) if conds else "(all students)", "Group": names[g], "Students": int(T["n"][n]), "In that group": f"{100*cnts[g]/cnts.sum():.0f}%"})
        else:
            f = FEATURES[T["feat"][n]]; nm = NICE.get(f, f)
            walk(T["left"][n], conds + [f"{nm} is at or below {T['thr'][n]:.2f}"]); walk(T["right"][n], conds + [f"{nm} is above {T['thr'][n]:.2f}"])
    walk(0, []); return pd.DataFrame(out)

def build_reference(sc_all, meta_all):
    scr = sc_all[(meta_all.source == "REAL").values].reset_index(drop=True); A2 = analyze(scr, 2); S2 = stability(scr, 2)
    mu_, sd_ = A2["scr"].mean(), A2["scr"].std(ddof=0); order = np.argsort(A2["prof"]["ASE"].values); names = [None, None]; names[order[0]] = "Profile A"; names[order[1]] = "Profile B"
    d = np.linalg.norm(A2["Xk"][:, None, :] - A2["centers"][None], axis=2).min(1)
    ref = dict(built=str(dt.date.today()), data="real students only", n_students=int(len(scr)), n_grouped=int(len(A2["lab"])), k=2, features=FEATURES, scaler_mean=A2["scaler_mean"].tolist(),
               scaler_scale=A2["scaler_scale"].tolist(), centers=A2["centers"].tolist(), group_names=names, group_means=A2["prof"][FEATURES].values.tolist(), group_n=A2["prof"].n.astype(int).tolist(),
               group_stability=[float(x) for x in S2["jac"]], sample_mean=mu_.tolist(), sample_sd=sd_.tolist(), atypical_threshold=float(np.percentile(d, 95)), silhouette=float(A2["sil"]),
               considerations=[considerations(r, mu_, sd_, .5) for _, r in A2["prof"].iterrows()])
    return json.dumps(ref, indent=1)

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 🎓 Student Archetypes")
up = st.sidebar.file_uploader("Google Forms export (.xlsx)", type=["xlsx"])
path = os.environ.get("APP_XLSX") or next(iter(sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.xlsx")))), None)
if up is not None: data_bytes = up.getvalue()
elif path and os.path.exists(path): data_bytes = open(path, "rb").read()
else: st.info("Upload the Google Forms export (.xlsx) in the sidebar to begin."); st.stop()
try: sc_all, meta_all, keyed_all, n_rows = load_workbook(data_bytes)
except Exception as e: st.error(str(e)); st.stop()
has_demo = (meta_all.source == "SYNTHETIC").any()
mode = st.sidebar.radio("Data", ["Real students only"] + (["Real + synthetic demo"] if has_demo else []))
view = st.sidebar.radio("Solution", ["K = 2 (main, stable)", "K = 6 (exploratory)", "Custom K"])
K = 2 if view.startswith("K = 2") else 6 if view.startswith("K = 6") else st.sidebar.slider("K", 2, 8, 4)
fz = st.sidebar.slider("Flag a group at this many SD from the average", .3, 1.0, .5, .1) if st.sidebar.checkbox("Advanced settings") else .5
st.sidebar.caption("Aggregate results only. Contact fields are never used or shown.")
with st.sidebar.expander("Publish to the student questionnaire"):
    st.caption("Builds an aggregate-only file (group averages, no student rows) for the questionnaire page. Upload it to your GitHub repository as reference_model.json.")
    if st.button("Build reference model (real data, K = 2)"): st.session_state["ref_json"] = build_reference(sc_all, meta_all)
    if "ref_json" in st.session_state: st.download_button("Download reference_model.json", st.session_state["ref_json"], "reference_model.json", "application/json")
mask = (meta_all.source == "REAL").values if mode.startswith("Real students") else np.ones(len(meta_all), bool)
sc = sc_all[mask].reset_index(drop=True); meta = meta_all[mask].reset_index(drop=True); keyed = {k: v[mask].reset_index(drop=True) for k, v in keyed_all.items()}
is_demo = mode.startswith("Real +")
tag = '<span class="chip demo">REAL + SYNTHETIC DEMO</span>' if is_demo else '<span class="chip real">REAL DATA ONLY</span>'
with st.spinner("Running the pipeline..."):
    A = analyze(sc, K); ST = stability(sc, K)
mu, sd = A["scr"].mean(), A["scr"].std(ddof=0)
n_real = int((meta.source == "REAL").sum()); n_syn = int((meta.source == "SYNTHETIC").sum())
def gname(g):
    if K == 2:
        order = np.argsort(A["prof"]["ASE"].values); return f"C{g+1} · Profile {'A' if order[0] == g else 'B'}"
    return f"C{g+1}"

st.markdown(f"""<div class="hero"><div><div class="eyebrow">UP Mindanao · BS Data Science · Thesis implementation</div>
<div class="htitle">Student Archetypes Dashboard</div><div class="hsub">Hybrid unsupervised learning on personality (BFI-2-S) and academic self-efficacy (ASES)</div></div><div>{tag}</div></div>""", unsafe_allow_html=True)
if is_demo: st.markdown('<div class="banner">DEMO: synthetic rows are computer-generated with planted groups. They demonstrate the pipeline at a larger sample and are not survey results.</div>', unsafe_allow_html=True)

tab_dash, tab_tree, tab_diag, tab_adv, tab_how = st.tabs(["📊 Dashboard", "🌳 Decision tree", "🔬 Diagnostics", "🧭 Advising", "📘 How it works"])

# ================================================================== DASHBOARD
with tab_dash:
    stable_n = int((ST["jac"] >= .75).sum()); jm = ST["jac"].mean()
    kp = [(f"{len(sc)}", "", f"students ({n_real} real" + (f" + {n_syn} synthetic)" if n_syn else ")")), (f"{K}", "kg", "groups in this view"), (f"{A['sil']:.2f}", "ky", "Silhouette (0.25 = weak)"),
          (f"{ST['ari_med']:.2f}", "kg", "whole-solution stability (ARI)"), (f"{jm:.2f}", "kg" if jm >= .75 else "ky", f"mean group stability · {stable_n} of {K} reach 0.75"), (f"{A['n_noise']}", "", "unusual students flagged and kept")]
    for col, (n, cls, lab) in zip(st.columns(6), kp): col.markdown(f'<div class="kpi"><div class="kn {cls}">{n}</div><div class="kl">{lab}</div></div>', unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns([1.15, 1])
    for p in [panel("Student map", f"Each dot is a student; close dots have similar scores · K = {K} {'(main)' if K == 2 else ''}")]:
        P, full = A["P"], A["full"]; fig = go.Figure()
        for g in range(K):
            m = full == g; fig.add_trace(go.Scatter(x=P[m, 0], y=P[m, 1], mode="markers", name=gname(g), marker=dict(size=9, color=COLORS[g % 8], line=dict(width=1, color="#fff")), hoverinfo="name"))
        m = full == -1
        if m.any(): fig.add_trace(go.Scatter(x=P[m, 0], y=P[m, 1], mode="markers", name="flagged (kept)", marker=dict(size=11, symbol="x", color="#fff"), hoverinfo="name"))
        fig.update_layout(xaxis_title=A["ax_x"], yaxis_title=A["ax_y"], legend=dict(orientation="h", y=-0.22), xaxis_title_font_size=10, yaxis_title_font_size=10)
        p.plotly_chart(style(fig, 380), width="stretch")
        p.markdown('<div class="take">Overlap in the middle is expected: the data look like a gradient with a two-part split, and the map flattens six scores into two directions.</div>', unsafe_allow_html=True)
    for p in [panel("Group profiles", "Numbers are 1-5 averages; colour shows distance from the whole sample")]:
        hm = A["prof"][FEATURES]; z = (hm - mu) / sd
        fig = go.Figure(go.Heatmap(z=z.values, x=SHORT, y=[f"{gname(i)} (n={int(n)})" for i, n in enumerate(A["prof"].n)], text=hm.round(2).values, texttemplate="%{text}", colorscale="RdBu_r", zmid=0, zmin=-2, zmax=2, showscale=False))
        p.plotly_chart(style(fig.update_layout(yaxis_autorange="reversed"), 380), width="stretch")
        p.markdown('<div class="take">Red = above the sample average, blue = below. Read each row as a pattern, not a type of person.</div>', unsafe_allow_html=True)
    c3, c4 = st.columns([1, 1.15])
    for p in [panel("Stability by group", "Do the same students stay together when the sample changes? (Jaccard, 200 bootstraps)")]:
        fig = go.Figure(go.Bar(x=[gname(i) for i in range(K)], y=ST["jac"], marker_color=COLORS[:K], text=[f"{j:.2f}" for j in ST["jac"]], textposition="outside"))
        for y, nm in [(.85, "0.85 highly stable"), (.75, "0.75 stable"), (.60, "0.60 pattern, not firm")]: fig.add_hline(y=y, line_dash="dot", line_color="#fff", annotation_text=nm, annotation_position="top left", annotation_font_size=10)
        p.plotly_chart(style(fig.update_layout(yaxis_range=[0, 1.05]), 330), width="stretch")
        p.markdown(f'<div class="take">{stable_n} of {K} groups reach 0.75. Whole-solution ARI median {ST["ari_med"]:.2f} (10th percentile {ST["ari_p10"]:.2f}).</div>', unsafe_allow_html=True)
    for p in [panel("What defines the groups", f"Eta-squared and Random Forest (held-out balanced accuracy {A['rf_acc']:.2f})")]:
        e = A["eta"][::-1]; ri = A["rf_imp"].set_index("f").reindex(e.index)
        fig = go.Figure([go.Bar(y=[NICE.get(f, f) for f in e.index], x=e.values, orientation="h", name="Eta-squared", marker_color="#FF3350"),
                         go.Bar(y=[NICE.get(f, f) for f in e.index], x=ri.imp.values, orientation="h", name="Forest importance", marker_color="#6EC1FF", error_x=dict(type="data", array=ri.sd.values))])
        p.plotly_chart(style(fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.2)), 330), width="stretch")
        p.markdown('<div class="take">High accuracy is expected because the groups were built from these same scores; use it to see which scores matter, not as proof the groups are real. Correlated scores share credit.</div>', unsafe_allow_html=True)
    st.markdown("### Group cards")
    per_row = 2 if K <= 2 else 3 if K <= 6 else 4
    for r0 in range(0, K, per_row):
        for g, col in zip(range(r0, min(K, r0 + per_row)), st.columns(per_row)):
            row = A["prof"].iloc[g]
            with col.container(border=True):
                st.markdown(f"**{gname(g)}** · n = {int(row.n)} ({100*row.n/len(A['lab']):.0f}%)"); st.caption(describe(row, mu, sd))
                st.plotly_chart(radar(row[FEATURES].values, COLORS[g % 8]), width="stretch", key=f"rd{g}")
                j = ST["jac"][g]; st.markdown(f"Stability **{j:.2f}** · {verdict(j)}")
                for t in considerations(row, mu, sd, fz): st.markdown(f"- {t}")
    st.caption("Considerations are discussion prompts for review by OSA and guidance staff, tied to published evidence. They are not diagnoses or risk labels.")
    st.download_button("Download group profiles (aggregate CSV)", A["prof"].round(3).rename(index=lambda i: f"C{i+1}").to_csv().encode(), "group_profiles.csv", "text/csv")

# ================================================================== DECISION TREE
with tab_tree:
    st.markdown("### Decision tree: a 20-questions rule for the groups")
    st.markdown("Start at the top box and answer each question about a student's scores. **Yes** goes left, **No** goes right. You end in a coloured box that names the group and shows how many of the students in that branch belong to it.")
    cdep = st.columns([1, 3])[0]; depth = cdep.slider("Questions in a row (tree depth)", 2, 3, 3)
    T = fit_tree(A["scr"], A["lab"], depth); path = None
    with st.expander("Trace one student through the tree (move the sliders)"):
        cols = st.columns(6); tv = [cols[i].slider(NICE.get(f, f).capitalize(), 1.0, 5.0, float(round(mu[f], 1)), .1, key=f"tp{i}") for i, f in enumerate(FEATURES)]
        path = tree_path(T, tv); leaf = path[-1]; st.success(f"This student ends in a **{gname(int(np.argmax(T['counts'][leaf])))}** branch ({int(T['n'][leaf])} students in the branch).")
    st.plotly_chart(tree_figure(T, [gname(i) for i in range(K)], path), width="stretch", config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "decision_tree"}})
    st.caption("Use the camera icon at the top right of the chart to download it as a high-resolution picture for your slides.")
    rules = tree_rules(T, [gname(i) for i in range(K)]); fit_acc = sum(int(np.max(T["counts"][n])) for n in range(len(T["left"])) if T["left"][n] == -1) / len(A["lab"])
    st.markdown("#### The same tree in plain English"); st.dataframe(rules, hide_index=True, width="stretch")
    st.markdown(f'<div class="take">The tree describes {100*fit_acc:.0f}% of these students correctly. It is a readable summary of the groups, not a test of whether the groups are real, because the groups were built from the same scores. Thresholds are on the original 1 to 5 scale.</div>', unsafe_allow_html=True)

# ================================================================== DIAGNOSTICS
with tab_diag:
    m = st.columns(5)
    for col, lab, v in zip(m, ["Silhouette", "Calinski-Harabasz", "Davies-Bouldin", "Mixture agrees (ARI)", "Random Forest accuracy"], [f"{A['sil']:.3f}", f"{A['ch']:.1f}", f"{A['db']:.2f}", f"{A['gmm_ari']:.2f}", f"{A['rf_acc']:.2f}"]): col.metric(lab, v)
    with st.spinner("Comparing K = 2 to 8..."): swp, gmm = sweep(sc)
    a, b, c = st.columns(3)
    for col, y, ttl in [(a, "Silhouette", "Silhouette (higher is better)"), (b, "Calinski_Harabasz", "Calinski-Harabasz (higher is better)"), (c, "Davies_Bouldin", "Davies-Bouldin (lower is better)")]:
        col.plotly_chart(style(go.Figure(go.Scatter(x=swp.K, y=swp[y], mode="lines+markers", line_color="#FF6070")), 260, ttl), width="stretch")
    d1, d2 = st.columns(2)
    d1.plotly_chart(style(go.Figure([go.Scatter(x=gmm.K, y=gmm.BIC, name="BIC", mode="lines+markers"), go.Scatter(x=gmm.K, y=gmm.AIC, name="AIC", mode="lines+markers")]), 280, f"Mixture model: BIC prefers K = {int(gmm.loc[gmm.BIC.idxmin(), 'K'])}"), width="stretch")
    kd = A["kd"]; fig = go.Figure(go.Scatter(y=kd, mode="lines", line_color="#FF6070")); fig.add_hline(y=A["eps"], line_dash="dash", line_color="#fff", annotation_text=f"epsilon = {A['eps']:.2f}")
    d2.plotly_chart(style(fig, 280, "DBSCAN k-distance plot (knee = radius)"), width="stretch")
    if is_demo: st.caption("In demo data the mixture BIC at high K can behave oddly (discrete data, many components). Do not present it as a finding.")
    e1, e2 = st.columns(2)
    corr = sc.corr(method="spearman").round(2)
    e1.plotly_chart(style(go.Figure(go.Heatmap(z=corr.values, x=SHORT, y=SHORT, text=corr.values, texttemplate="%{text}", colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1)).update_layout(yaxis_autorange="reversed"), 360, "Spearman correlations"), width="stretch")
    def alpha(d):
        k_ = d.shape[1]; return k_ / (k_ - 1) * (1 - d.var(ddof=1).sum() / d.sum(axis=1).var(ddof=1))
    e2.markdown("**Reliability (Cronbach's alpha)**"); e2.dataframe(pd.DataFrame({"Scale": FEATURES, "Items": [keyed[f].shape[1] for f in FEATURES], "Alpha": [round(alpha(keyed[f]), 2) for f in FEATURES]}), hide_index=True, width="stretch")
    e2.caption("The decision tree has its own tab.")
    st.markdown("#### Four runs at a glance")
    if has_demo:
        if st.button("Compute the four-run comparison (real and demo, K = 2 and 6)"):
            with st.spinner("This takes about a minute..."): st.session_state["four"] = four_runs(sc_all, meta_all.source)
        if "four" in st.session_state: st.dataframe(st.session_state["four"], width="stretch")
    else: st.caption("Add the synthetic demo rows to the workbook to compare real and demo runs.")
    pc = meta.program.value_counts().sort_values()
    st.plotly_chart(style(go.Figure(go.Bar(x=pc.values, y=pc.index, orientation="h", marker_color="#FF3350")), 380, f"Sample by program ({'real + synthetic' if is_demo else 'real'} students)"), width="stretch")

# ================================================================== ADVISING
with tab_adv:
    st.markdown("### Group-level advising considerations")
    adv = pd.DataFrame({"Group": [gname(i) for i in range(K)], "n": A["prof"].n.values, "Pattern": [describe(r, mu, sd) for _, r in A["prof"].iterrows()], "Stability": ST["jac"].round(2),
                        "Considerations (optional, group-level)": ["; ".join(considerations(r, mu, sd, fz)) for _, r in A["prof"].iterrows()]})
    st.dataframe(adv, hide_index=True, width="stretch")
    st.caption("Discussion prompts tied to published evidence (planning and effort regulation, self-efficacy, test anxiety). Use only groups that are stable; groups below 0.75 are candidate patterns.")
    st.markdown("### Prototype: one student, one advising conversation")
    st.warning("Prototype for discussion under the study's ethics and data protection approvals. Voluntary, counselor-led, scores before group, never a diagnosis or risk label. Refer students in distress to guidance counseling.")
    if st.button("Load made-up example answers"):
        r = np.random.default_rng(7); st.session_state["bfi"] = ", ".join(map(str, r.integers(2, 5, 30))); st.session_state["ases"] = ", ".join(map(str, r.integers(2, 5, 20)))
    bfi_txt = st.text_area("30 personality answers (1 to 5, questionnaire order, comma separated)", key="bfi"); ases_txt = st.text_area("20 self-efficacy answers (1 to 5, comma separated)", key="ases")
    if bfi_txt and ases_txt:
        try:
            b = [int(x) for x in bfi_txt.replace("\n", ",").split(",") if x.strip()]; a = [int(x) for x in ases_txt.replace("\n", ",").split(",") if x.strip()]
            assert len(b) == 30 and len(a) == 20 and all(1 <= x <= 5 for x in b + a)
            vals = {t: np.mean([6 - b[q - 1] if q in rev else b[q - 1] for q in qs]) for t, (qs, rev) in BFI_KEY.items()}; vals["ASE"] = np.mean(a)
            s_ = pd.Series(vals)[FEATURES]; zz = (s_.values - A["scaler_mean"]) / A["scaler_scale"]
            dist = np.linalg.norm(A["centers"] - zz, axis=1); order = np.argsort(dist); margin = (dist[order[1]] - dist[order[0]]) / dist[order[1]]
            atyp = np.min(np.linalg.norm(A["Xk"] - zz, axis=1)) > A["eps"]
            st.dataframe(pd.DataFrame({"Score (1-5)": s_.round(2), "Compared with sample": ["higher" if q >= .5 else "lower" if q <= -.5 else "about average" for q in zz]}))
            if atyp: st.info("This profile is unusual compared with the sample. Please use the individual scores, not a group label.")
            else:
                g = int(order[0]); st.success(f"Closest pattern: {gname(g)} ({'fits fairly clearly' if margin >= .15 else 'sits between two patterns'}). Typical of this group: {describe(A['prof'].iloc[g], mu, sd)}")
            st.caption("The clarity cut-off (0.15) is a placeholder, not validated. This is a conversation starter, not a diagnosis or prediction.")
        except Exception: st.error("Please enter exactly 30 and 20 whole numbers between 1 and 5.")

# ================================================================== HOW IT WORKS
with tab_how:
    st.markdown("### How the numbers are made")
    st.markdown("""**1. Scoring.** Flip the 15 reversed personality items (6 minus the answer), then average each scale: 6 items per trait, 20 for self-efficacy. Example: conscientiousness answers 2, 1, 4, 4, 5, 2 on items 3, 8, 13, 18, 23, 28 become 4, 5, 4, 4, 5, 4 after flipping items 3, 8 and 28, so the score is 26 / 6 = 4.33.

**2. Standardize** each score to a z-score so all six features count equally in distance-based clustering. Groups are always described on the original 1 to 5 scale.

**3. DBSCAN** flags students far from everyone else. They are kept and flagged, never deleted.

**4. K-Means** forms the groups, compared with Silhouette (primary), Calinski-Harabasz and Davies-Bouldin. A **mixture model** gives a second opinion.

**5. Stability.** ARI scores the whole solution over 100 random 80% subsamples; Jaccard scores each group over 200 bootstraps (0.85 highly stable, 0.75 stable, 0.60 pattern but not firm, below 0.60 unstable).

**6. Explanation.** Eta-squared, a Random Forest check and a shallow decision tree show which scores define the groups.""")
    st.markdown("### Limits")
    st.markdown("Weak separation (Silhouette about 0.25), one campus, self-report, no grade or dropout data, Openness and Agreeableness only moderately reliable, and K = 6 groups are not yet stable on the real students. The synthetic demo rows have planted groups: they show the pipeline, not findings.")
    st.caption(f"Loaded {n_rows} rows; {len(sc_all)} complete and consented (or synthetic). Contact fields are not used or displayed.")
