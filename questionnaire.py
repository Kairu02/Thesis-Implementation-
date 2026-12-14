"""Public student questionnaire: BFI-2-S (30 items) + Academic Self-Efficacy Scale (20 items). Shows results on screen; saving is optional and off unless configured."""
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from common import *

inject_css(); ref = load_reference(); SAVE = sheets_ready()
mid = st.columns([1, 4, 1])[1]
with mid:
    st.markdown('<div class="hero"><div><div class="eyebrow">UP Mindanao · Thesis study</div><div class="htitle">Study Habits and Personality Questionnaire</div>'
                '<div class="hsub">50 short statements · about 10 minutes · no name or email asked</div></div></div>', unsafe_allow_html=True)

    def show_result(res):
        s = pd.Series(res["scores"], index=FEATURES); st.markdown("### Your results")
        st.caption("Scores are on a 1 to 5 scale and are compared with the students who took this questionnaire in the research sample, not with national norms.")
        if ref:
            mu = pd.Series(ref["sample_mean"], index=FEATURES); sd = pd.Series(ref["sample_sd"], index=FEATURES)
            c1, c2 = st.columns([1, 1])
            c1.plotly_chart(radar_compare(s.values, mu.values), width="stretch")
            tab = pd.DataFrame({"Your score": s.round(2), "Sample average": mu.round(2), "Compared with sample": ["higher" if zf(s, mu, sd, f) >= .5 else "lower" if zf(s, mu, sd, f) <= -.5 else "about average" for f in FEATURES]})
            tab.index = [LABEL[f] for f in FEATURES]; c2.dataframe(tab, width="stretch")
            z = (s.values - np.array(ref["scaler_mean"])) / np.array(ref["scaler_scale"]); d = np.linalg.norm(np.array(ref["centers"]) - z, axis=1); o = np.argsort(d)
            margin = (d[o[1]] - d[o[0]]) / d[o[1]]
            if d[o[0]] > ref["atypical_threshold"]:
                st.info("Your pattern of scores is unusual compared with the research sample, so no group label is shown. Your individual scores above are the best guide.")
            else:
                g = int(o[0]); gm = pd.Series(ref["group_means"][g], index=FEATURES)
                st.success(f"Your answers are closest to **{ref['group_names'][g]}** ({'a fairly clear fit' if margin >= .15 else 'sits between two patterns'}).")
                st.write(words(gm, mu, sd)); st.caption("This is a pattern in group averages, not a label for you. Self-efficacy in particular can grow with experience, feedback and support.")
                st.markdown("**Ideas that may be worth discussing with a counselor or adviser** (group-level ideas, not advice about you personally):")
                for t in ref["considerations"][g]: st.markdown(f"- {t}")
        else:
            st.warning("The reference model is not installed on this site yet, so only your scores are shown.")
            st.dataframe(pd.DataFrame({"Your score": s.round(2)}).rename(index=LABEL), width="stretch")
        st.markdown('<div class="take">This is not a diagnosis, a test of ability or a prediction. If you are feeling overwhelmed or distressed, please reach out to the university guidance and counseling services [add the office name and contact details here].</div>', unsafe_allow_html=True)
        if res.get("saved") is True: st.success("Thank you. Your anonymous answers were submitted to the study.")
        elif res.get("saved") is False: st.error("Your answers could not be submitted to the study just now. Your results are still shown above.")
        else: st.caption("Nothing was saved. Your answers stay on your screen only.")

    if "result" in st.session_state:
        show_result(st.session_state["result"])
        if st.button("Take the questionnaire again"):
            for i in range(1, 31): st.session_state.pop(f"b{i}", None)
            for i in range(1, 21): st.session_state.pop(f"s{i}", None)
            del st.session_state["result"]; st.rerun()
        st.stop()

    with st.expander("Read this first", expanded=True): st.markdown(CONSENT_TEXT)
    SCALE5 = '<div class="scale"><b>1</b> Disagree strongly &nbsp;·&nbsp; <b>2</b> Disagree a little &nbsp;·&nbsp; <b>3</b> Neutral, no opinion &nbsp;·&nbsp; <b>4</b> Agree a little &nbsp;·&nbsp; <b>5</b> Agree strongly</div>'
    with st.form("q"):
        st.markdown("#### About you")
        a1, a2, a3 = st.columns(3)
        prog = a1.selectbox("Degree program", PROGRAMS, index=None, placeholder="Choose"); sex = a2.selectbox("Sex", SEX, index=None, placeholder="Choose"); year = a3.selectbox("Year level", YEARS, index=None, placeholder="Choose")
        st.markdown("#### Part 1 · The Big Five Inventory-2 Short Form (BFI-2-S)")
        st.markdown("Here are a number of characteristics that may or may not apply to you. Choose the number that shows how much you agree or disagree with each statement. **I am someone who...**")
        st.markdown(SCALE5, unsafe_allow_html=True)
        for i, t in enumerate(BFI_ITEMS, 1): st.radio(f"{i}. {t}", [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"b{i}")
        st.markdown("#### Part 2 · Academic Self-Efficacy Scale")
        st.markdown("Here are a number of statements that may or may not apply to your academic habits. Choose the number that shows how much you agree or disagree.")
        st.markdown('<div class="scale"><b>1</b> Strongly disagree &nbsp;·&nbsp; <b>2</b> Disagree &nbsp;·&nbsp; <b>3</b> Neutral &nbsp;·&nbsp; <b>4</b> Agree &nbsp;·&nbsp; <b>5</b> Strongly agree</div>', unsafe_allow_html=True)
        for i, t in enumerate(ASES_ITEMS, 1): st.radio(f"{i}. {t}", [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"s{i}")
        consent = share = False
        if SAVE:
            st.markdown("#### Participation"); consent = st.checkbox(CONSENT_LABEL)
        else: share = False
        go_ = st.form_submit_button("Submit and see my results", type="primary")
    if go_:
        b = [st.session_state.get(f"b{i}") for i in range(1, 31)]; a = [st.session_state.get(f"s{i}") for i in range(1, 21)]
        miss = [f"Part 1 item {i+1}" for i, v in enumerate(b) if v is None] + [f"Part 2 item {i+1}" for i, v in enumerate(a) if v is None]
        if None in (prog, sex, year): miss = ["the three 'About you' choices"] + miss
        if SAVE and not consent: st.error("Please tick the agreement box to take part.")
        elif miss: st.error("Please answer everything before submitting. Still missing: " + ", ".join(miss[:8]) + ("..." if len(miss) > 8 else ""))
        else:
            scores = score_answers(b, a); saved = None
            if SAVE:
                try: save_response(sex, prog, year, b, a); saved = True
                except Exception: saved = False
            st.session_state["result"] = {"scores": scores.tolist(), "saved": saved}; st.rerun()
