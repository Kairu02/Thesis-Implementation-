import streamlit as st
st.set_page_config(page_title="Student Archetypes", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")
pg = st.navigation([st.Page("questionnaire.py", title="Take the questionnaire", icon="📝", default=True),
                    st.Page("dashboard.py", title="Researcher dashboard", icon="📊")])
pg.run()
