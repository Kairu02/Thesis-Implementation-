# Student Archetypes Dashboard (Streamlit)

Runs the thesis pipeline live on the Google Forms export: scoring, DBSCAN screen, K-Means, mixture-model check, stability (ARI and Jaccard),
explanation (eta-squared, Random Forest, decision tree), group-level advising considerations and a counselor-mediated scoring prototype.
Every view is tagged REAL or DEMO (synthetic rows are labelled and shown with a banner).

## 1. Run it on your computer (recommended for the presentation)
1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH" on Windows).
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Your browser opens at http://localhost:8501. Upload `Responses_REAL111_plus_SYNTHETIC_DEMO.xlsx` in the sidebar
   (or put the .xlsx in this folder and it loads automatically).

## 2. Put it online (Streamlit Community Cloud)
1. Create a free GitHub account and a **private** repository. Upload `app.py`, `requirements.txt` and `.streamlit/config.toml`.
   Do NOT upload the .xlsx (the included `.gitignore` blocks it).
2. Go to https://share.streamlit.io, sign in with GitHub, choose New app, pick the repository, branch `main` and main file `app.py`, then Deploy.
3. In the app's Settings > Secrets add: `APP_PASSWORD = "choose-a-password"`. The app then asks for that password before showing anything.
4. In the app's sharing settings, restrict who can view it, if the option is offered for your account.
5. Open the app link and upload the workbook in the sidebar each time.

**Privacy:** the uploaded file is processed on the hosting service's servers. Check your data protection approval first. If in doubt, run it locally.

## Views
- Dashboard: KPI tiles, live student map, group profiles, stability by group, what defines the groups, group cards.
- Diagnostics: K = 2 to 8 comparison, mixture model, DBSCAN k-distance, correlations, reliability, decision-tree rules, four-run comparison (button), sample by program.
- Advising: considerations table and the one-student prototype (voluntary, counselor-led, scores first, never a diagnosis).
- How it works: scoring and limits.

## Notes
- Groups are numbered C1, C2, ... in K-Means order, matching your notebook figures; for K = 2 the lower self-efficacy group is shown as Profile A.
- Bootstrap-based numbers can shift by about 0.01 to 0.02 across software versions.
