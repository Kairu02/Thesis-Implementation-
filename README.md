# Student Archetypes: questionnaire + researcher dashboard (Streamlit)

Two pages:
- **Take the questionnaire** (public landing page): BFI-2-S (30 items) and the Academic Self-Efficacy Scale (20 items), answered on the site. Students see their six scores compared with the research sample, the closest pattern (Profile A or B) and group-level ideas to discuss with a counselor. By default **nothing is saved**.
- **Researcher dashboard**: upload the Google Forms export (or the workbook with synthetic demo rows) and explore the clustering, stability, student map, decision tree (large, readable, with a plain-English rule table), diagnostics and advising prototype. Aggregate results only.

## Files
`app.py` (router) · `questionnaire.py` · `dashboard.py` · `common.py` · `reference_model.json` (aggregate-only group averages built from the real data) · `requirements.txt` · `.streamlit/config.toml` · `secrets_template.toml` (not used by the app, only a template).

## Update the live site after uploading to GitHub
1. Open your repository on github.com. Click **Add file > Upload files**, drag in the new/changed files (keep `.streamlit/config.toml` in its folder), then **Commit changes**.
2. Streamlit Community Cloud redeploys automatically within a minute or two. If it does not, open the app's **Manage app** menu and choose **Reboot**.
3. To edit one file, open it on GitHub, click the pencil icon, edit and commit.

## Things you MUST edit before sharing the questionnaire
- `common.py`: replace `CONSENT_TEXT` with the consent and data-privacy text approved by your ethics board and data protection officer; edit `YEARS` to match your form; check `PROGRAMS`.
- `questionnaire.py`: replace the guidance and counseling contact placeholder.
- Confirm the BFI-2 permission/licence terms for reproducing its items on a website (the authors publish terms for non-commercial research use).
- Your approval covers your current collection method. Check with your ethics board before collecting responses through the website.

## Optional: save submissions to a Google Sheet (not tested here)
1. Create a Google Sheet. In Google Cloud, create a project, enable the Google Sheets API, create a **service account** and download its JSON key.
2. Share the sheet with the service account's email as Editor.
3. In the app's Settings > Secrets paste the values using `secrets_template.toml` as a guide.
4. Reboot the app. When secrets are present, the form asks for an agreement tick and saves each submission as one anonymous row (no name or email) in the same column layout as your Google Forms export, so you can download the sheet as .xlsx and load it straight into the dashboard.

## Refresh the reference model
Dashboard sidebar > **Publish to the student questionnaire** > Build reference model > download `reference_model.json` and upload it to GitHub. It contains only group averages and centres, no student rows.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Privacy
Never commit the research workbook to GitHub (`.gitignore` blocks .xlsx and .csv). The questionnaire page does not read it. Set `APP_PASSWORD` in Secrets to lock the dashboard page.
