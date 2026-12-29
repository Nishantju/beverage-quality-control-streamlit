# Beverage Quality Control - Streamlit Edition

This is a separate Streamlit interface added alongside the original Flask application. The original `app.py`, templates, CSS, datasets, and trained model artifacts are retained.

## Database strategy (Option C)

- **Local development:** if `DATABASE_URL` is not set, the app creates/uses SQLite at `data/prediction_history.db`.
- **Deployment / existing records:** if `DATABASE_URL` is set in `.env` or the hosting environment, the app connects to that PostgreSQL database and uses the existing `prediction_history` table.
- Keep `.env` private. Never commit credentials or `.streamlit/secrets.toml`.

To use the existing PostgreSQL history, copy the `DATABASE_URL` value from your private local Flask `.env` into the new project's private `.env`. Do not share that value in chat or commit it to GitHub. If the original database is unavailable locally, SQLite works without any configuration.

## Install and run (Windows PowerShell)

```powershell
# From the project folder. Use a fresh environment for the Streamlit edition.
py -3.11 -m venv .venv-streamlit
.\.venv-streamlit\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

The trained artifacts were serialized with scikit-learn 1.9.1, so the Streamlit requirements pin that version to avoid pickle compatibility warnings or behavior changes.

## Notes

- Run the Streamlit app with `streamlit run streamlit_app.py`.
- The Flask entry point remains `python app.py` and has not been replaced.
- The Streamlit UI retains the original green palette, gradient background, logo, rounded white panels, navigation labels, and three-model prediction presentation.
- Inference reuses the existing Logistic Regression, SVM, Gaussian Naive Bayes models, scalers, and label encoders. No model retraining is performed.
- Banana and milk categorical selections intentionally follow the numeric option-index values submitted by the original Flask form. Orange categorical inputs use the saved encoders, matching the Flask implementation.
- The archive supplied for this migration contained a `.env` file. It was intentionally excluded from this output for security; create your own local `.env` if PostgreSQL is needed.

