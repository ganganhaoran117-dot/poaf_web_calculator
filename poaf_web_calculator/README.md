# Valve Surgery POAF Risk Calculator

This Streamlit application provides an interpretable web calculator for predicting new-onset postoperative atrial fibrillation after valve surgery.

The app uses the exported final model bundle from the current project:

- Final algorithm: XGB
- Target: `New_Onset_AF`
- Final selected variables: `GFR`, `COPD`, `CPB_Time_min`, `SII`, `Age`, `Acute_Heart_Failure`, `Intraoperative_Transfusion`, `LAD`, `PT_Activity_Percent`, `MVR`
- Model-derived threshold: 27.33%
- Probability calibration: single-variable logistic regression calibration on model scores

## Local Run

```bash
cd poaf_web_calculator
pip install -r requirements.txt
streamlit run app.py
```

If `models/best_model.pkl` is missing, run:

```bash
cd poaf_web_calculator
python export_model_for_web.py
```

## Streamlit Community Cloud Deployment

1. Upload the `poaf_web_calculator` folder to a GitHub repository.
2. Open Streamlit Community Cloud.
3. Choose the GitHub repository.
4. Set the main file path to `app.py`.
5. Click **Deploy**.
6. After deployment completes, copy the public app URL from Streamlit Cloud.

If the model file is too large for normal GitHub upload, use Git LFS:

```bash
git lfs track "models/*.pkl"
git lfs track "models/*.joblib"
```

## Hugging Face Spaces Deployment

1. Create a new Hugging Face Space.
2. Choose **Streamlit** as the SDK.
3. Upload `app.py`, `requirements.txt`, `.streamlit`, `utils`, `assets`, and `models`.
4. Wait for the build to complete.
5. Copy the public Space URL.

## Render Deployment

Use the files in `deployment/render_guide.md`. The start command is:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## Privacy and Intended Use

This tool is intended for research use only and should not replace clinical judgement. Do not enter identifiable patient information into public deployments. The web app does not display the original training dataset.
