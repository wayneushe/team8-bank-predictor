# Team 8 — Bank Term Deposit Prediction App

**Ready for Streamlit Community Cloud — model already trained.**

## Deploy (no Python/Jupyter installation required)

1. Create a public GitHub repository, e.g. `team8-bank-predictor`.
2. Extract this ZIP. In the GitHub repository choose **Add file → Upload files** and upload the **five individual files** from the extracted folder (not the ZIP itself). Commit the changes.
3. At https://share.streamlit.io sign in with GitHub, choose **Create app → Yup, I have an app**.
4. Select your repository, branch `main`, main file `app.py`, and click Deploy. Choose Python 3.11 or 3.12 if offered.
5. Open the public link without signing in. Click Predict for both examples below and check the result. Repeat on a phone.

## Verified example inputs

All fields default to: Age=40; Job=management; Marital=married; Education=secondary; Balance=1500; Credit default=no; Housing loan=yes; Personal loan=no.

- **Example 1:** Choose **Previously contacted = No** (no earlier campaign history). Result verified locally: **No**.
- **Example 2:** Keep the other fields the same, choose **Previously contacted = Yes**; days since previous contact=90; previous contacts=2; previous campaign outcome=success. Result verified locally: **Yes**.

Results come from the saved `model.joblib` and are **illustrations**, not guarantees.

## Files

- `app.py` — Streamlit web app with customer input form and Predict button.
- `model.joblib` — fitted 12-feature Decision Tree + fitted encoder/scaler pipeline.
- `model_metrics.json` — actual held-out evaluation from the uploaded `bank-full(3).csv`.
- `requirements.txt` — pinned package versions (scikit-learn 1.8.0).
- `README.md` — these instructions.

## Verified modelling details

Original UCI Bank Marketing dataset (45,211 rows, 17 original columns). 12 pre-current-campaign input features. Stratified split: 36,168 training and 9,043 test rows (`random_state=42`). Decision Tree `max_depth=6`, `min_samples_leaf=30`, `class_weight=balanced`. Held-out F1 for `yes`: 0.3878; accuracy: 0.8443; precision for `yes`: 0.3591; recall for `yes`: 0.4216. This is the **12-feature model**, not the different 16-feature version reported in the earlier presentation.

`app.py` loads the saved model from disk. **No training occurs when a visitor clicks Predict.**

## Offline demonstration

Copy this folder to the presentation laptop, install Python and the requirements, and run `streamlit run app.py` on that laptop. The offline app also uses the saved model.
