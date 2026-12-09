# Predicting Online Pharmacy Order Demand Using Random Forest

## Run it
```bash
pip install -r requirements.txt
python train_model.py --data path/to/pharmacy.csv      # full run (GridSearchCV, 5-fold)
streamlit run app.py                                   # dashboard
```
Use `--quick` first to check everything runs (tiny grid). On an 8 GB laptop the full
grid can take a long time, so tuning uses the most recent 60,000 training rows by
default (`--tune-sample 0` to use all rows). The final model is always trained on the
full 80% training set.

## Dashboard look (pharmacy theme)
The colours are set in two places. `.streamlit/config.toml` sets the theme (teal buttons, radio buttons
and tags). `app.py` holds the header, cards and chart styling. Keep the `.streamlit` folder next to
`app.py`. It starts with a dot, so Windows Explorer may hide it; VS Code shows it.

## Uploading your own dataset in the dashboard
1. Run `streamlit run app.py`.
2. In the sidebar, under **Data source**, choose **Upload my own dataset** and upload a CSV.
3. Required columns: `name`, `dosage_form`, `addeddate` (e.g. 4/7/2024), `time_` (e.g. 2:52PM), `type`.
   Optional: `Invoice`, and `Sales_Sheet` (real units sold). The sidebar has a CSV template to download.
4. The dashboard cleans the file the same way as training, runs the saved Random Forest on it, and
   fills every tab. With `Sales_Sheet` it also shows MAE, RMSE, R2 and MAPE on your file.
   Use **Download predictions (CSV)** to save the results.

Notes: the model is NOT retrained on uploaded data. Products the model never saw in training get less
reliable predictions (the dashboard shows the percentage). Rows dated inside the training period
(before the test start date) make accuracy look better than it really is.

## Outputs (`artifacts/`)
| File | Use in thesis |
|---|---|
| `metrics.json` | Table 4.x: baseline vs tuned MAE, RMSE, R², MAPE; best parameters |
| `feature_importance.csv`, `fig_feature_importance.png` | RO1 answer, MDI vs permutation |
| `fig_actual_vs_predicted_daily.png` | Results discussion |
| `rf_model.joblib` | Loaded by the dashboard |

## Proposal to code
| Proposal | Code |
|---|---|
| 3.2.2 Missing values, duplicates | `load_and_clean()` |
| 3.2.3 Encoding, feature extraction (Table 3.3) | `load_and_clean()`, `encode_and_split()` |
| 3.2.4 Chronological 80/20 split | `encode_and_split()` |
| 3.4.2 Baseline, GridSearchCV, final model, joblib | `main()` |
| 3.6.1 MAE, RMSE, R², MAPE | `evaluate()` |
| 3.6.2 MDI and permutation importance | `main()` |
| 3.3.3, 3.5 Dashboard | `app.py` |
| Upload feature (cleaning of uploaded files) | `data_utils.py` |
