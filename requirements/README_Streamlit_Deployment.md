# Telecom Customer Churn Analytics — Notebook + Streamlit

## Project files
- `Telecom_Customer_Churn_Analytics_Enhanced.ipynb` — updated analysis, warehouse, KPIs, ML evaluation, retention recommendations and dashboard export.
- `app.py` — interactive Streamlit dashboard.
- `requirements.txt` — Python dependencies.
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — **you must obtain and place this dataset in the project folder** (not included in this package).

## 1. Set up on Windows / VS Code
Open PowerShell in the project folder and run:

```powershell
py --version
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

If `py` is not recognized, install Python from https://www.python.org/downloads/ and tick **Add python.exe to PATH** during setup. Restart VS Code after installation.

## 2. Run the notebook
1. Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` beside the notebook (or inside a `data` subfolder).
2. In VS Code, open the `.ipynb` file and select the Python kernel where you installed requirements.
3. Choose **Run All**.
4. Outputs include `telecom_dw.db`, `retention_dashboard.png`, and `high_risk_retention_action_list.csv`.

## 3. Run the Streamlit dashboard locally
From the project folder:

```powershell
py -m streamlit run app.py
```

A browser tab opens (normally at `http://localhost:8501`). Upload the Telco CSV using the sidebar. Choose the model and gross-margin assumption. Explore filters, risk tiers, drivers and the action queue; download the filtered CSV. The app can also build and download a SQLite warehouse.

## 4. Deploy online with Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and optionally this README.
2. Do **not** commit private customer data. For this public academic dataset, it is still better to use the app's upload control rather than hard-code the file.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, choose the repository, branch, and `app.py` as the main file.
5. Deploy. Open the app URL and upload the CSV in the sidebar.

For a private dataset, use an approved private deployment and access controls; Streamlit Community Cloud apps should not be treated as a secure enterprise data environment.

## Data and KPI caveats
The source Telco CSV has no complaint counts, raw usage records, historical plan changes, or overdue-payment events. The project explicitly identifies those gaps instead of generating fictional values. Electronic-check payment is not evidence of delinquency. The CLV gross margin and retention-success percentages are scenario assumptions; validate with finance data and controlled retention experiments before presenting as actual outcomes.
