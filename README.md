# 📊 Telecom Customer Churn Analytics & Retention Platform

> From churn prediction to retention action: an end-to-end telecom analytics project combining customer analytics, SQL data warehousing, machine learning, revenue-at-risk estimation, and retention recommendations.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![SQL](https://img.shields.io/badge/SQL-SQLite-003B57)
![ML](https://img.shields.io/badge/ML-scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![Analytics](https://img.shields.io/badge/Analytics-Customer%20360-green)

**Interactive Dashboard:** Run locally using `app.py`  
**Main Analysis:** `Telecom_Customer_Churn_Analytics_Capstone_Enhanced.ipynb`

---

## 1. Overview

Telecommunication companies face significant challenges retaining customers in competitive markets. Understanding customer churn, identifying the factors associated with customer attrition, and prioritizing retention interventions can help protect recurring revenue.

This project develops an end-to-end Telecom Customer Churn Analytics Platform that transforms customer data into actionable business insights.

The project follows the complete analytics workflow:

1. **Understand:** Analyze customer characteristics, subscription behavior, billing patterns and churn.
2. **Engineer:** Clean the dataset and construct a customer-centric analytical warehouse.
3. **Explore:** Identify churn patterns, customer segments and revenue exposure.
4. **Predict:** Implement machine learning models to estimate customer churn probability.
5. **Prioritize:** Classify customers into risk tiers and recommend retention interventions.
6. **Evaluate:** Estimate potential revenue savings and intervention costs through scenario simulation.
7. **Communicate:** Present findings through an interactive Streamlit dashboard and executive KPI reporting.

The ultimate objective is to move beyond predicting churn and support data-driven customer retention decisions.

## 2. Business Problem

Telecom providers lose recurring revenue when customers discontinue their subscriptions.

The central business question is:

> Which active customers are most likely to churn, what available customer attributes are associated with their risk, and which retention interventions should the business prioritize?

The project addresses this through:

- Customer churn analysis.
- Customer segmentation and value estimation.
- Churn prediction and feature importance.
- Customer-level risk scoring.
- Revenue-at-risk estimation.
- Rule-based retention recommendations.
- Retention cost and potential revenue-saving simulations.

## 3. Dataset

**Dataset:** IBM Telco Customer Churn Dataset

File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains 7,043 customer records and includes:

- Customer demographics.
- Customer tenure.
- Contract and subscription information.
- Internet and phone services.
- Optional service subscriptions.
- Monthly and total charges.
- Billing and payment methods.
- Customer churn status.

### Data Limitations

The source dataset does not contain complaint counts, actual network usage, overdue-payment history or historical plan changes.

The project explicitly identifies these missing data elements rather than generating artificial values.

Payment method is treated as a payment-method characteristic, not evidence of delinquency. Service and add-on indicators are used as available service/support proxies.

## 4. Methodology

### 4.1 Data Acquisition and Preparation

- Load the original telecom customer dataset.
- Inspect data types and missing values.
- Convert `TotalCharges` into a numerical format.
- Handle blank `TotalCharges` entries using monthly charges and tenure.
- Create a binary churn indicator.
- Engineer additional customer service and payment features.
- Prepare the cleaned dataset for SQL analytics and machine learning.

### 4.2 Data Warehouse and SQL Analytics

A SQLite-based analytical warehouse is created using a star-schema-style structure.

| Table | Description |
|---|---|
| `dim_customer` | Customer demographics, tenure and churn information |
| `dim_plan` | Contract, internet, phone and subscription details |
| `fact_billing` | Monthly charges, total charges and payment information |
| `fact_usage_support` | Available service and add-on indicators |
| `vw_customer_360` | Integrated customer-level analytical view |

The `vw_customer_360` view combines information from the warehouse to support customer analytics, segmentation and predictive modelling.

### 4.3 Exploratory Data Analysis

The project explores:

- Overall customer churn rate.
- Monthly Average Revenue Per User (ARPU).
- Historical churned Monthly Recurring Revenue (MRR).
- Historical churned Annual Recurring Revenue (ARR).
- Churn by contract type.
- Churn by internet service.
- Churn by payment method.
- Churn by technical support availability.
- High-value versus standard customer behavior.
- Customer lifetime value estimates.

High-value customers are identified using the 75th percentile of monthly charges.

### 4.4 Machine Learning Implementation

Three classification models are implemented and evaluated:

1. Logistic Regression.
2. Random Forest Classifier.
3. Gradient Boosting Classifier.

The modelling workflow includes:

- Numerical and categorical preprocessing.
- Feature transformation.
- Stratified train/test splitting.
- Model training and comparison.
- ROC-AUC evaluation.
- Accuracy, precision, recall and F1-score.
- Confusion matrix and classification reports.
- Feature importance analysis.

The best-performing model is selected based on the notebook's evaluation results and refitted for customer-level scoring.

### 4.5 Customer Risk Scoring

Currently active customers are scored using predicted churn probabilities.

Four risk categories are established:

| Risk Tier | Churn Probability |
|---|---|
| Low Risk | Below 20% |
| Medium Risk | 20%–39.99% |
| High Risk | 40%–64.99% |
| Critical Risk | 65% and above |

The model also estimates prospective annual revenue at risk using customer monthly charges and churn probability.

### 4.6 Retention Recommendation Model

A rule-based intervention framework recommends actions according to customer characteristics and risk.

Examples include:

- Loyalty contract upgrades for high-value month-to-month customers.
- Technical support and online security bundles.
- Automatic payment enrollment incentives.
- New customer onboarding interventions.
- Targeted loyalty rebates.

The framework estimates:

- Number of customers targeted.
- Average churn probability.
- Assumed retention success rate.
- Total intervention cost.
- Projected annual revenue saved.
- Estimated revenue-to-cost multiple.

**Important:** Retention success percentages and intervention costs are scenario assumptions, not measured campaign outcomes.

### 4.7 Financial Analysis

The project distinguishes between:

- Historical churned revenue.
- Prospective revenue at risk among active customers.
- Estimated customer contribution value.
- Projected revenue potentially saved through retention interventions.

CLV is estimated using a simplified contribution-value proxy based on monthly charges and an assumed gross margin. It is not a probabilistic BG/NBD or Gamma-Gamma model.

Financial projections should be validated using company finance data and controlled retention experiments.

### 4.8 Dashboard and Visualization

The notebook generates a six-panel retention dashboard covering:

1. Churn rate by contract and customer-value segment.
2. Churn rate by payment method.
3. Internet service and technical support patterns.
4. Top machine learning churn drivers.
5. ROC curve comparison.
6. Prospective annual revenue at risk by risk tier.

An interactive Streamlit application provides additional exploration through filters, risk categories, customer drivers, retention action queues and downloadable outputs.

## 5. Project Deliverables

| Deliverable | File |
|---|---|
| Enhanced Python Notebook | `Telecom_Customer_Churn_Analytics_Capstone_Enhanced.ipynb` |
| Original Notebook | `run1/Telecom_Customer_Churn_Analytics_Capstone-v2.ipynb` |
| Source Dataset | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| SQLite Data Warehouse | `telecom_dw.db` |
| Interactive Dashboard | `app.py` |
| Dashboard Visualization | `retention_dashboard.png` |
| High-Risk Retention Action List | `high_risk_retention_action_list.csv` |
| Python Dependencies | `requirements.txt` |
| Deployment Instructions | `README_Streamlit_Deployment.md` |

## 6. Repository Structure

```text
crp_proj/
│
├── app.py
├── README.md
├── README_Streamlit_Deployment.md
├── requirements.txt
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── Telecom_Customer_Churn_Analytics_Capstone_Enhanced.ipynb
│
├── telecom_dw.db
├── retention_dashboard.png
├── high_risk_retention_action_list.csv
│
└── run1/
    ├── Telecom_Customer_Churn_Analytics_Capstone-v2.ipynb
    ├── telecom_dw.db
    ├── retention_dashboard.png
    └── high_risk_retention_action_list.csv
```

## 7. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | pandas, NumPy |
| Database | SQLite |
| SQL Analytics | SQL |
| Machine Learning | scikit-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Interactive Dashboard | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## 8. Key Business KPIs and Results

The notebook calculates the following metrics:

| KPI | Description |
|---|---|
| Total Customer Base | Number of customers analyzed |
| Observed Churn Rate | Historical proportion of churned customers |
| ARPU | Average monthly customer charges |
| Historical Churned MRR | Monthly charges associated with churned customers |
| Historical Churned ARR | Annualized historical churned MRR |
| Average CLV Estimate | Simplified customer contribution-value estimate |
| High-Value Customer Churn Rate | Churn rate among high-value customers |
| Best Performing ML Model | Selected classifier |
| Holdout ROC-AUC | Predictive ranking performance |
| Precision, Recall and F1 | Classification performance |
| Critical and High-Risk Customers | Customers requiring priority attention |
| Prospective Revenue at Risk | Probability-weighted annual revenue exposure |
| Projected Annual Revenue Saved | Scenario-based potential revenue savings |
| Intervention Cost | Estimated retention campaign expenditure |

Actual numerical results are generated by executing the enhanced notebook. No placeholder results are presented as measured outcomes.

## 9. How to Run the Project

### Install Dependencies

Python 3.11 is recommended.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the Jupyter Notebook

1. Open `Telecom_Customer_Churn_Analytics_Capstone_Enhanced.ipynb`.
2. Select the Python environment containing the required packages.
3. Ensure the Telco CSV is located beside the notebook or inside a `data/` directory.
4. Execute all cells sequentially.

Generated outputs include:

- `telecom_dw.db`
- `retention_dashboard.png`
- `high_risk_retention_action_list.csv`

### Run the Streamlit Application

Execute:

```bash
python -m streamlit run app.py
```

The application will launch locally, normally at:

```text
http://localhost:8501
```

Upload the Telco dataset through the application sidebar and explore the interactive dashboard.

Refer to `README_Streamlit_Deployment.md` for additional deployment instructions.

## 10. Business Recommendations and Future Roadmap

Based on the analytical framework, the following actions are recommended:

1. Prioritize high-value customers with elevated churn probabilities.
2. Review month-to-month customers for appropriate loyalty incentives.
3. Improve onboarding and early-tenure engagement.
4. Evaluate technical support and security bundles for eligible customers.
5. Encourage convenient payment methods where appropriate.
6. Monitor revenue exposure by customer risk tier.
7. Run controlled retention experiments to measure actual intervention effectiveness.

### Future Enhancements

- Integrate customer complaint and support-ticket history.
- Incorporate actual network and service usage.
- Integrate overdue-payment and historical plan-change information.
- Introduce time-based model validation and probability calibration.
- Improve CLV estimation using richer historical transaction data.
- Measure incremental retention uplift through A/B testing.
- Extend reporting with Power BI if required.
- Develop automated retention monitoring and reporting.

---

**Project Objective:** Transform telecom customer data into predictive churn intelligence, customer-level retention priorities and financially informed business recommendations.

*Financial projections and retention outcomes are estimates based on stated assumptions and should be validated before operational implementation.*
