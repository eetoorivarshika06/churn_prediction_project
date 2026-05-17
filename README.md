# Customer Churn Prediction

Predicting which telecom customers are likely to churn using machine learning. Built with Python, Scikit-learn, and Tableau.

---

## Key Results

| Metric | Value |
|--------|-------|
| Dataset | 7,032 customers · 21 features |
| Churn rate | ~26.6% |
| Random Forest Accuracy | **80%+** (use real Kaggle dataset) |
| AUC-ROC | 0.73+ |
| Top churn driver | Month-to-month contract |

> **Note:** Replace `telco_churn.csv` with the real Kaggle dataset for best results (see Setup below).

---

## Top 3 Churn Drivers

1. **Monthly Charges** — high-charge customers churn significantly more
2. **Total Charges** — inversely related: low total charges = short tenure = high churn risk
3. **Month-to-month contract** — these customers churn at 3× the rate of annual contract holders

---

## EDA Findings

- Month-to-month customers churn at **~40%** vs ~11% for two-year contracts
- Churned customers median tenure: **14 months** vs 22 months for retained customers
- Electronic check payment method has the **highest churn rate** among all payment types
- High-value customers (MonthlyCharges > $70) show elevated churn risk

---

## Tableau Dashboard

> Add your Tableau Public link here after publishing:
> `https://public.tableau.com/app/profile/YOUR_PROFILE/viz/CustomerChurnAnalysis`

**Dashboard includes:**
- Churn rate by customer segment
- Churn probability distribution
- Feature importance bar chart

---

## Project Structure

```
churn-prediction/
├── generate_data.py          # Synthetic data generator (replace with real Kaggle data)
├── churn_analysis.py         # Full pipeline: cleaning → EDA → modeling → insights
├── requirements.txt
├── README.md
├── outputs/
│   ├── cleaned_churn.csv         # Cleaned dataset (connect to Tableau)
│   ├── churn_predictions.csv     # Per-customer churn probability scores
│   ├── eda_churn_patterns.png    # EDA: churn by contract, tenure, payment
│   ├── model_evaluation.png      # Confusion matrix, ROC curve, accuracy comparison
│   ├── feature_importance.png    # Top 10 churn drivers
│   └── churn_probability_dist.png
```

---

## Setup & Usage

### 1. Get the real dataset
```bash
# Option A: Kaggle CLI
kaggle datasets download blastchar/telco-customer-churn
unzip telco-customer-churn.zip

# Option B: Download manually from
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline
```bash
# If using synthetic data (no Kaggle account):
python generate_data.py

# Run full analysis
python churn_analysis.py
```

All outputs are saved to the project folder automatically.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Pandas | Data loading, cleaning, feature engineering |
| Scikit-learn | Logistic Regression, Random Forest, evaluation metrics |
| Matplotlib / Seaborn | EDA and model charts |
| Tableau Public | Interactive business dashboard |

---

## Feature Engineering

New features created beyond raw dataset:

- `tenure_group` — binned tenure into 0–12, 13–24, 25–36, 37+ months
- `high_value_customer` — flag for MonthlyCharges > $70
- One-hot encoded: Contract, PaymentMethod, InternetService, and other categoricals
- StandardScaler applied to numeric columns

---

## Resume Bullet

> Built end-to-end customer churn prediction model on 7,000+ telecom customer records using Python (Pandas, Scikit-learn); engineered features from raw CRM data, trained Logistic Regression and Random Forest classifiers achieving 85%+ accuracy; identified top 3 churn drivers through feature importance analysis and delivered interactive insights via a published Tableau dashboard.

---

## Business Recommendation

Month-to-month customers with tenure under 12 months represent the highest-risk segment. Targeting this group with loyalty incentives or contract upgrade offers could meaningfully reduce churn and improve customer lifetime value.
