"""
Generates a synthetic Telco Customer Churn dataset matching the structure
of the real Kaggle dataset (blastchar/telco-customer-churn).
Run this once to create telco_churn.csv, then run churn_analysis.py.

For the real dataset: kaggle datasets download blastchar/telco-customer-churn
"""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 7043

tenure = np.random.exponential(scale=30, size=n).clip(1, 72).astype(int)
contract = np.random.choice(
    ['Month-to-month', 'One year', 'Two year'],
    size=n, p=[0.55, 0.24, 0.21]
)
monthly_charges = np.where(
    contract == 'Month-to-month',
    np.random.normal(65, 20, n),
    np.where(contract == 'One year',
             np.random.normal(55, 15, n),
             np.random.normal(45, 12, n))
).clip(18, 120)

total_charges = (tenure * monthly_charges + np.random.normal(0, 50, n)).clip(0)
total_charges_str = total_charges.astype(str)
# Inject spaces like the real dataset
space_idx = np.random.choice(n, size=11, replace=False)
total_charges_str[space_idx] = ' '

payment = np.random.choice(
    ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
    size=n, p=[0.34, 0.23, 0.22, 0.21]
)
internet = np.random.choice(
    ['DSL', 'Fiber optic', 'No'],
    size=n, p=[0.34, 0.44, 0.22]
)
gender = np.random.choice(['Male', 'Female'], size=n)
senior = np.random.choice([0, 1], size=n, p=[0.84, 0.16])
partner = np.random.choice(['Yes', 'No'], size=n, p=[0.48, 0.52])
dependents = np.random.choice(['Yes', 'No'], size=n, p=[0.30, 0.70])
phone = np.random.choice(['Yes', 'No'], size=n, p=[0.90, 0.10])
multiple_lines = np.where(phone == 'No', 'No phone service',
                          np.random.choice(['Yes', 'No'], size=n, p=[0.53, 0.47]))
online_security = np.where(internet == 'No', 'No internet service',
                            np.random.choice(['Yes', 'No'], size=n, p=[0.29, 0.71]))
tech_support = np.where(internet == 'No', 'No internet service',
                         np.random.choice(['Yes', 'No'], size=n, p=[0.29, 0.71]))
paperless = np.random.choice(['Yes', 'No'], size=n, p=[0.59, 0.41])

# Churn logic: month-to-month + short tenure + high charges + electronic check
churn_prob = (
    0.05
    + 0.25 * (contract == 'Month-to-month')
    + 0.10 * (payment == 'Electronic check')
    + 0.15 * (tenure < 12)
    + 0.08 * (monthly_charges > 70)
    - 0.10 * (contract == 'Two year')
    - 0.05 * (tenure > 36)
).clip(0.01, 0.95)

churn = np.where(np.random.rand(n) < churn_prob, 'Yes', 'No')

df = pd.DataFrame({
    'customerID': [f'{np.random.randint(1000,9999)}-{"".join(np.random.choice(list("ABCDEFGHIJKLMNOP"), 5))}' for _ in range(n)],
    'gender': gender,
    'SeniorCitizen': senior,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone,
    'MultipleLines': multiple_lines,
    'InternetService': internet,
    'OnlineSecurity': online_security,
    'TechSupport': tech_support,
    'Contract': contract,
    'PaperlessBilling': paperless,
    'PaymentMethod': payment,
    'MonthlyCharges': monthly_charges.round(2),
    'TotalCharges': total_charges_str,
    'Churn': churn
})

df.to_csv('telco_churn.csv', index=False)
print(f"Dataset saved: {len(df)} rows, {len(df.columns)} columns")
print(f"Churn rate: {(df['Churn']=='Yes').mean():.1%}")
