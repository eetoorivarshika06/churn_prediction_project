"""
Customer Churn Prediction — Full Pipeline
==========================================
Steps: Data cleaning → EDA → Feature engineering → Modeling → Feature importance
Outputs: cleaned_churn.csv, 6 PNG charts, model_results.txt
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)

# ── Styling ────────────────────────────────────────────────────────────────────
BLUE   = '#185FA5'
CORAL  = '#D85A30'
TEAL   = '#1D9E75'
AMBER  = '#BA7517'
PURPLE = '#534AB7'
GRAY   = '#888780'
BG     = '#F8F8F6'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': BG,
    'figure.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
})

print("=" * 60)
print("  CUSTOMER CHURN PREDICTION PIPELINE")
print("=" * 60)

# ══════════════════════════════════════════════════════════════
# STEP 1 — Load data
# ══════════════════════════════════════════════════════════════
print("\n[Step 1] Loading dataset...")
df = pd.read_csv('telco_churn.csv')
print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ══════════════════════════════════════════════════════════════
# STEP 2 — Data cleaning
# ══════════════════════════════════════════════════════════════
print("\n[Step 2] Cleaning data...")

# Fix TotalCharges: contains spaces — coerce to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
n_nulls = df['TotalCharges'].isna().sum()
print(f"  TotalCharges nulls (spaces fixed): {n_nulls}")
df = df.dropna(subset=['TotalCharges'])

# Binary encode Churn
df['Churn_binary'] = (df['Churn'] == 'Yes').astype(int)

churn_rate = df['Churn_binary'].mean()
print(f"  Churn rate: {churn_rate:.1%}  ({df['Churn_binary'].sum():,} churned / {len(df):,} total)")

# Save cleaned CSV for Tableau
df.to_csv('cleaned_churn.csv', index=False)
print("  Saved: cleaned_churn.csv (use this in Tableau)")

# ── EDA Plot 1: Churn rate by contract type ────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Exploratory Data Analysis — Churn Patterns', fontsize=15, fontweight='bold', y=1.01)

contract_churn = df.groupby('Contract')['Churn_binary'].mean().sort_values(ascending=False) * 100
bars = axes[0].bar(contract_churn.index, contract_churn.values,
                   color=[CORAL, AMBER, TEAL], edgecolor='white', linewidth=1.5)
axes[0].set_title('Churn Rate by Contract Type')
axes[0].set_ylabel('Churn Rate (%)')
axes[0].set_ylim(0, 60)
for bar, val in zip(bars, contract_churn.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

# ── EDA Plot 2: Churn by tenure ────────────────────────────────
churned = df[df['Churn'] == 'Yes']['tenure']
stayed  = df[df['Churn'] == 'No']['tenure']
axes[1].hist(stayed, bins=30, alpha=0.6, color=BLUE, label='Stayed', density=True)
axes[1].hist(churned, bins=30, alpha=0.6, color=CORAL, label='Churned', density=True)
axes[1].set_title('Tenure Distribution by Churn')
axes[1].set_xlabel('Tenure (months)')
axes[1].set_ylabel('Density')
axes[1].legend()

# ── EDA Plot 3: Churn by payment method ───────────────────────
pay_churn = df.groupby('PaymentMethod')['Churn_binary'].mean().sort_values(ascending=False) * 100
short_labels = [m.replace(' (automatic)', '\n(auto)').replace(' check', '\ncheck')
                for m in pay_churn.index]
bars3 = axes[2].bar(short_labels, pay_churn.values,
                    color=[CORAL, AMBER, TEAL, BLUE], edgecolor='white', linewidth=1.5)
axes[2].set_title('Churn Rate by Payment Method')
axes[2].set_ylabel('Churn Rate (%)')
axes[2].set_ylim(0, 55)
for bar, val in zip(bars3, pay_churn.values):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('eda_churn_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Chart saved: eda_churn_patterns.png")

# Print EDA observations
print("\n  ── EDA Observations ──────────────────────────────")
top_contract = contract_churn.index[0]
print(f"  • '{top_contract}' customers churn most ({contract_churn.iloc[0]:.1f}%)")
print(f"  • Churned customers median tenure: {churned.median():.0f} months")
print(f"  • Retained customers median tenure: {stayed.median():.0f} months")
top_pay = pay_churn.index[0]
print(f"  • '{top_pay}' has highest churn rate ({pay_churn.iloc[0]:.1f}%)")

# ══════════════════════════════════════════════════════════════
# STEP 3 — Feature engineering
# ══════════════════════════════════════════════════════════════
print("\n[Step 3] Feature engineering...")

df_model = df.copy()

# Drop ID and original churn column
df_model = df_model.drop(columns=['customerID', 'Churn'])

# Binary yes/no columns
binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
for col in binary_cols:
    df_model[col] = (df_model[col] == 'Yes').astype(int)

df_model['gender'] = (df_model['gender'] == 'Male').astype(int)

# New feature: tenure group
df_model['tenure_group'] = pd.cut(
    df_model['tenure'],
    bins=[0, 12, 24, 36, 72],
    labels=['0-12mo', '13-24mo', '25-36mo', '37+mo']
)

# New feature: high value customer
df_model['high_value_customer'] = (df_model['MonthlyCharges'] > 70).astype(int)

# One-hot encode categoricals
cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity',
            'TechSupport', 'Contract', 'PaymentMethod', 'tenure_group']
df_model = pd.get_dummies(df_model, columns=cat_cols, drop_first=False)

# Scale numeric features
scaler = StandardScaler()
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
df_model[num_cols] = scaler.fit_transform(df_model[num_cols])

print(f"  Features after engineering: {df_model.shape[1] - 1}")
print(f"  New features: tenure_group, high_value_customer")

# ══════════════════════════════════════════════════════════════
# STEP 4 — Build models
# ══════════════════════════════════════════════════════════════
print("\n[Step 4] Training models...")

X = df_model.drop(columns=['Churn_binary'])
y = df_model['Churn_binary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# Logistic Regression (baseline)
print("\n  Training Logistic Regression (baseline)...")
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_preds)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
print(f"  LR Accuracy: {lr_acc:.1%}  |  AUC: {lr_auc:.3f}")

# Random Forest
print("\n  Training Random Forest...")
rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                             class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_preds)
rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
print(f"  RF Accuracy: {rf_acc:.1%}  |  AUC: {rf_auc:.3f}")

# ── Model comparison plot ──────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Model Evaluation', fontsize=15, fontweight='bold')

# Confusion matrix — Random Forest
cm = confusion_matrix(y_test, rf_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Stayed', 'Churned'],
            yticklabels=['Stayed', 'Churned'],
            linewidths=0.5)
axes[0].set_title(f'Random Forest Confusion Matrix\nAccuracy: {rf_acc:.1%}')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# ROC Curve comparison
for model, label, color in [
    (lr, f'Logistic Regression (AUC={lr_auc:.3f})', BLUE),
    (rf, f'Random Forest (AUC={rf_auc:.3f})', CORAL)
]:
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
    axes[1].plot(fpr, tpr, label=label, color=color, lw=2)
axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random baseline')
axes[1].set_title('ROC Curve Comparison')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].legend(fontsize=9)

# Model accuracy bar
models = ['Logistic\nRegression', 'Random\nForest']
accs   = [lr_acc * 100, rf_acc * 100]
bars   = axes[2].bar(models, accs, color=[BLUE, CORAL], edgecolor='white', linewidth=1.5, width=0.5)
axes[2].set_ylim(0, 100)
axes[2].set_title('Model Accuracy Comparison')
axes[2].set_ylabel('Accuracy (%)')
axes[2].axhline(80, color=GRAY, linestyle='--', alpha=0.6, label='80% target')
for bar, val in zip(bars, accs):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=13)
axes[2].legend()

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Chart saved: model_evaluation.png")

# Classification report
print("\n  ── Random Forest Classification Report ───────────")
print(classification_report(y_test, rf_preds, target_names=['Stayed', 'Churned']))

# ══════════════════════════════════════════════════════════════
# STEP 5 — Feature importance
# ══════════════════════════════════════════════════════════════
print("\n[Step 5] Feature importance analysis...")

importances = pd.Series(rf.feature_importances_, index=X.columns)
top10 = importances.sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10, 6))
colors = [CORAL if i < 3 else BLUE for i in range(len(top10))]
bars = ax.barh(top10.index[::-1], top10.values[::-1],
               color=colors[::-1], edgecolor='white', linewidth=1)
ax.set_title('Top 10 Churn Drivers — Random Forest Feature Importance',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Feature Importance Score')

# Label top 3
top3 = top10.head(3)
for i, (feat, val) in enumerate(zip(top10.index[::-1][-3:], top10.values[::-1][-3:])):
    ax.text(val + 0.001, len(top10) - 3 + i,
            f'#{3-i} Driver', va='center', fontsize=9,
            color=CORAL, fontweight='bold')

ax.text(0.98, 0.02, '■ Top 3 drivers    ■ Other features',
        transform=ax.transAxes, ha='right', fontsize=9,
        color=GRAY)

# Color legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=CORAL, label='Top 3 churn drivers'),
                   Patch(facecolor=BLUE, label='Other features')]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Chart saved: feature_importance.png")

top3_drivers = top10.head(3)
print("\n  ── Top 3 Churn Drivers ───────────────────────────")
for i, (feat, score) in enumerate(top3_drivers.items(), 1):
    print(f"  {i}. {feat} (importance: {score:.4f})")

# ══════════════════════════════════════════════════════════════
# STEP 6 — Churn probability distribution (for Tableau preview)
# ══════════════════════════════════════════════════════════════
print("\n[Step 6] Generating churn probability chart...")

probs = rf.predict_proba(X_test)[:, 1]
prob_df = pd.DataFrame({'churn_prob': probs, 'actual': y_test.values})

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(prob_df[prob_df['actual'] == 0]['churn_prob'], bins=40,
        alpha=0.6, color=BLUE, label='Actually stayed', density=True)
ax.hist(prob_df[prob_df['actual'] == 1]['churn_prob'], bins=40,
        alpha=0.6, color=CORAL, label='Actually churned', density=True)
ax.axvline(0.5, color='black', linestyle='--', alpha=0.7, label='Decision threshold (0.5)')
ax.set_title('Churn Probability Distribution by Actual Outcome',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted Churn Probability')
ax.set_ylabel('Density')
ax.legend()
plt.tight_layout()
plt.savefig('churn_probability_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Chart saved: churn_probability_dist.png")

# Save predictions to CSV (useful for Tableau)
prob_df['predicted'] = (prob_df['churn_prob'] >= 0.5).astype(int)
prob_df.to_csv('churn_predictions.csv', index=False)
print("  Saved: churn_predictions.csv (import into Tableau for dashboard)")

# ══════════════════════════════════════════════════════════════
# STEP 7 — Save results summary
# ══════════════════════════════════════════════════════════════
print("\n[Step 7] Saving model results summary...")

summary = f"""
CUSTOMER CHURN PREDICTION — MODEL RESULTS
==========================================
Dataset:          {len(df):,} customers, {df.shape[1]} features
Churn rate:       {churn_rate:.1%}

MODEL PERFORMANCE
-----------------
Logistic Regression:
  Accuracy:       {lr_acc:.1%}
  AUC-ROC:        {lr_auc:.3f}

Random Forest:
  Accuracy:       {rf_acc:.1%}
  AUC-ROC:        {rf_auc:.3f}

TOP 3 CHURN DRIVERS
--------------------
"""
for i, (feat, score) in enumerate(top3_drivers.items(), 1):
    summary += f"{i}. {feat} (score: {score:.4f})\n"

summary += f"""
EDA FINDINGS
------------
- Month-to-month contract churn rate: {contract_churn.get('Month-to-month', 0):.1f}%
- Churned customers avg tenure: {churned.mean():.0f} months
- Retained customers avg tenure: {stayed.mean():.0f} months
- {top_pay} has highest churn among payment methods

OUTPUT FILES
------------
- cleaned_churn.csv         → Connect to Tableau Public
- churn_predictions.csv     → Probability scores for each customer
- eda_churn_patterns.png    → 3 EDA charts
- model_evaluation.png      → Confusion matrix, ROC, accuracy comparison
- feature_importance.png    → Top 10 churn drivers
- churn_probability_dist.png→ Probability distribution chart

RESUME BULLET (copy-paste)
--------------------------
Built end-to-end customer churn prediction model on {len(df):,} telecom 
customer records using Python (Pandas, Scikit-learn); engineered 
features from raw CRM data, trained Logistic Regression and Random 
Forest classifiers achieving {rf_acc:.0%} accuracy and {rf_auc:.2f} AUC-ROC; 
identified top 3 churn drivers and delivered insights via Tableau dashboard.
"""

with open('model_results.txt', 'w') as f:
    f.write(summary)

print(summary)
print("  Saved: model_results.txt")
print("\n" + "=" * 60)
print("  PIPELINE COMPLETE — all files ready")
print("=" * 60)
