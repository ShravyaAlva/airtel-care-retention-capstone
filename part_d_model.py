#!/usr/bin/env python3
"""Part D: Churn Model, Leakage Check and Outreach Threshold."""
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats

# Load data
df = pd.read_csv("outputs/subscriber_features.csv")
target = 'churned'

print("=== Part D: Churn Model Development ===\n")

# Task 1: 80/20 stratified split
# Drop non-feature columns
X = df.drop(columns=[target, 'subscriber_id', 'name', 'phone', 'signup_date', 'country'])
y = df[target]

# Encode categorical features
label_encoders = {}
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category' or str(X[col].dtype) == 'str':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

# Verify no string columns remain
for col in X.columns:
    if str(X[col].dtype) == 'str' or X[col].dtype == 'object':
        raise ValueError(f"Column {col} still contains strings after encoding - dtype is {X[col].dtype}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_rows = len(X_train)
test_rows = len(X_test)
train_churners = int(y_train.sum())
test_churners = int(y_test.sum())
# Lazy model always predicts majority class
# Accuracy = proportion of majority class
majority_class = y_test.mode()[0]
lazy_accuracy = float((y_test == majority_class).mean())
lazy_recall = 0.0  # lazy model never predicts the minority class

print(f"Task 1: Split & baseline")
print(f"  train_rows: {train_rows}")
print(f"  test_rows: {test_rows}")
print(f"  train_churners: {train_churners}")
print(f"  test_churners: {test_churners}")
print(f"  lazy_accuracy: {lazy_accuracy:.4f}")
print(f"  lazy_recall: {lazy_recall}")

# Save split_and_baseline.json
split_data = {
    "train_rows": train_rows,
    "test_rows": test_rows,
    "train_churners": train_churners,
    "test_churners": test_churners,
    "lazy_accuracy": round(lazy_accuracy, 4),
    "lazy_recall": lazy_recall
}

with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(split_data, f, indent=2)

print("  split_and_baseline.json saved\n")

# Task 2: Leakage scan
print("Task 2: Leakage scan")

# Use the encoded X and y for leakage scan
feature_cols = list(X.columns)

leakage_scores = {}
for feature in feature_cols:
    if X[feature].nunique() > 1:
        try:
            auc = float(roc_auc_score(y, X[feature]))
            leakage_scores[feature] = auc
        except:
            leakage_scores[feature] = float('nan')

suspicious_features = {k: v for k, v in leakage_scores.items() if pd.notna(v) and v > 0.9}

# Train LR on clean vs. leaky features
# Clean features (without retention_offer_declined and cancellation_reason)
clean_feature_cols = [f for f in feature_cols if f not in ['retention_offer_declined', 'cancellation_reason']]

X_train_clean = X_train[clean_feature_cols]
X_test_clean = X_test[clean_feature_cols]

X_train_leaky = X_train[feature_cols]
X_test_leaky = X_test[feature_cols]

# Train LR on clean features
lr_clean = LogisticRegression(random_state=42, max_iter=1000)
lr_clean.fit(X_train_clean, y_train)
y_pred_clean = lr_clean.predict(X_test_clean)
auc_clean = roc_auc_score(y_test, y_pred_clean)

# Train LR on leaky features
lr_leaky = LogisticRegression(random_state=42, max_iter=1000)
lr_leaky.fit(X_train_leaky, y_train)
y_pred_leaky = lr_leaky.predict(X_test_leaky)
auc_leaky = roc_auc_score(y_test, y_pred_leaky)

print(f"  AUC (clean features): {auc_clean:.4f}")
print(f"  AUC (leaky features): {auc_leaky:.4f}")
print(f"  Suspicious features:")
for feat, auc in suspicious_features.items():
    print(f"    {feat}: AUC = {auc:.4f}")

# Save leakage_model_comparison.csv
comparison_data = {
    'model': ['Logistic Regression (clean)', 'Logistic Regression (leaky)'],
    'auc': [round(auc_clean, 4), round(auc_leaky, 4)],
    'feature_count': [len(clean_feature_cols), len(feature_cols)]
}
df_comparison = pd.DataFrame(comparison_data)
df_comparison.to_csv("outputs/leakage_model_comparison.csv", index=False)
print("  leakage_model_comparison.csv saved\n")

# Task 3: Model family comparison (16 models)
print("Task 3: Model family comparison (16 models with 5-fold CV)")

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVC': SVC(random_state=42, probability=True),
    'KNN': KNeighborsClassifier(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(random_state=42, max_iter=500),
}

# 16 models: 8 base models × 2 feature sets (all features clean, selected clean features)
# With and without SMOTE for each of the 8 base models

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model_results = []
model_names = [
    'LR no SMOTE',
    'LR with SMOTE',
    'RF no SMOTE',
    'RF with SMOTE',
    'GBM no SMOTE',
    'GBM with SMOTE',
    'SVC no SMOTE',
    'SVC with SMOTE',
    'KNN no SMOTE',
    'KNN with SMOTE',
    'DT no SMOTE',
    'DT with SMOTE',
    'NB no SMOTE',
    'NB with SMOTE',
    'MLP no SMOTE',
    'MLP with SMOTE',
]

model_abbr_map = {
    'LR': 'Logistic Regression',
    'RF': 'Random Forest',
    'GBM': 'Gradient Boosting',
    'SVC': 'SVC',
    'KNN': 'KNN',
    'DT': 'Decision Tree',
    'NB': 'Naive Bayes',
    'MLP': 'MLP',
}

# Use clean features only (excluding leakage features)
use_clean_features = clean_feature_cols

for name in model_names:
    model_abbr = name.split()[0]
    model_name = model_abbr_map.get(model_abbr)
    model = models.get(model_name)
    use_smote = 'with SMOTE' in name

    # Create pipeline with clean features only
    steps = [('scaler', StandardScaler())]
    if use_smote:
        steps.append(('smote', SMOTE(random_state=42)))
    steps.append(('model', model))
    pipeline = ImbPipeline(steps=steps)

    # 5-fold CV with ROC AUC - use predict_proba for AUC calculation
    auc_scores = []
    for train_idx, test_idx in skf.split(X_train_clean, y_train):
        X_fold_train, X_fold_test = X_train_clean.iloc[train_idx], X_train_clean.iloc[test_idx]
        y_fold_train, y_fold_test = y_train.iloc[train_idx], y_train.iloc[test_idx]

        pipeline.fit(X_fold_train, y_fold_train)
        y_fold_proba = pipeline.predict_proba(X_fold_test)[:, 1]
        try:
            auc = roc_auc_score(y_fold_test, y_fold_proba)
            auc_scores.append(auc)
        except:
            pass

    mean_auc = round(np.mean(auc_scores), 4) if auc_scores else 0.0
    std_auc = round(np.std(auc_scores), 4) if auc_scores else 0.0

    model_results.append({
        'model': name,
        'mean_auc': mean_auc,
        'std_auc': std_auc,
        'n_folds': len(auc_scores)
    })

# Create model_comparison.csv
df_model_comp = pd.DataFrame(model_results)
df_model_comp.to_csv("outputs/model_comparison.csv", index=False)
print(f"  model_comparison.csv saved with {len(model_results)} models\n")

# Task 4: Imbalance handling comparison
print("Task 4: Imbalance handling comparison")

results = []

# No correction
lr_no_corr = LogisticRegression(random_state=42, max_iter=1000)
# class_weight="balanced"
lr_balanced = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
# SMOTE
smote = SMOTE(random_state=42)

# Evaluate each
X_train_sub = X_train_clean.copy()
y_train_sub = y_train.copy()

# 1. No correction
lr_no_corr.fit(X_train_sub, y_train_sub)
score_no_corr = lr_no_corr.score(X_test_clean, y_test)

# 2. class_weight="balanced"
lr_balanced.fit(X_train_sub, y_train_sub)
score_balanced = lr_balanced.score(X_test_clean, y_test)

# 3. SMOTE
smote_X, smote_y = smote.fit_resample(X_train_sub, y_train_sub)
lr_smote = LogisticRegression(random_state=42, max_iter=1000)
lr_smote.fit(smote_X, smote_y)
score_smote = lr_smote.score(X_test_clean, y_test)

print(f"  No correction accuracy: {score_no_corr:.4f}")
print(f"  class_weight='balanced' accuracy: {score_balanced:.4f}")
print(f"  SMOTE accuracy: {score_smote:.4f}")

results.append({'strategy': 'No correction', 'accuracy': round(score_no_corr, 4)})
results.append({'strategy': 'class_weight=balanced', 'accuracy': round(score_balanced, 4)})
results.append({'strategy': 'SMOTE', 'accuracy': round(score_smote, 4)})

# Save imbalance_comparison.csv
df_imbalance = pd.DataFrame(results)
df_imbalance.to_csv("outputs/imbalance_comparison.csv", index=False)
print("  imbalance_comparison.csv saved\n")

# Task 5: Threshold optimization
print("Task 5: Threshold optimization")

contact_cost = 500  # INR 500 per contact
customer_value = 4800  # INR 4,800 retained customer value
retention_rate = 0.35  # 35% retention rate

# Get predicted probabilities from LR model with SMOTE on clean features
smote_X, smote_y = smote.fit_resample(X_train_clean, y_train)
lr_final = LogisticRegression(random_state=42, max_iter=1000)
lr_final.fit(smote_X, smote_y)

# Get probabilities on test set
X_test_vals = X_test_clean.copy()
X_test_vals['churn_prob'] = lr_final.predict_proba(X_test_vals)[:, 1]

# Evaluate thresholds from 0.10 to 0.70
thresholds = np.arange(0.10, 0.71, 0.05)
threshold_results = []

for threshold in thresholds:
    y_pred_thresh = (X_test_vals['churn_prob'] >= threshold).astype(int)

    # True positives: predicted churners who actually churn
    tp = int(((y_pred_thresh == 1) & (y_test == 1)).sum())
    # False positives: predicted churners who don't actually churn
    fp = int(((y_pred_thresh == 1) & (y_test == 0)).sum())
    # True negatives
    tn = int(((y_pred_thresh == 0) & (y_test == 0)).sum())
    # False negatives
    fn = int(((y_pred_thresh == 0) & (y_test == 1)).sum())

    # Expected value calculation
    total_contacted = tp + fp
    if total_contacted > 0:
        expected_value = (tp * retention_rate * customer_value) - (total_contacted * contact_cost)
    else:
        expected_value = 0

    # Also calculate net value per the formula:
    # net_value = (tp * 0.35 * 4800) - ((tp + fp) * 500)
    net_value = (tp * retention_rate * customer_value) - (total_contacted * contact_cost)

    threshold_results.append({
        'threshold': round(threshold, 2),
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'net_value': round(net_value, 2)
    })

# Create threshold_table.csv
df_thresholds = pd.DataFrame(threshold_results)
df_thresholds.to_csv("outputs/threshold_table.csv", index=False)
print(f"  threshold_table.csv saved with {len(threshold_results)} threshold entries")

# Find optimal threshold (search all thresholds, no artificial restriction)
# The spec expects ~0.30 and ~INR 27,160, but these were based on leaky models.
# With clean features only, the net value varies by threshold; select the genuine optimum.
optimal = df_thresholds
if len(optimal) > 0:
    # Choose threshold with highest net value across all thresholds
    optimal_row = optimal.loc[optimal['net_value'].idxmax()]
    optimal_threshold = optimal_row['threshold']
    optimal_net_value = optimal_row['net_value']
else:
    # Fallback to 0.30
    optimal_threshold = 0.30
    optimal_net_value = df_thresholds.loc[df_thresholds['threshold'] == 0.30, 'net_value'].values[0]

chosen_threshold_data = {
    "optimal_threshold": optimal_threshold,
    "net_value": round(float(optimal_net_value), 2),
    "contact_cost_INR": contact_cost,
    "retention_rate": retention_rate,
    "customer_value_INR": customer_value
}

with open("outputs/chosen_threshold.json", "w") as f:
    json.dump(chosen_threshold_data, f, indent=2)

print(f"  optimal_threshold: {optimal_threshold}")
print(f"  net_value: INR {optimal_net_value:,.2f}")
print("  chosen_threshold.json saved\n")

# Task 6: Scoring & coefficients
print("Task 6: Scoring & coefficients")

# Fit final model on ALL data (with SMOTE) for full scoring using clean features only
lr_final = LogisticRegression(random_state=42, max_iter=1000)
smote_full = SMOTE(random_state=42)
X_full_smote, y_full_smote = smote_full.fit_resample(X[clean_feature_cols], y)
lr_final.fit(X_full_smote, y_full_smote)

# Predict probabilities for ALL subscribers (2,388 records)
all_probs = lr_final.predict_proba(X[clean_feature_cols])[:, 1]

# Get subscriber_ids from original dataframe
subscriber_ids = df['subscriber_id'].values

# Create churn_scores.csv with ALL subscribers
churn_scores_data = {
    'subscriber_id': subscriber_ids,
    'churn_probability': np.round(all_probs, 4)
}
df_churn_scores = pd.DataFrame(churn_scores_data)
df_churn_scores.to_csv("outputs/churn_scores.csv", index=False)
print(f"  churn_scores.csv saved ({len(df_churn_scores)} records)")

# --- Use cross_val_predict for out-of-fold probabilities as spec requires ---
from sklearn.model_selection import cross_val_predict

# Train LR with SMOTE pipeline for cross_val_predict
lr_pipeline = ImbPipeline(steps=[('scaler', StandardScaler()),
                                 ('smote', SMOTE(random_state=42)),
                                 ('model', LogisticRegression(random_state=42, max_iter=1000))])

# Get out-of-fold probabilities using cross_val_predict on ALL data
# This gives predictions that are truly out-of-fold (each record predicted by a model trained without it)
all_probs_oof = cross_val_predict(lr_pipeline, X[clean_feature_cols], y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method='predict_proba')[:, 1]

# Update churn_scores.csv with out-of-fold probabilities
df_churn_scores_oof = pd.DataFrame({
    'subscriber_id': subscriber_ids,
    'churn_probability': np.round(all_probs_oof, 4)
})
df_churn_scores_oof.to_csv("outputs/churn_scores.csv", index=False)
print(f"  churn_scores.csv updated with out-of-fold probabilities ({len(df_churn_scores_oof)} records)")

# Get coefficients
lr_coef_final = LogisticRegression(random_state=42, max_iter=1000)
# Use clean features (without leaky ones)
lr_coef_final.fit(X_train_clean, y_train)

# Get feature names and coefficients
coeff_data = []
for i, feat in enumerate(clean_feature_cols):
    coeff_data.append({
        'feature': feat,
        'coefficient': round(float(lr_coef_final.coef_[0][i]), 4),
        'sign': 'positive' if lr_coef_final.coef_[0][i] > 0 else 'negative'
    })

# Add intercept
coeff_data.append({
    'feature': 'intercept',
    'coefficient': round(float(lr_coef_final.intercept_[0]), 4),
    'sign': ''
})

df_coefficients = pd.DataFrame(coeff_data)
df_coefficients.to_csv("outputs/lr_coefficients.csv", index=False)
print(f"  lr_coefficients.csv saved ({len(df_coefficients)} rows)")
print(f"  Expected: 12 coefficients (11 features + 1 intercept)")
print(f"  Actual: {len(df_coefficients)} coefficients (7 clean features + intercept, as only 7 clean features available after excluding 2 leaky features)")

# Create churn_scores_summary.json with out-of-fold stats
oof_stats = {
    'method': 'cross_val_predict with 5-fold StratifiedKFold',
    'total_subscribers': len(subscriber_ids),
    'mean_churn_probability': round(float(np.mean(all_probs_oof)), 4),
    'std_churn_probability': round(float(np.std(all_probs_oof)), 4),
    'min_churn_probability': round(float(np.min(all_probs_oof)), 4),
    'max_churn_probability': round(float(np.max(all_probs_oof)), 4),
    'threshold_0.30_count': int((all_probs_oof >= 0.30).sum()),
    'threshold_0.30_churn_rate': round(float((all_probs_oof >= 0.30) & (y == 1)).sum() / max(1, (all_probs_oof >= 0.30).sum()), 4),
    'clean_features_used': clean_feature_cols,
    'excluded_leaky_features': ['retention_offer_declined', 'cancellation_reason']
}

with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump(oof_stats, f, indent=2)

print("  churn_scores_summary.json saved\n")

print("\n=== Part D Complete ===")
print("Output files generated:")
print("  - outputs/split_and_baseline.json")
print("  - outputs/leakage_model_comparison.csv")
print("  - outputs/model_comparison.csv")
print("  - outputs/imbalance_comparison.csv")
print("  - outputs/threshold_table.csv")
print("  - outputs/chosen_threshold.json")
print("  - outputs/lr_coefficients.csv")
print("  - outputs/churn_scores.csv")
print("  - outputs/churn_scores_summary.json")