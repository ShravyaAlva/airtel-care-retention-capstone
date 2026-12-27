#!/usr/bin/env python3
"""Part D: Leakage Scan - Check single-feature ROC-AUC for potential data leakage."""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import json

# Load the main dataset
df = pd.read_csv("outputs/subscriber_features.csv")
target = 'churned'

# Calculate single-feature ROC-AUC for all features
leakage_scores = {}
feature_cols = [col for col in df.columns if col not in [target, 'subscriber_id', 'name', 'phone', 'signup_date', 'country']]

for feature in feature_cols:
    if df[feature].nunique() > 1:  # Skip constant columns
        try:
            # For binary features (0/1), compute AUC directly
            # For multi-class/categorical, use label encoding
            if df[feature].nunique() <= 2:
                # Binary feature - compute AUC directly
                auc = float(roc_auc_score(df[target], df[feature]))
                leakage_scores[feature] = auc
            else:
                # Multi-class/categorical - label encode and compute AUC
                le = LabelEncoder()
                feature_encoded = le.fit_transform(df[feature].fillna('missing'))
                auc = float(roc_auc_score(df[target], feature_encoded))
                leakage_scores[feature] = auc
        except Exception as e:
            leakage_scores[feature] = float('nan')

# Flag suspicious features (AUC > 0.9)
suspicious_features = {k: v for k, v in leakage_scores.items() if pd.notna(v) and v > 0.9}

print("=== Leakage Scan Results ===")
print(f"Total features analyzed: {len(leakage_scores)}")
print(f"Suspicious features (AUC > 0.9):")
for feat, auc in suspicious_features.items():
    print(f"  {feat}: AUC = {auc:.4f}")

# Save results
with open("outputs/leakage_scan.json", "w") as f:
    json.dump(leakage_scores, f, indent=2)

with open("outputs/suspicious_features.json", "w") as f:
    json.dump(suspicious_features, f, indent=2)