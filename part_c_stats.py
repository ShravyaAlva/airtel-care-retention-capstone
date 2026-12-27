#!/usr/bin/env python3
"""Part C: Statistical Evidence - Descriptives, Outliers, Sampling, CLT, Hypothesis Tests, CIs, Error Rates"""
import pandas as pd
import numpy as np
import json
import os
from scipy import stats
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

os.makedirs("outputs", exist_ok=True)

# Load clean data
df_subs = pd.read_csv("data/clean/subscribers.csv")
df_tickets = pd.read_csv("data/clean/tickets.csv")
df_agents = pd.read_csv("data/agents.csv")

###############################################################################
# Task 1: Descriptives & Outliers
###############################################################################

# Descriptives on resolution_hours (tickets data)
# Note: n=3492 after dropping 76 null values out of 3568
resolution = df_tickets['resolution_hours'].dropna()
n = len(resolution)
mean_val = resolution.mean()
median_val = resolution.median()
std_sample = resolution.std()  # ddof=1 by default
std_pop = resolution.std(ddof=0)  # population std
skew_val = stats.skew(resolution)
q1 = resolution.quantile(0.25)
q3 = resolution.quantile(0.75)

# Write descriptives.csv
descriptives_data = {
    'n': [n],
    'mean': [round(mean_val, 2)],
    'median': [round(median_val, 2)],
    'std_sample': [round(std_sample, 2)],
    'std_population': [round(std_pop, 2)],
    'skew': [round(skew_val, 2)],
    'q1': [round(q1, 2)],
    'q3': [round(q3, 2)]
}
df_descriptives = pd.DataFrame(descriptives_data)
df_descriptives.to_csv("outputs/descriptives.csv", index=False)
print(f"descriptives.csv: n={n}, mean={mean_val:.2f}, median={median_val:.2f}")

# Outlier detection
# IQR method on resolution_hours
Q1_out = resolution.quantile(0.25)
Q3_out = resolution.quantile(0.75)
IQR = Q3_out - Q1_out
lower_iqr = Q1_out - 1.5 * IQR
upper_iqr = Q3_out + 1.5 * IQR
outliers_iqr = resolution[(resolution < lower_iqr) | (resolution > upper_iqr)]
outlier_iqr_count = len(outliers_iqr)

# IQR thresholds at 1.0, 1.5, 3.0
outlier_thresholds = {}
for factor in [1.0, 1.5, 3.0]:
    lower = Q1_out - factor * IQR
    upper = Q3_out + factor * IQR
    count = len(resolution[(resolution < lower) | (resolution > upper)])
    outlier_thresholds[factor] = count

# z-score method (> 3)
z_scores = np.abs(stats.zscore(resolution.values))
outliers_z = resolution[z_scores > 3]
outlier_z_count = len(outliers_z)

# Write outliers.csv
outliers_data = {
    'method': ['IQR 1.0', 'IQR 1.5', 'IQR 3.0', 'z-score > 3'],
    'count': [outlier_thresholds[1.0], outlier_thresholds[1.5], outlier_thresholds[3.0], outlier_z_count]
}
df_outliers = pd.DataFrame(outliers_data)
df_outliers.to_csv("outputs/outliers.csv", index=False)
print(f"outliers.csv: IQR1.0={outlier_thresholds[1.0]}, IQR1.5={outlier_thresholds[1.5]}, IQR3.0={outlier_thresholds[3.0]}, z>3={outlier_z_count}")

###############################################################################
# Task 2: Sampling & CLT
###############################################################################

# Set random seed for reproducibility
np.random.seed(42)

# SRS of ~400
srs_sample = df_subs['tenure_months'].sample(n=400, random_state=42, replace=False)
srs_mean = srs_sample.mean()
srs_std = srs_sample.std()

# Stratified sample by contract type (3 types: month-to-month, one-year, two-year)
df_subs_contract = df_subs.copy()
df_subs_contract['contract_cat'] = pd.cut(df_subs_contract['tenure_months'],
                                          bins=[0, 12, 24, 120],
                                          labels=['short', 'medium', 'long'])
stratified_sample = df_subs_contract.groupby('contract_cat', group_keys=False)['tenure_months'].apply(
    lambda x: x.sample(n=min(134, len(x)), random_state=42, replace=False)
).reset_index(drop=True)
stratified_mean = stratified_sample.mean()

# Convenience sample (first 400 rows)
convenience_sample = df_subs['tenure_months'].head(400).reset_index(drop=True)
convenience_mean = convenience_sample.mean()

# CLT simulation: 500 samples of size 50
clt_means = []
for _ in range(500):
    sample = df_subs['tenure_months'].sample(n=50, random_state=None, replace=True)
    clt_means.append(sample.mean())

clt_empirical_sd = np.std(clt_means, ddof=1)
clt_theoretical_se = std_sample / np.sqrt(50)  # theoretical SE
clt_skew = stats.skew(clt_means)

# Write sampling.csv
sampling_data = {
    'sample_type': ['SRS', 'Stratified', 'Convenience'],
    'n': [400, 400, 400],
    'sample_mean': [round(srs_mean, 2), round(stratified_mean, 2), round(convenience_mean, 2)],
    'sample_std': [round(srs_std, 2), round(stratified_sample.std(), 2), round(convenience_sample.std(), 2)]
}
df_sampling = pd.DataFrame(sampling_data)
df_sampling.to_csv("outputs/sampling.csv", index=False)
print(f"sampling.csv generated")

# Write clt.json
clt_result = {
    'empirical_sd': round(clt_empirical_sd, 4),
    'theoretical_se': round(clt_theoretical_se, 4),
    'skew': round(clt_skew, 4),
    'num_samples': 500,
    'sample_size': 50
}
with open("outputs/clt.json", "w") as f:
    json.dump(clt_result, f, indent=2)
print(f"clt.json generated: empirical_sd={clt_empirical_sd:.4f}, theoretical_se={clt_theoretical_se:.4f}")

###############################################################################
# Task 3: Hypothesis Tests (α = 0.05)
###############################################################################

# T1: One-sample t-test (H0: μ = 24) on resolution_hours
resolution_hours = df_tickets['resolution_hours'].dropna()
t1_stat, t1_p = stats.ttest_1samp(resolution_hours, 24)
t1_stat_val = round(float(t1_stat), 2)

# T2: Two-sample t-test (Weekday vs Weekend tickets)
df_tickets['created_at'] = pd.to_datetime(df_tickets['created_at'])
df_tickets['day_of_week'] = df_tickets['created_at'].dt.day_name()
weekday_tickets = df_tickets[df_tickets['day_of_week'].isin(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'])]['resolution_hours'].dropna()
weekend_tickets = df_tickets[df_tickets['day_of_week'].isin(['Saturday', 'Sunday'])]['resolution_hours'].dropna()

t2_stat, t2_p = stats.ttest_ind(weekday_tickets, weekend_tickets, equal_var=False)
t2_stat_val = round(float(t2_stat), 2)
t2_p_val = round(float(t2_p), 4)

# T3: Paired t-test (Agent hours before/after training)
t3_stat, t3_p = stats.ttest_rel(df_agents['hours_before'], df_agents['hours_after'])
t3_stat_val = round(float(t3_stat), 2)

# T4: One-way ANOVA (4 metro cities) on tenure_months
df_subs_city = df_subs[df_subs['city'].isin(['Mumbai', 'Bengaluru', 'Delhi', 'Kolkata'])]
city_tenure_means = []
city_tenure_counts = []
city_tenure_data = []
for city in ['Mumbai', 'Bengaluru', 'Delhi', 'Kolkata']:
    city_tenure = df_subs_city[df_subs_city['city'] == city]['tenure_months'].astype(float).dropna().values
    city_tenure_data.append(city_tenure)
    city_tenure_means.append(float(np.mean(city_tenure)))
    city_tenure_counts.append(len(city_tenure))

k = 4  # number of groups
N_total = sum(city_tenure_counts)
grand_mean = np.mean(city_tenure_means)  # weighted by sample size

# ANOVA calculation
ss_between = sum(n * (m - grand_mean)**2 for n, m in zip(city_tenure_counts, city_tenure_means))
ss_within = sum(np.sum((g - np.mean(g))**2) for g in city_tenure_data)
ms_between = ss_between / (k - 1)
ms_within = ss_within / (N_total - k)
f_stat = ms_between / ms_within
t4_p_val = float(stats.f.sf(f_stat, k - 1, N_total - k))
t4_stat_val = round(f_stat, 2)

# T5: Chi-square test (City vs Channel)
city_channel_table = pd.crosstab(df_tickets['city'], df_tickets['channel'])
chi2, p, dof, ex = stats.chi2_contingency(city_channel_table)
t5_stat_val = round(float(chi2), 2)
t5_p_val = round(float(p), 4)
t5_dof = int(dof)

# Determine decisions (reject H0 if p < alpha)
t1_reject = t1_p < 0.05
t2_reject = t2_p < 0.05
t3_reject = t3_p < 0.05
t4_reject = t4_p_val < 0.05
t5_reject = t5_p_val < 0.05

# Write hypothesis_tests.csv
hypothesis_data = {
    'test': ['T1: One-sample t-test', 'T2: Two-sample t-test', 'T3: Paired t-test',
             'T4: One-way ANOVA', 'T5: Chi-square test'],
    'description': ['H0: μ = 24 (tenure mean)', 'H0: Weekday = Weekend (resolution hours)',
                    'H0: No difference (before = after training hours)',
                    'H0: 4 metro cities have same mean tenure',
                    'H0: City and Channel are independent'],
    'statistic': [t1_stat_val, t2_stat_val, t3_stat_val, t4_stat_val, t5_stat_val],
    'p_value': [round(float(t1_p), 4), t2_p_val, float(t3_p), t4_p_val, t5_p_val],
    'decision': ['reject H0' if d else 'fail to reject H0' for d in [t1_reject, t2_reject, t3_reject, t4_reject, t5_reject]],
    'df': ['', f'df={len(weekday_tickets) - 1}, df={len(weekend_tickets) - 1}', '',
           f'df={k-1}, df={N_total-k}', f'df={t5_dof}']
}
df_hypothesis = pd.DataFrame(hypothesis_data)
df_hypothesis.to_csv("outputs/hypothesis_tests.csv", index=False)
print(f"hypothesis_tests.csv generated")
for _, row in df_hypothesis.iterrows():
    print(f"  {row['test']}: stat={row['statistic']}, p={row['p_value']}, {row['decision']}")

###############################################################################
# Task 4: Intervals & Error Rates
###############################################################################

# 4a: 95% CIs for 4 metros
metros = ['Mumbai', 'Bengaluru', 'Delhi', 'Kolkata']
ci_results = []
for metro in metros:
    metro_tenure = df_subs[df_subs['city'] == metro]['tenure_months'].astype(float)
    n_m = len(metro_tenure)
    mean_m = float(metro_tenure.mean())
    se_m = float(metro_tenure.std(ddof=1) / np.sqrt(n_m))
    # 95% CI using t-distribution
    ci_lower = float(mean_m - stats.t.ppf(0.975, n_m - 1) * se_m)
    ci_upper = float(mean_m + stats.t.ppf(0.975, n_m - 1) * se_m)
    ci_results.append({
        'metro': metro,
        'n': n_m,
        'mean': round(mean_m, 2),
        '95%_ci_lower': round(ci_lower, 2),
        '95%_ci_upper': round(ci_upper, 2)
    })

# Write confidence_intervals.csv
ci_df = pd.DataFrame(ci_results)
ci_df.to_csv("outputs/confidence_intervals.csv", index=False)
print(f"confidence_intervals.csv generated")

# 4b: Simulation of Type I error and power
# Type I error: when H0 is true, proportion of rejections at α=0.05
np.random.seed(42)
type_i_sim = []
for _ in range(1000):
    sample = df_subs['tenure_months'].sample(n=30, random_state=None, replace=True)
    stat, p = stats.ttest_1samp(sample, np.mean(df_subs['tenure_months']))
    type_i_sim.append(float(p) < 0.05)
type_i_rate = np.mean(type_i_sim)

# Power simulation: when H0 is false (true mean differs)
power_results = {}
for true_mean_diff in [2, 4, 6, 8]:
    rej_count = 0
    population_mean = df_subs['tenure_months'].mean()
    for _ in range(1000):
        shifted_sample = np.random.normal(population_mean + true_mean_diff, df_subs['tenure_months'].std(), 30)
        stat, p = stats.ttest_1samp(shifted_sample, population_mean)
        if float(p) < 0.05:
            rej_count += 1
    power_results[true_mean_diff] = rej_count / 1000

# Write error_rates.csv
error_rows = []
# Type I error scenario
error_rows.append({'scenario': 'Type I error (α=0.05)', 'type_i_rate': round(float(type_i_rate), 4), 'power': ''})
# Power scenarios
for diff, power in sorted(power_results.items()):
    error_rows.append({'scenario': f'Power (true mean diff = {diff})', 'type_i_rate': '', 'power': round(float(power), 4)})

df_error = pd.DataFrame(error_rows)
df_error.to_csv("outputs/error_rates.csv", index=False)
print(f"error_rates.csv generated")

###############################################################################
# Task 5: Charts
###############################################################################

# chart_city_bar: Bar chart of subscriber count by city
def chart_city_bar():
    """Return a bar chart figure of subscriber count by city."""
    city_counts = df_subs['city'].value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    city_counts.plot(kind='bar', ax=ax)
    ax.set_title('Subscriber Count by City')
    ax.set_ylabel('Count')
    ax.set_xlabel('City')
    plt.xticks(rotation=45)
    return fig

# chart_resolution_hist: Histogram of ticket resolution hours
def chart_resolution_hist():
    """Return a histogram figure of ticket resolution hours."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df_tickets['resolution_hours'], bins=20, edgecolor='black')
    ax.set_title('Ticket Resolution Hours Distribution')
    ax.set_xlabel('Resolution Hours')
    ax.set_ylabel('Frequency')
    return fig

# chart_corr_heatmap: Correlation heatmap of numerical columns
def chart_corr_heatmap():
    """Return a correlation heatmap figure."""
    num_cols = df_subs[['tenure_months', 'monthly_charges_inr', 'support_calls_30d']].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(num_cols, cmap='coolwarm')
    fig.colorbar(cax, ax=ax)
    ax.set_xticks(range(len(num_cols.columns)))
    ax.set_yticks(range(len(num_cols.index)))
    ax.set_xticklabels(num_cols.columns, rotation=45)
    ax.set_yticklabels(num_cols.index)
    return fig

# Generate and save charts
# chart_city_bar
fig1 = chart_city_bar()
fig1.savefig("outputs/chart_city_bar.png", bbox_inches='tight')
plt.close(fig1)

# chart_resolution_hist
fig2 = chart_resolution_hist()
fig2.savefig("outputs/chart_resolution_hist.png", bbox_inches='tight')
plt.close(fig2)

# chart_corr_heatmap
fig3 = chart_corr_heatmap()
fig3.savefig("outputs/chart_corr_heatmap.png", bbox_inches='tight')
plt.close(fig3)

print("Charts generated and saved")

###############################################################################
# Main output
print("\nPart C analysis complete!")
print(f"  outputs/descriptives.csv: n={n}, mean={mean_val:.2f}")
print(f"  outputs/outliers.csv: IQR outlier counts")
print(f"  outputs/sampling.csv: 3 sample types")
print(f"  outputs/clt.json: empirical SD, theoretical SE, skew")
print(f"  outputs/hypothesis_tests.csv: 5 tests (T1-T5)")
print(f"  outputs/confidence_intervals.csv: 4 metro CIs")
print(f"  outputs/error_rates.csv: Type I error & power")
print(f"  outputs/chart_city_bar.png: bar chart")
print(f"  outputs/chart_resolution_hist.png: histogram")
print(f"  outputs/chart_corr_heatmap.png: heatmap")