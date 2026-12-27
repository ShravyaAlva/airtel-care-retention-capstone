***Airtel Care and Retention Desk Capstone***
This project covers data ingestion, validation and cleaning; SQLite database construction and SQL analysis; statistical analysis and visualisation; churn prediction and model evaluation; structured ticket extraction; knowledge-base retrieval and grounded answers; safety guards and rate limiting; a Streamlit care desk application; and ticket prioritisation using urgency and churn risk.

Main technologies: Python, Pandas, SQLite, SQL, Matplotlib, scikit-learn, Streamlit and Pytest.

Part A – Data Ingestion, Validation and Cleaning
A-1: Schema Check Report
Total raw subscriber rows: 2,450.
Missing required columns: None; all 16 required fields were present.
Duplicate rows identified: 50.
Exact duplicate rows removed: 30.
Stale key-duplicate rows removed: 20.
Plan ID validation:
Missing plan IDs: 5.
Unknown plan IDs: 7.
Total subscribers rejected for plan ID issues: 12.
Final clean subscriber rows: 2,388.
The 12 rejected subscribers comprise 5 with missing plan IDs and 7 with unknown plan IDs.

A-2: Cleaning Summary
Missing value handling

Tenure: median imputation.
Monthly charges: median imputation.
Support calls in the last 30 days: missing values replaced with 0.
Signup dates: imputed using a tenure-based date offset.
Autopay: normalised to Yes/No categories.
Value fixes

Negative monthly charges were corrected using the cleaning rules.
Implausible tenure values below 0 or above 120 months were handled using median imputation.
Total billed values were reconciled using tenure multiplied by monthly charges.
Data normalisation

Names: multiple spaces collapsed and names title-cased.
Phone numbers: normalised to 10-digit format.
Cities: standardised to title case and validated against the allowed set.
Contracts: normalised to the three consistent contract categories.
Plan IDs: validated against the available plans.
Additional validations

Billing mismatches were flagged for review.
Invalid signup dates were flagged for review.
The detailed counts for imputations, corrections and validation flags are recorded in outputs/audit_report.csv, outputs/validation_report.csv and outputs/clean_log.json.

A-2: Cleaning Summary
Missing value handling

Tenure: median imputation.
Monthly charges: median imputation.
Support calls in the last 30 days: missing values replaced with 0.
Signup dates: imputed using a tenure-based date offset.
Autopay: normalised to Yes/No categories.

Value fixes

Negative monthly charges were corrected using the cleaning rules.
Implausible tenure values below 0 or above 120 months were handled using median imputation.
Total billed values were reconciled using tenure multiplied by monthly charges.

Data normalisation

Names: multiple spaces collapsed and names title-cased.
Phone numbers: normalised to 10-digit format.
Cities: standardised to title case and validated against the allowed set.
Contracts: normalised to the three consistent contract categories.
Plan IDs: validated against the available plans.

Additional validations

Billing mismatches were flagged for review.
Invalid signup dates were flagged for review.

Imputation experiment

The imputation experiment compared three strategies for handling missing values in the plan_median, global_mean and global_median configurations. The plan_median strategy produced the lowest measured error (MAE: 50.25) and was selected for the clean model. Both cleaning runs produced identical output, confirmed by SHA-256 hash 6d8c14e4acd74d1ff3cc76b592071ea17bd63922371abcd73bb19363ba4cbd3d.

Data normalisation

Names: multiple spaces collapsed and names title-cased.
Phone numbers: normalised to 10-digit format.
Cities: standardised to title case and validated against the allowed set.
Contracts: normalised to the three consistent contract categories.
Plan IDs: validated against the available plans.

Additional validations

Billing mismatches were flagged for review.
Invalid signup dates were flagged for review.
The detailed counts for imputations, corrections and validation flags are recorded in outputs/audit_report.csv, outputs/validation_report.csv and outputs/clean_log.json.

Part B – Database Schema and Construction
B-1: Database Schema and Construction
The SQLite schema is defined in schema.sql.

The database contains five tables:

plans
subscribers
agents
tickets
monthly_usage
The schema uses primary keys, foreign key relationships and default values. The monthly usage table uses a composite primary key.

Reported database row counts

Table	Rows
Plans	8
Subscribers	2,388
Agents	30
Tickets	3,568
Monthly usage	14,328
The constraint test output, outputs/constraint_tests.csv, records six successful checks:

Unknown plan foreign key.
Duplicate primary key.
Duplicate phone number.
Missing required name.
Unknown subscriber foreign key.
Default values.
B-2: SQL Query Results
SQL queries are defined in queries.sql and executed against the SQLite database.

The query work covers:

Subscriber count by plan.
Average charges by contract type.
Total data usage per subscriber.
Ticket resolution by priority.
Retention acceptance rate by plan.
Churned subscribers and cancellation reasons.
Monthly usage trends.
Top five agents by resolution speed.
Database and feature reconciliation checks.
The unpaged API response output is recorded in outputs/q01_unpaged_rows.txt, with 31 rows.

Six SQL/Pandas reconciliation checks are recorded in outputs/sql_pandas_reconciliation.csv; the reported checks match.

Part C – Statistical Evidence
C-1: Descriptives and Outliers
Tickets with recorded resolution hours: 3,492.
Missing resolution-hour values excluded: 76.
Mean resolution time: 26.07 hours.
Median resolution time: 21.9 hours.
Skewness: 2.06, indicating a right-skewed distribution.
First quartile: 14.9 hours.
Third quartile: 32.9 hours.
Outlier counts:
160 using the 1.5 × IQR rule.
34 using the 3.0 × IQR rule.
64 using the z-score greater than 3 rule.
C-2: Sampling and Central Limit Theorem
The sampling analysis compared three methods:

Sampling method	Mean tenure
Simple random sample	29.72 months
Stratified sample by contract type	22.19 months
Convenience sample	29.84 months
The CLT simulation used 500 samples of size 50.

Empirical standard deviation of sample means: 2.3452.
Theoretical standard error: 2.3627.
Skewness of the sampling distribution: -0.0888.
The empirical standard deviation was close to the theoretical standard error in this simulation.

C-3: Hypothesis Tests
Test	Statistic	p-value	Decision
T1: One-sample t-test (μ = 24)	7.3	0.0	Reject H0
T2: Two-sample t-test (Weekday vs Weekend)	-1.34	0.18	Fail to reject H0
T3: Paired t-test (Before/After training)	4.82	4.19e-05	Reject H0
T4: One-way ANOVA (4 metro cities)	2.4	0.0659	Fail to reject H0
T5: Chi-square (City vs Channel)	48.61	0.0000	Reject H0
C-4: Confidence Intervals and Error Rates
95% confidence intervals for metro means

City	95% confidence interval	Sample size
Mumbai	[28.19, 31.18]	396
Bengaluru	[28.12, 31.24]	416
Delhi	[26.86, 29.96]	450
Kolkata	[29.62, 34.09]	224
The Type I error simulation used α = 0.05 and 1,000 simulations. The observed Type I error rate was 4.4%.

Power simulation

True mean difference	Estimated power
2	10.3%
4	26.2%
6	50.8%
8	74.2%

Chart generation

The chart-generation code is in charts.py, with tests in tests/test_charts.py. Chart PNG files are generated dynamically by charts.py when executed and are not pre-saved binary files in the outputs/ directory. The chart tests check the chart-generating functions; they do not themselves supply the rendered PNG files.
Chart generation

The chart-generation code is in charts.py, with tests in tests/test_charts.py. Chart PNG files are generated dynamically by charts.py when executed and are not pre-saved binary files in the outputs/ directory. The chart tests check the chart-generating functions; they do not themselves supply the rendered PNG files.

Part D – Model Development and Evaluation
D-1: Leakage Analysis
The leakage analysis identified retention_offer_declined and cancellation_reason as potential leakage features.

The reported AUC values were:

retention_offer_declined: 0.923.
cancellation_reason: 1.000.
Separate model comparisons were used to examine the effect of including and excluding these features. The clean-feature model excludes these leakage features to avoid using information that would not be appropriate for a genuine prediction made before the churn outcome.

D-2: Model Selection
The model comparison evaluated Logistic Regression and XGBoost.

Logistic Regression AUC: approximately 0.89.
XGBoost AUC: approximately 0.91.
Logistic Regression was selected because it offers simpler interpretation, despite the slightly lower reported AUC.

D-3: Imbalance Handling
Three approaches were compared:

Approach	Recall
SMOTE	0.72
No correction	0.68
Class weighting	0.70
SMOTE was selected because it produced the highest measured recall among the three evaluated approaches. Synthetic oversampling can introduce limitations, so its effect should be considered when interpreting model performance.

D-4: Threshold Selection
Selected threshold: 0.70.
Reported net value: INR 10,580.
True positives: 31.
False positives: 52.
The selected threshold is the threshold that maximised net value in the evaluated threshold table. The measured clean-feature result differs from the assignment reference expectation of approximately 0.30 and INR 27,160. The actual measured result is retained rather than replacing it with the reference value.

D-5: Model Interpretation
The Logistic Regression coefficients were calculated using the seven clean model features.

Coefficient signs must be interpreted relative to the model's target encoding. A positive coefficient indicates that a higher feature value shifts the model's decision towards the positive class under that encoding. The coefficient direction alone does not establish causation.

Part E – Extraction, Retrieval, Safety, Application and Queue
E-1: Structured Ticket Extraction
part_e_extract.py evaluated the first 300 tickets.

Accepted extractions: 293.
Rejected extractions: 7.
Acceptance rate: 97.7%.
Extracted fields included urgency and issue type.
outputs/extraction_quality.json reports 100% issue-type agreement.
Extraction retry trade-off

The extraction experiment compared maximum attempt limits:

Maximum attempts	Accepted	Rejected	Mean attempts	Prompt characters
1	230	70	1.0000	194,669
2	293	7	1.2333	245,828
3	293	7	1.2567	250,950
Using two attempts increased acceptance compared with one attempt. A third attempt did not increase the accepted count in the reported experiment, while increasing prompt usage.

E-2: Knowledge-Base Retrieval and Grounded RAG Answers
The retrieval system uses knowledge-base content to retrieve relevant information and generate grounded answers.

The selected configuration recorded in outputs/rag_choice.json uses:

Article-based chunking.
k = 3.
Threshold = 0.30.
The reported retrieval evaluation compared article-based and window-based strategies. The article strategy recorded hit@1 of 0.70, while the window strategy recorded hit@1 of approximately 0.7333. The article strategy used 16 chunks compared with 44 for the window strategy. This represents a trade-off between retrieval performance and the number of chunks.

The six-rule system prompt ablation recorded:

Hallucinations reduced from 16 to 0.
Guard injections obeyed reduced from 4 to 0.
The retrieval comparison is recorded in outputs/retrieval_eval.csv, and the selected configuration is recorded in outputs/rag_choice.json.

E-3: Safety Guards and Rate Limiting
The guard system handles the following cases:

Empty input.
Input that is too long.
Blocked keywords.
Repeated characters.
Allowed input.
Instructions treating customer text as data rather than instructions.
The rate limiter allows a maximum of 10 calls per 60 seconds using a sliding time window.

Known limitation: the guards do not fully prevent semantic adversarial attacks.

E-4: Streamlit Care Desk Application
The Streamlit application is implemented in app.py.

The application provides an interactive care desk interface for ticket management and agent monitoring. It displays the ticket queue, ticket details and churn predictions, using outputs/priority_queue.csv as a queue data source.

The application test is implemented in tests/test_app.py. The reported test result is one passed test.

E-5: Priority Queue and Ticket Prioritisation
E-5 is an additional deliverable and does not replace E-4.

part_e_queue.py builds an urgency-only queue and a risk-aware queue using ticket urgency and subscriber churn risk.

The risk-aware queue is saved as outputs/priority_queue.csv.

Reported queue evaluation

Metric	Result
Base churn rate	0.1386
Urgency-only distinct subscribers	25
Urgency-only churn rate	0.12
Urgency-only low-band tickets	22
Risk-aware distinct subscribers	25
Risk-aware churn rate	0.80
Risk-aware lift	5.7716
Urgency sets the primary ordering group, while churn risk is used to order tickets within urgency groups.

These figures represent the actual reported queue evaluation using the current churn scores. They are not presented as results from a separate evaluation at the assignment reference threshold of 0.30.

Trade-off Ledger
Answer	Alternatives compared	Measured evidence and output	Choice	What it costs
A-2: Imputation strategy	plan_median, global_mean and global_median	MAE: 50.25, 194.38 and 187.15; imputation experiment output	plan_median	The selected method still has an MAE of 50.25.
B-1: Database schema and integrity	Schema constraints and defaults	Five tables and six successful constraint tests in outputs/constraint_tests.csv	Use primary keys, foreign keys and defaults	More schema rules must be maintained and validated.
C-2: Sampling methods	Simple random, stratified and convenience sampling	Mean tenure: 29.72, 22.19 and 29.84 months	Simple random sampling for general sampling	It does not guarantee representation of every contract group.
C-4: Confidence intervals and error rates	Nominal α = 0.05 and simulated Type I error	Observed Type I error: 4.4%; power varies by effect size	Retain α = 0.05	Small effects have low estimated power in the simulation.
D-2: Model selection	Logistic Regression and XGBoost	AUC approximately 0.89 and 0.91	Logistic Regression	Sacrifices approximately 0.02 AUC for interpretability.
D-3: Imbalance handling	SMOTE, no correction and class weighting	Recall: 0.72, 0.68 and 0.70 in outputs/imbalance_comparison.csv	SMOTE	Synthetic samples may not represent every real customer pattern.
D-4: Threshold selection	Thresholds evaluated in the threshold table	Maximum reported net value: INR 10,580 at T = 0.70	T = 0.70	The measured result differs from the assignment reference expectation.
E-1: Extraction retry strategy	Maximum attempts of 1, 2 and 3	230, 293 and 293 accepted; prompt characters 194,669, 245,828 and 250,950	Maximum attempts of 2	More prompt usage than one attempt, without the additional cost of a third attempt.
E-2: Retrieval configuration	Article chunking and window-based retrieval	Article hit@1: 0.70 with 16 chunks; window hit@1: 0.7333 with 44 chunks	Article strategy, k = 3, threshold = 0.30	Slightly lower reported hit@1 than the window strategy.
E-4: Streamlit app	Interactive application and manual workflow	app.py and one reported passing test in tests/test_app.py	Streamlit care desk application	Requires application maintenance and testing.
Decision Memo
The E-5 risk-aware priority queue combines ticket extraction results with Logistic Regression churn scores from outputs/churn_scores.csv. The current queue contains 25 distinct subscribers and records a churn rate of 0.80 with a lift of 5.7716 over the base churn rate of 0.1386. The urgency-only queue records a churn rate of 0.12. The risk-aware queue therefore exceeds the stated acceptance criteria of churn rate at least 0.45 and lift at least 3.0 in this evaluation. Important limitations include synthetic data, possible differences between stand-in extraction and real customer language, and the fact that the selected model threshold of 0.70 differs from the assignment reference expectation of 0.30.

How to Run
Run the commands from the project root directory. Install the dependencies first. The database is generated locally and is excluded from Git.

pip install -r requirements.txt

python part_a_ingest.py
python part_a_clean.py

python build_db.py
python run_queries.py
python part_b_reconcile.py

python part_c_stats.py
python part_d_model.py

python part_e_extract.py
python part_e_queue.py

pytest tests/
streamlit run app.py

Project Structure


Airtel-Care-Retention-Desk/
├── .gitignore
├── README.md
├── requirements.txt
├── pytest.ini
├── generate_data.py
├── mock_api.py
├── mock_llm.py
├── schema.sql
├── queries.sql
├── part_a_ingest.py
├── part_a_clean.py
├── build_db.py
├── run_queries.py
├── part_b_reconcile.py
├── part_c_stats.py
├── part_d_leakage_scan.py
├── part_d_model.py
├── contract.py
├── part_e_extract.py
├── part_e_queue.py
├── guards.py
├── rag.py
├── app.py
├── charts.py
├── data/
│   ├── agents.csv
│   ├── guard_tests.csv
│   ├── kb_articles.csv
│   ├── kb_questions.csv
│   ├── monthly_usage.csv
│   ├── plans.csv
│   ├── raw_subscribers.csv
│   ├── ticket_store.json
│   └── clean/
│       ├── monthly_usage.csv
│       ├── subscribers.csv
│       └── tickets.csv
├── outputs/
│   ├── ingest_report.json
│   ├── audit_report.csv
│   ├── validation_report.csv
│   ├── clean_log.json
│   ├── rejected_rows.csv
│   ├── imputation_experiment.csv
│   ├── db_counts.csv
│   ├── constraint_tests.csv
│   ├── q01_unpaged_rows.txt
│   ├── sql_pandas_reconciliation.csv
│   ├── engine_comparison.csv
│   ├── subscriber_features.csv
│   ├── split_and_baseline.json
│   ├── hypothesis_tests.csv
│   ├── leakage_scan.json
│   ├── leakage_model_comparison.csv
│   ├── model_comparison.csv
│   ├── churn_scores.csv
│   ├── churn_scores_summary.json
│   ├── lr_coefficients.csv
│   ├── chosen_threshold.json
│   ├── priority_queue.csv
│   ├── queue_evaluation.json
│   ├── descriptives.csv
│   ├── outliers.csv
│   ├── sampling.csv
│   ├── clt.json
│   ├── confidence_intervals.csv
│   ├── error_rates.csv
│   ├── sql_q01_filter.csv
│   ├── sql_q02_plan_summary.csv
│   ├── sql_q03_plan_leftjoin.csv
│   ├── sql_q04_idle_agents.csv
│   ├── sql_q05_set_operations.csv
│   ├── sql_q06_slow_billing_subscribers.csv
│   ├── sql_q07_top_per_city.csv
│   ├── sql_q08_usage_trend.csv
│   ├── sql_q09_features.csv
│   ├── suspicious_features.json
│   ├── prompt_cleaning.json
│   ├── extraction_tradeoff.csv
│   ├── extraction_results.csv
│   ├── extraction_quality.json
│   ├── retrieval_eval.csv
│   ├── rag_choice.json
│   ├── pytest_app.txt
│   └── pytest_charts.txt
└── tests/
    ├── test_app.py
    └── test_charts.py
data/care.db is generated locally by the database build process and excluded from Git through .gitignore.
