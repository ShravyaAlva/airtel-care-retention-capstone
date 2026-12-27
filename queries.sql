-- queries.sql: 9 SQL queries for Part B reconciliation
-- Answers must match pandas output from Part A
-- name: q01_filter

SELECT s.subscriber_id,
       s.name,
       s.plan_id,
       s.city,
       s.contract,
       s.monthly_charges_inr,
       s.support_calls_30d,
       s.autopay,
       s.tenure_months,
       s.churned
FROM subscribers s
WHERE s.plan_id IN (SELECT p.plan_id FROM plans p)
  AND s.city IS NOT NULL
  AND s.monthly_charges_inr > 0
ORDER BY s.subscriber_id
LIMIT 100;

-- name: q02_plan_summary

SELECT p.plan_id,
       p.plan_name,
       p.line,
       COUNT(s.subscriber_id) as subscriber_count,
       ROUND(AVG(s.monthly_charges_inr), 2) as avg_monthly_charges,
       ROUND(MIN(s.monthly_charges_inr), 2) as min_monthly_charges,
       ROUND(MAX(s.monthly_charges_inr), 2) as max_monthly_charges,
       ROUND(AVG(CASE WHEN s.churned = 1 THEN 1 ELSE 0 END) * 100, 2) as churn_rate_pct,
       ROUND(AVG(s.tenure_months), 2) as avg_tenure_months
FROM plans p
LEFT JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name, p.line
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin

SELECT p.plan_id,
       p.plan_name,
       p.line,
       COUNT(s.subscriber_id) as subscriber_count,
       ROUND(AVG(s.monthly_charges_inr), 2) as avg_monthly_charges
FROM plans p
LEFT JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name, p.line
ORDER BY p.plan_id;

-- name: q04_idle_agents

SELECT a.agent_id,
       a.agent_name,
       a.city,
       COUNT(t.ticket_id) as ticket_count,
       ROUND(AVG(t.resolution_hours), 2) as avg_resolution_hours,
       ROUND(MIN(t.resolution_hours), 2) as min_resolution_hours,
       ROUND(MAX(t.resolution_hours), 2) as max_resolution_hours
FROM agents a
LEFT JOIN tickets t ON t.agent_id = a.agent_id
GROUP BY a.agent_id, a.agent_name, a.city
HAVING COUNT(t.ticket_id) = 0
ORDER BY a.agent_id;

-- name: q05_set_operations

SELECT subscriber_id, plan_id, 'plan_a' as source
FROM subscribers
WHERE plan_id IN ('P1', 'P2')
UNION ALL
SELECT subscriber_id, plan_id, 'plan_b' as source
FROM subscribers
WHERE plan_id IN ('P3', 'P4')
ORDER BY subscriber_id, plan_id;

-- name: q06_slow_billing_subscribers

SELECT s.subscriber_id,
       s.name,
       s.plan_id,
       s.monthly_charges_inr,
       s.city,
       CASE WHEN s.monthly_charges_inr > 1000 THEN 'HIGH' ELSE 'NORMAL' END as charge_tier
FROM subscribers s
WHERE s.monthly_charges_inr > (SELECT AVG(s2.monthly_charges_inr) * 1.5 FROM subscribers s2)
ORDER BY s.monthly_charges_inr DESC;

-- name: q07_top_per_city

SELECT s.city,
       s.contract,
       s.monthly_charges_inr,
       s.churned,
       ROW_NUMBER() OVER (PARTITION BY s.city ORDER BY s.monthly_charges_inr DESC) as city_rank,
       COUNT(*) OVER (PARTITION BY s.city) as city_total
FROM subscribers s
WHERE s.city IS NOT NULL
ORDER BY s.city, city_rank;

-- name: q08_usage_trend

SELECT m.subscriber_id,
       m.month,
       m.data_gb,
       LAG(m.data_gb) OVER (PARTITION BY m.subscriber_id ORDER BY m.month) as prev_month_gb,
       ROUND(m.data_gb - LAG(m.data_gb) OVER (PARTITION BY m.subscriber_id ORDER BY m.month), 2) as change_gb,
       ROUND((m.data_gb - LAG(m.data_gb) OVER (PARTITION BY m.subscriber_id ORDER BY m.month)) /
             NULLIF(LAG(m.data_gb) OVER (PARTITION BY m.subscriber_id ORDER BY m.month), 0) * 100, 2) as change_pct
FROM monthly_usage m
WHERE m.month IN ('2024-01', '2024-02', '2024-03', '2024-04', '2024-05')
ORDER BY m.subscriber_id, m.month;

-- name: q09_features

SELECT s.subscriber_id,
       p.line,
       s.contract,
       s.tenure_months,
       s.monthly_charges_inr,
       s.support_calls_30d,
       s.autopay,
       COUNT(DISTINCT t.ticket_id) as tickets_90d,
       ROUND(AVG(t.resolution_hours), 2) as avg_resolution_hours,
       SUM(CASE WHEN t.priority = 'High' THEN 1 ELSE 0 END) as high_priority_tickets,
       ROUND(
         (AVG(CASE WHEN m.month = 'current' THEN m.data_gb END) -
          AVG(CASE WHEN m.month = 'previous_3' THEN m.data_gb END)) /
         NULLIF(AVG(CASE WHEN m.month = 'previous_3' THEN m.data_gb END), 0) * 100,
         2
       ) as usage_change_pct,
       ROUND(AVG(CASE WHEN m.month IN ('current', 'previous_3', 'previous_2') THEN m.data_gb END), 2) as usage_3m_avg_gb,
       s.cancellation_reason,
       s.retention_offer_declined,
       s.churned
FROM subscribers s
JOIN plans p ON s.plan_id = p.plan_id
LEFT JOIN tickets t ON s.subscriber_id = t.subscriber_id
    AND t.created_at >= date('now', '-90 days')
LEFT JOIN monthly_usage m ON s.subscriber_id = m.subscriber_id
GROUP BY s.subscriber_id, p.line, s.contract, s.tenure_months,
         s.monthly_charges_inr, s.support_calls_30d, s.autopay,
         s.cancellation_reason, s.retention_offer_declined, s.churned
ORDER BY s.subscriber_id;
