-- ============================================================================
-- PayNex_AI: Analytical MySQL Views for Power BI & Streamlit
-- ============================================================================

USE paynex_ai;

-- 1. Customer Payment Behavior Summary
CREATE OR REPLACE VIEW vw_customer_payment_summary AS
SELECT
    c.customer_id,
    c.customer_name,
    c.industry,
    c.region,
    c.credit_limit,
    COUNT(i.invoice_id) AS total_invoices,
    COALESCE(SUM(i.invoice_amount), 0) AS total_billed_amount,
    COALESCE(SUM(CASE WHEN i.status = 'Paid' THEN i.invoice_amount ELSE 0 END), 0) AS total_paid_amount,
    COALESCE(SUM(CASE WHEN i.status <> 'Paid' THEN i.invoice_amount ELSE 0 END), 0) AS total_pending_amount,
    COALESCE(AVG(CASE WHEN i.status = 'Paid' THEN i.delay_days END), 0) AS avg_delay_days,
    COALESCE(AVG(CASE WHEN i.status = 'Paid' THEN i.is_late END), 0) AS late_payment_ratio
FROM customers c
LEFT JOIN invoices i ON c.customer_id = i.customer_id
GROUP BY c.customer_id, c.customer_name, c.industry, c.region, c.credit_limit;

-- 2. Invoice Aging & Risk View (for Pending/Overdue Invoices)
CREATE OR REPLACE VIEW vw_invoice_aging AS
SELECT
    i.invoice_id,
    i.customer_id,
    c.customer_name,
    c.region,
    i.invoice_date,
    i.due_date,
    i.invoice_amount,
    i.payment_terms,
    i.status,
    DATEDIFF(CURDATE(), i.due_date) AS days_past_due,
    CASE
        WHEN DATEDIFF(CURDATE(), i.due_date) <= 0 THEN 'Not Due'
        WHEN DATEDIFF(CURDATE(), i.due_date) BETWEEN 1 AND 15 THEN '1-15 Days'
        WHEN DATEDIFF(CURDATE(), i.due_date) BETWEEN 16 AND 30 THEN '16-30 Days'
        WHEN DATEDIFF(CURDATE(), i.due_date) BETWEEN 31 AND 60 THEN '31-60 Days'
        ELSE '60+ Days'
    END AS aging_bucket,
    p.predicted_is_late,
    p.delay_probability,
    p.predicted_delay_days,
    p.risk_level
FROM invoices i
JOIN customers c ON i.customer_id = c.customer_id
LEFT JOIN predictions p ON i.invoice_id = p.invoice_id;

-- 3. Historical Daily Cash Inflow (for LSTM Time-Series Training & Power BI)
CREATE OR REPLACE VIEW vw_daily_cashflow AS
SELECT
    payment_date AS cashflow_date,
    COUNT(invoice_id) AS invoices_settled,
    SUM(invoice_amount) AS actual_inflow
FROM invoices
WHERE status = 'Paid' AND payment_date IS NOT NULL
GROUP BY payment_date
ORDER BY payment_date ASC;
