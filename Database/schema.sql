CREATE DATABASE IF NOT EXISTS paynex_ai
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE paynex_ai;

-- 1. Customers Table
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(64) PRIMARY KEY,
    customer_name VARCHAR(255) NOT NULL,
    industry VARCHAR(100) DEFAULT 'General',
    region VARCHAR(100) DEFAULT 'Unknown',
    credit_limit DECIMAL(15, 2) DEFAULT 0.00,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- 2. Invoices Table
CREATE TABLE IF NOT EXISTS invoices (
    invoice_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL,
    invoice_date DATE NOT NULL,
    due_date DATE NOT NULL,
    payment_date DATE NULL,
    invoice_amount DECIMAL(15, 2) NOT NULL,
    currency VARCHAR(10) DEFAULT 'USD',
    payment_terms INT NOT NULL COMMENT 'Credit period in days (e.g., 15, 30, 45, 60)',
    disputed ENUM('Yes', 'No') DEFAULT 'No',
    paperless_bill ENUM('Paper', 'Electronic') DEFAULT 'Paper',
    status ENUM('Paid', 'Pending', 'Overdue') DEFAULT 'Pending',
    delay_days INT NULL COMMENT 'Actual delay: DATEDIFF(payment_date, due_date)',
    is_late TINYINT(1) NULL COMMENT '1 if delay_days > 0, else 0',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_invoices_customer
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    INDEX idx_invoices_customer (customer_id),
    INDEX idx_invoices_dates (invoice_date, due_date),
    INDEX idx_invoices_status (status)
) ENGINE=InnoDB;

-- 3. ML Predictions Table (Classification + Regression outputs)
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    invoice_id VARCHAR(64) NOT NULL,
    predicted_is_late TINYINT(1) NOT NULL,
    delay_probability DECIMAL(5, 4) NOT NULL,
    predicted_delay_days DECIMAL(6, 2) NOT NULL,
    predicted_payment_date DATE NULL,
    risk_level ENUM('Low', 'Medium', 'High') NOT NULL,
    model_version VARCHAR(50) DEFAULT 'v1.0',
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_predictions_invoice
        FOREIGN KEY (invoice_id) REFERENCES invoices(invoice_id)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    INDEX idx_predictions_invoice (invoice_id),
    INDEX idx_predictions_risk (risk_level)
) ENGINE=InnoDB;

-- 4. Deep Learning Cash Flow Forecasts Table (LSTM outputs)
CREATE TABLE IF NOT EXISTS cashflow_forecasts (
    forecast_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    forecast_date DATE NOT NULL,
    predicted_inflow DECIMAL(15, 2) NOT NULL,
    lower_bound DECIMAL(15, 2) NULL,
    upper_bound DECIMAL(15, 2) NULL,
    model_version VARCHAR(50) DEFAULT 'lstm_v1.0',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_forecast_date_model (forecast_date, model_version),
    INDEX idx_forecast_date (forecast_date)
) ENGINE=InnoDB;
