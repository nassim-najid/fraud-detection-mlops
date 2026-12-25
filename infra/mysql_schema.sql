CREATE DATABASE IF NOT EXISTS fraud;
USE fraud;

CREATE TABLE IF NOT EXISTS predictions (
    transaction_id VARCHAR(64) NOT NULL PRIMARY KEY,
    timestamp_utc DATETIME NOT NULL,
    amount_mad DECIMAL(10, 2) NOT NULL,
    marchand VARCHAR(64) NOT NULL,
    pays CHAR(2) NOT NULL,
    heure TINYINT NOT NULL,
    is_fraud TINYINT NOT NULL,
    fraud_probability DOUBLE NOT NULL,
    alert TINYINT NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_created_at (created_at),
    INDEX idx_alert (alert)
);

CREATE TABLE IF NOT EXISTS metrics (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    batch_ts TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    n_events INT NOT NULL,
    n_alerts INT NOT NULL,
    avg_latency_ms DOUBLE NOT NULL,
    max_latency_ms DOUBLE NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    INDEX idx_batch_ts (batch_ts)
);
