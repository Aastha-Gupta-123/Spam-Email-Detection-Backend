CREATE DATABASE spam_detection_db;

-- Connect to spam_detection_db and run the query below
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    message TEXT NOT NULL,
    result VARCHAR(20) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
