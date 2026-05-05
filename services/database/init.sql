CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP DEFAULT NOW(),
    crop VARCHAR,
    season VARCHAR,
    state VARCHAR,
    avg_temperature FLOAT,
    total_rainfall FLOAT,
    avg_solar_radiation FLOAT,
    avg_humidity FLOAT,
    clay_content FLOAT,
    nitrogen FLOAT,
    ph FLOAT,
    organic_carbon FLOAT,
    prediction FLOAT,
    actual FLOAT
)