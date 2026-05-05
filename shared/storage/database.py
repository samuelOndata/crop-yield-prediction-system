import os
import psycopg2
from typing import Optional

def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "db"),
        port=os.getenv("POSTGRES_PORT", 5432),
        dbname=os.getenv("POSTGRES_DB", "agri_db"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "postgres"),
    )

def save_prediction(input_data: dict, prediction: float, actual: Optional[float] = None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO predictions (
            crop, season, state, avg_temperature, total_rainfall, avg_solar_radiation, avg_humidity,
            clay_content, nitrogen, ph, organic_carbon,
            prediction, actual
        ) VALUES (
            %(crop)s, %(season)s, %(state)s, %(avg_temperature)s, %(total_rainfall)s, %(avg_solar_radiation)s, %(avg_humidity)s,
            %(clay_content)s, %(nitrogen)s, %(ph)s, %(organic_carbon)s,
            %(prediction)s, %(actual)s
        )
    """, {**input_data, "prediction": prediction, "actual": actual})
    conn.commit()
    cursor.close()
    conn.close()
