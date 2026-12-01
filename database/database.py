
import sqlite3
from pathlib import Path


# Database file location
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "vehicle_predictions.db"


# --------------------------------------------------
# CONNECT TO DATABASE
# --------------------------------------------------

def connect_db():
    return sqlite3.connect(DB_PATH)


# --------------------------------------------------
# CREATE DATABASE TABLE
# --------------------------------------------------

def create_table():

    connection = connect_db()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_date TEXT DEFAULT CURRENT_TIMESTAMP,
            brand TEXT NOT NULL,
            model TEXT NOT NULL,
            year INTEGER NOT NULL,
            engine_cc INTEGER NOT NULL,
            gear TEXT,
            fuel_type TEXT,
            town TEXT,
            condition TEXT DEFAULT 'USED',
            predicted_price REAL NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# --------------------------------------------------
# SAVE PREDICTION
# --------------------------------------------------

def save_prediction(
    brand,
    model,
    year,
    engine_cc,
    gear,
    fuel_type,
    town,
    predicted_price
):

    connection = connect_db()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            brand,
            model,
            year,
            engine_cc,
            gear,
            fuel_type,
            town,
            condition,
            predicted_price
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, 'USED', ?)
    """, (
        brand,
        model,
        year,
        engine_cc,
        gear,
        fuel_type,
        town,
        predicted_price
    ))

    connection.commit()
    connection.close()


# --------------------------------------------------
# GET PREDICTION HISTORY
# --------------------------------------------------

def get_predictions():

    connection = connect_db()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            id,
            prediction_date,
            brand,
            model,
            year,
            engine_cc,
            gear,
            fuel_type,
            town,
            condition,
            predicted_price
        FROM predictions
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records


# --------------------------------------------------
# CLEAR PREDICTION HISTORY
# --------------------------------------------------

def clear_predictions():

    connection = connect_db()
    cursor = connection.cursor()

    cursor.execute("DELETE FROM predictions")

    connection.commit()
    connection.close()
