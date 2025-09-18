import sqlite3
conn = sqlite3.connect("heart_history.db")
c = conn.cursor()
c.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    age REAL,
    sex REAL,
    cp REAL,
    trestbps REAL,
    chol REAL,
    thalach REAL,
    oldpeak REAL,
    exang REAL,
    prediction TEXT,
    probability REAL,
    model_name TEXT,
    timestamp TEXT
)
""")
conn.commit()
conn.close()
