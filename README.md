# Spam Email Detection System (Flask + ML + PostgreSQL)

This is a complete full-stack spam detection web app.

## Tech Stack

- Backend: Flask
- Machine Learning: scikit-learn (TF-IDF + Multinomial Naive Bayes)
- Frontend: HTML, CSS, JavaScript-ready templates
- Database: PostgreSQL (via Flask-SQLAlchemy)

## Project Structure

```text
spam-backend/
├── app.py
├── model.py
├── model.pkl
├── requirements.txt
├── schema.sql
├── data/
│   └── spam.csv
├── templates/
│   ├── index.html
│   ├── result.html
│   └── history.html
└── static/
    └── style.css
```

## 1) PostgreSQL Setup

Open PostgreSQL shell (`psql`) and run:

```sql
CREATE DATABASE spam_detection_db;
```

Connect to that database, then run:

```sql
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    message TEXT NOT NULL,
    result VARCHAR(20) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
```

You can also run the same SQL from `schema.sql`.

## 2) Python Environment Setup

```bash
cd spam-backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 3) Dataset Handling

- Default dataset path: `data/spam.csv`
- Required columns: `label`, `message`
- Label values expected: `spam` and `ham`
- A starter `spam.csv` is already included.
- If you replace it with a bigger dataset, keep column names the same.

## 4) Train the Model

```bash
python model.py
```

This creates/updates `model.pkl`.

## 5) Configure DB Connection

By default, `app.py` uses:

```text
postgresql://postgres:postgres@localhost:5432/spam_detection_db
```

If your username/password are different, set an environment variable:

```bash
set DATABASE_URL=postgresql://YOUR_USER:YOUR_PASSWORD@localhost:5432/spam_detection_db
```

## 6) Run the Application

```bash
python app.py
```

Then open:

- Home: http://127.0.0.1:5000/
- History: http://127.0.0.1:5000/history

## 7) App Features

- User enters email text in a form
- Predicts `Spam` or `Not Spam`
- Stores each prediction in PostgreSQL table `predictions`
- Shows full prediction history with timestamp
- Clean, responsive UI
