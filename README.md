# AI-Powered UPI Screenshot Fraud Detection

This project is a professional Flask web application that uses OCR + ML to detect fraudulent UPI transactions from payment screenshots.

## Tech Stack

- Backend: Python, Flask
- OCR Pipeline: OpenCV, Tesseract OCR (`pytesseract`)
- ML: Scikit-learn (Random Forest, Logistic Regression, Isolation Forest)
- Data Processing: Pandas, NumPy
- Visualization: Chart.js dashboard + custom heatmap canvas
- Database: SQLite
- Model Persistence: Pickle

## Project Structure

```text
ai based fraud detection/
  app.py
  train_model.py
  requirements.txt
  README.md
  dataset/
    generate_dataset.py
    upi_transactions.csv                # generated
  database/
    fraud_detection.db                  # generated
  models/
    random_forest.pkl                   # generated
    logistic_regression.pkl             # generated
    isolation_forest.pkl                # generated
    scaler.pkl                          # generated
  uploads/
    ... user screenshots
  utils/
    db.py
    image_ocr.py
    model_inference.py
    parser.py
  templates/
    base.html
    index.html
    result.html
    admin_login.html
    dashboard.html
    history.html
  static/
    css/styles.css
    js/dashboard.js
```

## Prerequisites

1. Python 3.10+
2. Tesseract OCR installed on your system and available in PATH.
   - Windows example path: `C:\Program Files\Tesseract-OCR\tesseract.exe`

If Tesseract is not in PATH, set it manually in `utils/image_ocr.py`:

```python
# Add before OCR calls if needed:
pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```

## Setup and Run

1. Create virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Generate synthetic dataset (50,000 records):

```powershell
python dataset/generate_dataset.py
```

3. Train ML models and save pickle artifacts:

```powershell
python train_model.py
```

4. Start Flask app:

```powershell
python app.py
```

5. Open browser:

- `http://127.0.0.1:5000/` for screenshot analysis
- `http://127.0.0.1:5000/admin/login` for dashboard

## Admin Access

Default credentials:

- Username: `admin`
- Password: `admin123`

Set custom credentials using environment variables:

```powershell
$env:ADMIN_USERNAME="your_admin"
$env:ADMIN_PASSWORD="strong_password"
$env:FLASK_SECRET="your_secret"
```

## Features Implemented

1. Screenshot upload system (`uploads/`)
2. OpenCV preprocessing (grayscale, denoise, contrast, ROI)
3. OCR extraction with Tesseract
4. Regex-based parsing of transaction fields
5. ML fraud detection model training and evaluation
6. Prediction categories: Safe, Suspicious, Fraudulent
7. Fraud probability score and risk level
8. Clean web UI for upload and result display
9. Admin login and protected dashboard routes
10. Analytics dashboard with trend and distribution charts
11. Transaction history table with filters
12. Fraud heatmap by amount and time bin
13. Real-time fraud alert polling on dashboard
14. SQLite transaction storage
15. Model persistence with pickle files

## Important Notes

- OCR quality depends on screenshot clarity and phone UI style.
- Parsing uses robust regex but may need extension for different receipt templates.
- Models are trained on synthetic data; replace with real labeled data for production accuracy.
- Use HTTPS, secure auth, and audit logging before deployment in a real financial environment.
