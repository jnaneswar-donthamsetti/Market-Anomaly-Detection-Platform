# Market Anomaly Detection and Surveillance Platform

An end-to-end Python-based market surveillance platform that detects unusual trading activity using statistical techniques and machine learning. The system generates risk-based alerts, manages investigations, stores results in SQLite, and provides REST APIs and an interactive Streamlit dashboard.

## Project Overview

The platform analyzes stock market transaction data to identify potentially abnormal trading patterns.

It combines statistical anomaly detection, supervised machine learning, and unsupervised machine learning to identify suspicious transactions and prioritize alerts.

### Key Features

- Synthetic market transaction data generation
- Data cleaning and preprocessing
- Feature engineering
- Statistical anomaly detection
- Machine learning-based anomaly detection
- Supervised classification models
- Ensemble-based anomaly detection
- Risk scoring and alert prioritization
- Investigation workflow management
- SQLite database integration
- FastAPI backend
- Streamlit interactive dashboard
- New transaction prediction using saved models
- Automated project testing with pytest
- Docker-based API deployment

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib / Plotly | Data visualization |
| SQLite | Database |
| SQLAlchemy | Database operations |
| FastAPI | REST API |
| Streamlit | Interactive dashboard |
| Docker | Containerization |
| Joblib | Model saving and loading |
| Pytest | Automated testing |

## Project Architecture

```text
Market Anomaly Detection Platform
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── database/
│   ├── database.py
│   ├── models.py
│   └── anomaly_detection.db
│
├── docs/
│   └── screenshots/
│       ├── 01_dashboard.png
│       ├── 02_alerts.png
│       ├── 03_investigations.png
│       └── 04_api_docs.png
│
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── isolation_forest.joblib
│   ├── one_class_svm.joblib
│   └── lof_novelty.joblib
│
├── reports/
│
├── src/
│   ├── generate_data.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── statistical_baseline.py
│   ├── ml_anomaly_detection.py
│   ├── supervised_models.py
│   ├── ensemble_model.py
│   ├── alert_generation.py
│   ├── investigation_workflow.py
│   ├── import_to_database.py
│   ├── load_models.py
│   └── new_transaction_prediction.py
│
├── tests/
│   └── test_project.py
│
├── requirements.txt
├── pytest.ini
├── Dockerfile
└── README.md
```

## Machine Learning Models

The platform uses the following models:

### Statistical Models
- Z-Score
- Modified Z-Score

### Unsupervised Machine Learning
- Isolation Forest
- Local Outlier Factor (LOF)
- One-Class SVM

### Supervised Machine Learning
- Logistic Regression
- Random Forest Classifier

### Ensemble Detection

The ensemble system combines model outputs and assigns risk levels to detected transactions.

## Model Evaluation Results

The following are the recorded results from the project's synthetic dataset.

### Statistical Detection

| Model | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Z-Score | 0.9973 | 0.7380 | 0.8483 |
| Modified Z-Score | 0.9906 | 0.8420 | 0.9103 |

### Unsupervised Models

| Model | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Isolation Forest | 0.6240 | 0.6240 | 0.6240 |
| LOF | 0.2020 | 0.2020 | 0.2020 |
| One-Class SVM | 0.5513 | 0.5480 | 0.5496 |

### Supervised Models

| Model | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Logistic Regression | 0.6053 | 0.9200 | 0.7302 |
| Random Forest | 0.9223 | 0.9500 | 0.9360 |

*Metrics are from the recorded project runs. Results depend on the generated dataset and model configuration.*

## Alert and Investigation Results

Recorded project results:

| Metric | Result |
|---|---:|
| Total transactions | 10,000 |
| Total generated alerts | 408 |
| Critical alerts | 247 |
| High alerts | 161 |
| Total investigations | 408 |
| Pending investigations at last verification | 407 |
| Reviewed investigations at last verification | 1 |

The investigation workflow supports analyst comments and dispositions such as:

- CONFIRMED_ANOMALY
- FALSE_POSITIVE
- NEEDS_REVIEW
- ESCALATED

## Installation

### 1. Clone or download the project

Open the project folder in VS Code.

### 2. Create a virtual environment

```powershell
python -m venv venv
```

### 3. Activate the virtual environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run the project pipeline

Execute these commands in order:

```powershell
python src/generate_data.py
python src/preprocessing.py
python src/feature_engineering.py
python src/statistical_baseline.py
python src/ml_anomaly_detection.py
python src/supervised_models.py
python src/ensemble_model.py
python src/alert_generation.py
python src/investigation_workflow.py
python src/import_to_database.py
```

This generates the dataset, trains the models, creates alerts and investigations, and imports the results into SQLite.

## Run the FastAPI Backend

Build the Docker image:

```powershell
docker build -t market-anomaly-detection .
```

Create and start the API container:

```powershell
docker run -d --name anomaly-api -p 8000:8000 -v "${PWD}\database\anomaly_detection.db:/app/database/anomaly_detection.db" market-anomaly-detection
```

If the container already exists but is stopped:

```powershell
docker start anomaly-api
```

API base URL:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Run the Streamlit Dashboard

Open another terminal and activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Start the dashboard:

```powershell
streamlit run dashboard/app.py
```

Open the Local URL displayed in the terminal.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| GET | `/alerts` | Retrieve alerts |
| GET | `/alerts/{alert_id}` | Retrieve a specific alert |
| GET | `/investigations` | Retrieve investigations |
| PATCH | `/investigations/{investigation_id}` | Update an investigation |
| GET | `/dashboard/summary` | Retrieve dashboard statistics |

## New Transaction Prediction

The project supports prediction for a newly entered transaction using the saved models.

Run:

```powershell
python src/new_transaction_prediction.py
```

Enter:
- Transaction timestamp
- Stock symbol
- Trader ID
- Transaction side
- Transaction price
- Transaction quantity

The program calculates the required features, loads all five saved models, and generates predictions.

The final prototype uses majority voting: at least three anomaly votes out of five produce an ANOMALY result.

Predictions are saved to:

```text
data/processed/new_transaction_predictions.csv
```

## Load Previously Saved Models

To verify that saved models can be loaded and reused:

```powershell
python src/load_models.py
```

## Run Automated Tests

Run:

```powershell
pytest -v
```

Last verified test result:

```text
13 passed
```

## Project Screenshots

### 1. Dashboard Overview

![Dashboard Overview](docs/screenshots/01_dashboard.png)

### 2. Alert Management

![Alert Management](docs/screenshots/02_alerts.png)

### 3. Investigation Workflow

![Investigation Workflow](docs/screenshots/03_investigations.png)

### 4. FastAPI Documentation

![FastAPI Documentation](docs/screenshots/04_api_docs.png)

## Project Outcomes

- Developed an end-to-end market anomaly detection workflow.
- Implemented statistical and machine learning detection techniques.
- Built a supervised and unsupervised model comparison.
- Implemented ensemble-based alert generation.
- Developed an investigation workflow with analyst updates.
- Integrated SQLite with FastAPI.
- Created an interactive Streamlit dashboard.
- Implemented saved model reuse and new transaction prediction.
- Containerized the API using Docker.
- Verified the application with 13 automated tests.

## Limitations

This project currently uses synthetic market transaction data. Its model results demonstrate the implemented workflow and should not be interpreted as validated real-world market surveillance performance.

The new transaction prediction prototype uses historical reference averages and a majority-voting rule. Further validation on real market data and more robust historical baseline management would be required before production use.

## Future Enhancements

- Integration with real-time market data feeds
- Advanced fraud and market manipulation pattern detection
- Real-time alert notifications
- Role-based analyst authentication
- Advanced investigation analytics
- Model monitoring and retraining
- Production database integration
- Deployment to a cloud platform

## Author

**M.Sc. Computer Science Graduate**

Project: Market Anomaly Detection and Surveillance Platform
