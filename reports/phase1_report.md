
# Anomaly Detection Systems
## Phase 1 – Foundation Report

**Organization:** Zetheta Algorithms Private Limited  
**Project:** Anomaly Detection Systems  
**Phase:** Phase 1 – Foundation

### 1. Project Objective

To develop a market transaction anomaly detection system
that identifies unusual trading activities using statistical
and machine learning techniques.

### 2. Dataset Description

- Dataset: Synthetic market transaction data
- Total records: 10,000
- Normal transactions: 9,500
- Anomalous transactions: 500
- Stocks: RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK

### 3. Data Preprocessing

The dataset was checked for:
- Missing values
- Duplicate transactions
- Invalid prices
- Invalid quantities
- Data consistency

### 4. Feature Engineering

The following features were created:
- Transaction value
- Log transaction value
- Average stock price
- Price deviation
- Price deviation percentage
- Average trader quantity
- Quantity deviation
- Trades per symbol
- Hour
- Day of week

### 5. Statistical Baseline

Two statistical methods were implemented:

1. Z-score
2. Modified Z-score

Model evaluation metrics:
- Precision
- Recall
- F1-score
- False Positive Rate

Actual model performance should be recorded from
the statistical baseline output.

### 6. Validation

The pipeline was checked for:
- Required columns
- Missing values
- Duplicate transactions
- Invalid numerical values
- Engineered feature completeness
- Statistical output availability

### 7. Conclusion

Phase 1 establishes the foundation for the anomaly
detection platform. The synthetic dataset has been
generated, cleaned, transformed, and evaluated using
statistical baseline methods.

### 8. Next Phase

Phase 2 will implement machine learning anomaly
detection models, supervised classification,
ensemble scoring, and alert prioritization.
