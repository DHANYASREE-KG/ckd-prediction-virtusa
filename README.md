
# PredictMed – CKD Deterioration Prediction Model

An experimental Machine Learning model for predicting the risk of Chronic Kidney Disease (CKD) deterioration within a 180-day period using synthetic longitudinal healthcare data.

<p align="center">

  **Model:** Calibrated Random Forest  
  **Framework:** Scikit-learn  
  **Environment:** Google Colab  
  **Prediction Horizon:** 180 Days

</p>

---

## 1. Project Overview

PredictMed is an experimental machine learning project developed to predict potential Chronic Kidney Disease (CKD) deterioration using longitudinal patient healthcare records.

The model analyzes historical laboratory measurements, kidney function indicators, and vital signs to identify patterns associated with future CKD deterioration.

The project implements a complete machine learning workflow, including:

- Synthetic dataset preparation and validation.
- Historical clinical feature reconstruction.
- Leakage-safe feature engineering.
- Patient-level dataset splitting.
- Machine learning model development.
- Probability calibration.
- Model evaluation and comparison.
- Model export and verification.
- Patient-level prediction.

---

## 2. Dataset Description

The model was developed using an expanded synthetic longitudinal CKD dataset.

### Dataset Statistics

| Parameter | Value |
|---|---:|
| Synthetic patients | 10,000 |
| Total prediction examples | 130,026 |
| Prediction horizons | 90 and 180 days |
| Eligible 180-day examples | 55,553 |
| Positive examples | 967 |
| Negative examples | 54,586 |

### 180-Day Dataset Distribution

| Dataset | Examples | Patients |
|---|---:|---:|
| Training | 38,962 | 7,000 |
| Validation | 8,240 | 1,500 |
| Testing | 8,351 | 1,500 |
| **Total** | **55,553** | **10,000** |

Patient-level splitting was implemented to prevent the same patient from appearing in multiple dataset subsets.

---

## 3. Data Preprocessing and Feature Engineering

The original prediction examples contained missing values in several important clinical features. Historical laboratory and vital-sign records were used to reconstruct the missing model inputs.

### Feature Extraction Strategy

- Historical lookback window: 365 days.
- Laboratory cutoff: `report_datetime <= prediction_cutoff`.
- Vital signs: measurements strictly before the prediction cutoff.
- Missing values: handled using median imputation.
- Missing-value indicators: included in preprocessing pipelines.
- Data leakage: future information excluded from model features.

### Model Features

The final model uses 26 clinical features.

| Category | Features |
|---|---|
| Kidney Function | Latest eGFR, previous eGFR, eGFR change, eGFR observations, days since latest eGFR |
| Laboratory Results | Creatinine, BUN, urea, UACR, urine albumin, potassium, sodium, bicarbonate, calcium, albumin |
| Blood Parameters | Hemoglobin, hematocrit |
| Diabetes Indicators | HbA1c, fasting glucose |
| Vital Signs | Systolic BP, diastolic BP, heart rate, respiratory rate, temperature, SpO2, BMI |

---

## 4. Machine Learning Algorithms

Two classification algorithms were developed and evaluated.

### 4.1 Logistic Regression

Configuration:

- Median imputation.
- Missing-value indicators.
- StandardScaler normalization.
- Class-weight balancing.
- Maximum iterations: 3000.
- Regularization parameter: `C = 0.5`.
- Random state: `42`.

### 4.2 Random Forest Classifier

Configuration:

- Number of estimators: `400`.
- Maximum depth: `10`.
- Minimum samples per leaf: `10`.
- Class weight: `balanced_subsample`.
- Parallel processing: enabled.
- Random state: `42`.

Both algorithms were trained using the training dataset and evaluated using validation and test datasets.

---

## 5. Probability Calibration

The dataset has an imbalanced outcome distribution, with 967 positive examples among 55,553 eligible 180-day examples.

To improve probability estimation, sigmoid calibration was applied using Scikit-learn's `CalibratedClassifierCV`.

| Parameter | Configuration |
|---|---|
| Calibration method | Sigmoid |
| Cross-validation folds | 3 |
| Calibration data | Training dataset |
| Selected model | Random Forest |
| Prediction horizon | 180 days |

The classification threshold was selected using validation results.

**Selected threshold:** `0.1281986` (approximately 12.82%).

---

## 6. Model Evaluation

The calibrated Random Forest was evaluated on the held-out test dataset.

### Final Test Performance

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | **0.8680** |
| PR-AUC | 0.1001 |
| Brier Score | 0.015962 |
| Precision | 0.0962 |
| Recall / Sensitivity | 0.3788 |
| Specificity | 0.9620 |
| F1-Score | 0.1534 |
| F2-Score | 0.2385 |

### Performance Interpretation

- **ROC-AUC (0.868):** Indicates promising discrimination between positive and negative examples.
- **PR-AUC (0.1001):** Measures precision-recall performance under class imbalance.
- **Recall (37.88%):** Identifies approximately 38% of actual positive cases.
- **Precision (9.62%):** Indicates that a relatively small proportion of flagged cases are positive.
- **Specificity (96.20%):** Indicates strong identification of negative cases.
- **Brier Score (0.015962):** Measures the quality of probabilistic predictions.

> **Note:** ROC-AUC is not the same as classification accuracy. The model requires further improvement, particularly in recall and precision.

---

## 7. Model Selection

The calibrated Random Forest was provisionally selected for the patient prediction prototype.

The selection was based on:

- Validation PR-AUC.
- Validation recall.
- Validation F2-score.
- Probability calibration.
- Held-out test performance.

The Random Forest achieved better validation PR-AUC and recall than Logistic Regression, although the performance differences were modest.

---

## 8. Model Export

The trained model was exported using Joblib.

### Exported Artifacts

```text
PredictMed_Model/
│
├── predictmed_rf_calibrated.joblib
│
└── model_metadata.json
```

### Model Metadata

The metadata file contains:

- Model name and algorithm.
- Prediction horizon.
- Classification threshold.
- Calibration method.
- Feature count and feature names.
- Dataset description.
- Feature extraction policies.
- Evaluation metrics.

### Model Verification

The exported model was reloaded and compared with the original model predictions.

| Verification Parameter | Result |
|---|---|
| Predictions compared | 5 |
| Maximum prediction difference | 1.665 × 10⁻¹⁶ |
| Prediction consistency | Successful |

The reloaded model produced matching predictions.

**Scikit-learn version:** `1.6.1`

Use the same Scikit-learn version when loading the exported model.

---

## 9. Patient-Level Prediction

The trained model was integrated into a Python patient prediction function.

The function accepts a Patient ID and retrieves the corresponding prediction example.

### Patient Assessment Includes

- Patient identification.
- Latest prediction cutoff date.
- Clinical feature extraction.
- CKD G/A classification.
- Historical chronicity verification.
- ML deterioration probability.
- Classification threshold.
- Prediction result.
- Supporting clinical indicators.

### Test Scenarios

| Scenario | Patient ID | Result |
|---|---|---|
| High-risk example | `PM-P-000001` | Successfully tested |
| Low-risk example | Verified low-risk patient ID | Successfully tested |
| Invalid patient | `PM-P-999999` | `NOT_FOUND` |

The interactive patient search prototype was tested in Google Colab.

---

## 10. Training Pipeline

```text
Synthetic Longitudinal CKD Dataset
                |
                v
       Dataset Validation
                |
                v
 Historical Feature Reconstruction
                |
                v
    Leakage-Safe Feature Engineering
                |
                v
       Patient-Level Splitting
                |
                v
          Model Training
                |
          +-----+-----+
          |           |
          v           v
    Logistic       Random
    Regression     Forest
          |           |
          +-----+-----+
                |
                v
       Sigmoid Calibration
                |
                v
   Validation Threshold Selection
                |
                v
       Held-Out Test Evaluation
                |
                v
    Calibrated Random Forest
                |
                v
          Model Export
                |
                v
      Reload Verification
                |
                v
       Patient Prediction
```

---

## 11. Development Environment

| Component | Technology |
|---|---|
| Programming Language | Python |
| ML Framework | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| Development Environment | Google Colab |
| Model Calibration | CalibratedClassifierCV |
| Dataset Format | CSV |
| Model Artifact Format | Joblib |

---

## 12. Limitations

- The model uses synthetic healthcare data.
- The positive outcome class is highly imbalanced.
- Recall and precision require further improvement.
- The test set was examined during the broader model comparison and is not a completely untouched final evaluation set for the entire experiment.
- Synthetic-data performance does not establish real-world clinical performance.
- Independent validation using real-world clinical datasets is required before clinical use.

---

## 13. Future Improvements

- Improve deterioration detection recall.
- Improve precision and reduce false-positive predictions.
- Investigate additional feature engineering approaches.
- Evaluate alternative classification algorithms.
- Perform independent external validation.
- Improve model explainability.
- Integrate the exported model into the PredictMed FastAPI backend.

---

## 14. Conclusion

The PredictMed model training phase successfully implemented an experimental machine learning workflow for 180-day CKD deterioration prediction.

The workflow includes synthetic dataset preparation, leakage-safe feature engineering, patient-level data splitting, Logistic Regression and Random Forest development, sigmoid calibration, model evaluation, model export, and prediction verification.

The calibrated Random Forest achieved a test ROC-AUC of **0.8680** and was selected as the provisional model for the patient prediction prototype.

The exported model was successfully reloaded and verified.

---

## 15. Disclaimer

PredictMed is an experimental hackathon research prototype developed using synthetic healthcare data.

It is not a clinically validated diagnostic system and must not be used independently for medical diagnosis, treatment decisions, or patient management.

Real-world clinical validation and appropriate clinical review are necessary before deployment.

---

 
**Hackathon:** Virtusa Season 6  
**Use Case:** HIL Use Case 2 – Payer Context
