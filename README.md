# E-Commerce Return Analysis

## Overview

High product return rates significantly affect e-commerce profitability.  
This project builds an **end-to-end analytics pipeline** to:

- Predict whether an order is likely to be returned  
- Identify key operational reasons behind returns  
- Provide actionable insights to reduce business loss

---

## Key Features

- Developed a **Return Prediction Model** using **XGBoost**  
- Achieved **61% Recall** for detecting high-risk returns  
- Engineered behavioral features:
  - **URR:** User Return Rate  
  - **PRP:** Product Return Probability  
- Performed **K-Means Clustering** to analyze return reasons  
- Built an interactive **Streamlit web application** for live predictions  
- Designed a **PostgreSQL-based Data Warehouse** using **SQL Window Functions** to prevent data leakage

---

## System Architecture

PostgreSQL (Data Warehouse)
↓
Python + Pandas
↓
Feature Engineering (URR, PRP)
↓
Machine Learning Models
↓
Clustering Analysis
↓
Streamlit Deployment

text

---

## Machine Learning

### Models Evaluated
- XGBoost  
- Random Forest  
- Logistic Regression  
- Support Vector Machine  
- Multi-Layer Perceptron (MLP)

### Final Selection
- **Selected Model:** XGBoost  
- **Key Metric:** Recall (to capture maximum true returns)

---

## Return Reason Analysis

### Insights Obtained
- Size and fit-related returns  
- Delivery delay-related returns  
- Product quality and defect-related returns

---

## Data and Feature Engineering

### Process Highlights
- Data stored and processed in **PostgreSQL**
- Historical transaction synthesis to solve data sparsity
- Used **SQL Window Functions** (e.g., `LAG()`) to prevent data leakage

### Core Features
- **User Return Rate (URR)**
- **Product Return Probability (PRP)**

---

## Deployment

- Built an interactive **Streamlit application** for real-time predictions  
- Ensured consistency between training pipeline and UI preprocessing  
- Fixed prediction inversion bug for accurate model outputs  

Run the app locally:

git clone https://github.com/YOUR-REPO/ecommerce-return-analysis.git
cd ecommerce-return-analysis
pip install -r requirements.txt
streamlit run app.py

text

---

## Tech Stack

| Category              | Technologies Used                              |
|-----------------------|-------------------------------------------------|
| Database              | PostgreSQL                                     |
| Data Processing       | Python, Pandas                                 |
| Machine Learning      | Scikit-Learn, XGBoost                          |
| Clustering            | K-Means                                        |
| Dashboard / UI        | Streamlit                                      |
| Version Control       | Git / GitHub                                   |

---

## Future Enhancements

- Improve model performance via **hyperparameter tuning**
- Add **financial impact estimation** for returns
- Integrate **SHAP-based explainability**
- Deploy using **Docker** or **Cloud platforms**

---

## Author

**Sivaraj Kumar**  
📍 Chennai, Tamil Nadu, India  

If you found this project useful, feel free to ⭐ the repository and contribute!

---
