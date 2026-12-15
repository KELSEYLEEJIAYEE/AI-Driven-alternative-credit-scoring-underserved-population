# AI-Driven Alternative Credit Scoring for Underserved Population using Machine Learning (FYP Project)

*Final Year Project – Bachelor of Computer Science (Data Science), Universiti Malaysia Sabah (UMS)*

## 📌 Overview
An end-to-end machine learning and deep learning framework designed to predict credit default risk on **307,511 Home Credit records**. This project addresses severe class imbalance, calibrates decision thresholds for business cost-sensitivity, provides post-hoc model explainability, and deploys an interactive credit scoring dashboard.

## 🛠️ Tech Stack
- **Languages:** Python
- **Machine Learning & Deep Learning:** LightGBM, XGBoost, CatBoost, Logistic Regression, PyTorch (ANN)
- **Explainability & Deployment:** SHAP (TreeSHAP), Streamlit, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

## ⚙️ Methodology & Pipeline
1. **Preprocessing & Imbalance Handling:** Engineered domain features and addressed severe class imbalance using class weighting (`scale_pos_weight = 11.39`) for gradient-boosted trees and Focal Loss (`alpha = 0.25`, `gamma = 2.0`) for the PyTorch Artificial Neural Network.
2. **Model Benchmarking & Hyperparameter Tuning:** Evaluated 5 architectures across **83 hyperparameter tuning trials** using **5-fold stratified cross-validation**.
3. **Threshold Calibration:** Optimized classification decision thresholds using **Youden’s J statistic** ($\tau = 0.4785$) to balance sensitivity and specificity.
4. **Post-Hoc Explainability & Deployment:** Applied **TreeSHAP** across **46,127 test records** to identify global and local default risk drivers (`EXT_SOURCE_MEAN`, `CODE_GENDER`, `CREDIT_GOODS_RATIO`), and built an interactive **Streamlit** scoring dashboard.

## 📊 Key Results
- **Champion Model:** **LightGBM** achieved the highest generalization performance with a **76.61% Test AUC-ROC**.
- Delivered actionable risk factor explanations and real-time default probability scoring via Streamlit.

Author: Lee Jia Yee | LinkedIn: www.linkedin.com/in/leejiayee777
