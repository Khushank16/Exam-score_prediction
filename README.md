# Exam Score Predictor

Predict a student's exam score from study habits and environment, then see which habit would raise it the most.

## 🚀 Live Demo

**[Open the live app](https://exam-scoreprediction-fxxoreikjgcn9bdtarmbxx.streamlit.app)**

## What it does

- **Predicts the exam score (0–100)** from six inputs, with a letter grade, a likely range and your percentile among 20,000 students.
- **Biggest levers:** tries every realistic alternative for each input and ranks which change raises the score most.
- **Explore:** shows how the predicted score responds to each input, one at a time.
- **Compare to peers:** places your prediction against all students and against students with similar study hours and study method.
- **Scenarios:** save several what-if profiles and compare them side by side.
- **Batch predict:** upload a CSV, get predictions for many students, download the results.

## Model

| | |
|---|---|
| Algorithm | XGBoost regressor (300 trees, max depth 3, learning rate 0.05, subsample 0.8) |
| Data | 20,000 student records (`Exam_Score_Prediction.csv`) |
| Inputs (6) | `study_hours`, `class_attendance`, `sleep_hours`, `sleep_quality`, `study_method`, `facility_rating` |
| Target | `exam_score` |
| Categorical encoding | scikit-learn `LabelEncoder` (saved in `label_encoders.pkl`) |

**Accuracy:** R² ≈ 0.74 and a mean absolute error of about 7.7 points on the dataset the model was built from. Retraining with the same settings under 5-fold cross-validation gives R² ≈ 0.73, so real-world performance is close to, but slightly below, the first number.

**Most influential input:** study hours (about 55% of the model's importance), followed by class attendance and sleep quality.

### Inputs the model does not use

`age`, `gender`, `course`, `internet_access` and `exam_difficulty` were left out when the model was trained. Adding them back did not improve accuracy (cross-validated R² 0.7284 with 6 features vs 0.7281 with all 11), so the app does not ask for them.

## Limitations

- The prediction is a statistical estimate, not a guarantee. A typical miss is about ±7.7 points, and individual students can fall outside that range.
- The "Biggest levers" tab shows patterns the model learned from data. They are associations, not proven cause and effect.
- Inputs outside the training range (for example, more than 8 study hours a day) are not reliable.

## Run it locally

```bash
git clone https://github.com/Khushank16/exam-score_prediction.git
cd exam-score_prediction
pip install -r requirements.txt
python -m streamlit run app.py
```

## Project structure

```
exam-score_prediction/
├── app.py                      # Streamlit app
├── best_xgb_model.pkl          # trained XGBoost model
├── best_xgb_model.json         # same model in XGBoost's portable format (fallback)
├── label_encoders.pkl          # encoders for the categorical inputs
├── Exam_Score_Prediction.csv   # dataset
├── requirements.txt
└── .streamlit/
    └── config.toml             # dark theme
```

The app first loads `best_xgb_model.pkl`. If that fails because of an XGBoost version mismatch, it falls back to `best_xgb_model.json`.

## Tech stack

Python · Streamlit · XGBoost · scikit-learn · pandas · NumPy · Plotly

## Author

Built by **Khushank16**.
