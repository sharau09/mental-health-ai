# Wellbeing Text & Lifestyle Feature Classifier

A small Streamlit and scikit-learn experiment demonstrating how text features and numeric lifestyle inputs can be combined in a supervised classification pipeline. It is an educational ML prototype using a small sample dataset.

## What it demonstrates
- Text vectorization with TF-IDF.
- Combination of sparse text features with sleep and screen-time inputs.
- Logistic Regression classification.
- A training script that saves the fitted model and vectorizer.
- A Streamlit interface for exploring model output.

## Run locally
```bash
git clone https://github.com/sharau09/mental-health-ai.git
cd mental-health-ai
python -m venv .venv
```
Activate the environment, then:
```bash
pip install streamlit pandas scikit-learn scipy joblib
python model.py
streamlit run app.py
```
The training script creates `model.pkl` and `vectorizer.pkl` beside the source files. Retrain after changing `data.csv`.

## Tech
Python · Pandas · scikit-learn · TF-IDF · Logistic Regression · Streamlit · Joblib

## Critical limitations
This is **not** a mental-health assessment, diagnosis, validated screening instrument, crisis service or treatment recommendation. The dataset is small and not clinically representative. A predicted class reflects patterns in sample data only and must not be interpreted as a person's actual mental-health state. Do not enter identifying or highly sensitive personal information. For real concerns, speak with a qualified healthcare professional; in an emergency, contact local emergency services.

## Future improvements
Document data provenance and label definitions; add cross-validation and per-class metrics; evaluate fairness, calibration and robustness before making any real-world claims.

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
