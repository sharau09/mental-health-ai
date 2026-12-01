# Wellbeing Text Classification — Educational Demo

A small Streamlit and scikit-learn experiment combining TF-IDF text features with sleep and screen-time inputs to demonstrate a basic classification workflow.

## What is implemented
- TF-IDF vectorization fitted on the training split only.
- Logistic Regression trained from `data.csv`.
- Sleep and screen-time numeric features appended to sparse text features.
- Streamlit interface for exploring the model output.

## Run locally
```bash
pip install -r requirements.txt
python model.py
streamlit run app.py
```

The training script writes `model.pkl` and `vectorizer.pkl` next to the source files. Keep these generated artifacts local unless you intentionally want to publish them.

## Critical limitation
This is **not** a mental-health assessment, diagnosis, screening instrument, crisis service, or treatment recommendation. The included dataset is tiny and is not a clinically representative or validated sample. The predicted label reflects patterns in that dataset only; it must not be interpreted as a person's actual mental-health state. Do not enter identifying or highly sensitive personal information. For real concerns, consult a qualified professional.

## Stack
Python · Pandas · scikit-learn · TF-IDF · Streamlit

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
