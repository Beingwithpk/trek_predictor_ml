# Trek Recommendation System

An ML-powered app that predicts whether a trek is suitable for a user based on their health, fitness, and trip conditions — built as a prototype for SIH 2026.

## Features
- Voting Classifier ensemble (Logistic Regression, KNN, Random Forest, Gradient Boosting)
- Trained on 500+ samples covering 20 real Indian treks
- Streamlit web app with live predictions and confidence scores

## Tech Stack
Python, scikit-learn, pandas, Streamlit

## Run locally
\`\`\`
pip install -r requirements.txt
streamlit run streamlit_app.py
\`\`\`

## Project Structure
- `streamlit_app.py` — main app
- `trek_recommendation_model.pkl` — trained model bundle
- `trek_lookup.json` — trek metadata lookup
- `Trek_ml.ipynb` — training/EDA notebook (Colab)