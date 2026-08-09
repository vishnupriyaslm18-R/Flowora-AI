# Flowora AI

Flowora AI is an Intelligent Traffic Flow Analysis and Congestion Prediction System using Machine Learning.

## Features
- Traffic data preprocessing
- Traffic pattern analysis
- Random Forest classification
- Low/Medium/High traffic prediction
- Prediction confidence
- Streamlit dashboard

## Setup

Create a virtual environment:

python -m venv venv

Activate on Windows:

venv\Scripts\activate

Install packages:

pip install -r requirements.txt

Train the model:

python src/train_model.py

Run the dashboard:

streamlit run app/dashboard.py
