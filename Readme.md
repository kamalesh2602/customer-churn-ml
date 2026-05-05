🚀 Customer Churn Prediction (End-to-End ML Project)

This project predicts whether a telecom customer is likely to churn (leave the service) using machine learning.

It is built with a modular structure + Streamlit UI, making it easy to understand, run, and extend.

📌 Features
📊 Data preprocessing and cleaning
🤖 Machine learning model (Random Forest)
📈 Basic EDA (saved as images)
🌐 Interactive Streamlit UI for prediction
📁 Clean project structure

1. Clone the repository
    git clone https://github.com/your-username/customer-churn-ml.git
    cd customer-churn-ml

2. Create and activate virtual environment

python3 -m venv venv
source venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

4. Run the pipeline
    python -m src.model_training
    python -m src.eda
    streamlit run app/app.py