# Network Intrusion Detection using Machine Learning
This project uses a **Random Forest Classifier** to detect DDoS attacks with **99.99% accuracy**.

## Project Overview
- **Dataset:** CIC-IDS2017
- **Model:** Random Forest (100 estimators)
- **Key Insight:** The most important feature for detection was `Init_Win_bytes_forward`.

## How to Run
1. Create a conda environment: `conda create -n cyber_ai python=3.10`
2. Install dependencies: `pip install -r requirements.txt`
3. Run training: `python scripts/train_model.py`