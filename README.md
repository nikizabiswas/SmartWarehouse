# Smart Warehouse Demand Prediction · LPG Gas
### A Machine Learning Based Approach
**Mitra Bharatgas Agency · Murshidabad, West Bengal**

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud (Free)

1. Push this folder to a GitHub repo
2. Go to https://share.streamlit.io → Sign in with GitHub
3. Click **New app** → connect your repo
4. Set Main file path: `app.py`
5. Click **Deploy** — get a public URL instantly!

## Folder Structure

```
warehouse_streamlit_app/
├── app.py                  ← Main Streamlit app (run this)
├── requirements.txt        ← Auto-installed on Streamlit Cloud
├── README.md               ← This file
└── models/                 ← Trained ML model files (REQUIRED)
    ├── best_demand_model.pkl
    ├── best_stockout_model.pkl
    ├── scaler.pkl
    ├── label_encoders.pkl
    ├── feature_cols.pkl
    ├── model_info.pkl
    ├── regression_comparison.csv
    ├── classification_comparison.csv
    ├── test_predictions.csv
    └── zone_summary.csv
```

## App Pages

| Page | Description |
|------|-------------|
| ◎ Demand Prediction | Input warehouse params → get demand forecast + stockout risk |
| ▦ Model Performance | Charts: R², F1, scatter, error histogram, confusion matrix |
| ▣ Inventory Status  | Zone-wise stock levels, fill rates, reorder alerts |
| ◈ About Project     | Dataset info, pipeline, tech stack, deployment guide |
