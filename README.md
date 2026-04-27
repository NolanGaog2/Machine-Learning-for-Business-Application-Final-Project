# Two-Stage ML Portfolio Construction

A machine learning pipeline for large-cap US equity portfolio construction. 
Stage 1 uses XGBoost and Elastic Net to predict next-month idiosyncratic stock 
returns and rank stocks. Stage 2 uses Markowitz mean-variance optimization to 
construct a concentrated portfolio from the top-ranked stocks, deployed on AWS 
with a Streamlit dashboard.

**Course:** Machine Learning for Business Application (46887), Tepper School of Business, 
Carnegie Mellon University

---

## Results Summary

| Metric | Value |
|--------|-------|
| Stage 1 Mean IC (XGBoost smoothed) | 0.0317 |
| Stage 1 IC t-statistic | 1.68 |
| Stage 1 Hit Rate | 51.1% |
| Test Period | Jan 2022 – Nov 2025 (47 months) |
| MVO Portfolio Cumulative Return | 135.2% |
| S&P 500 Cumulative Return (same period) | 43.7% |

---

## Repository Structure

mlba-portfolio/
├── notebooks/
│   └── LatestVersion.ipynb    # Full pipeline: data → features → models → MVO
├── app/
│   └── app.py                 # Streamlit dashboard
├── docs/
│   └── ML_Portfolio_Report.docx  # Final report
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
└── README.md

---

## Pipeline Overview

Yahoo Finance + FF5 (Ken French)
↓
Feature Engineering (25 features: momentum, trend, volatility, beta, FF5 lags)
↓
Stage 1: XGBoost + Elastic Net → monthly stock ranking by predicted return
↓
Stage 2: Markowitz MVO (25% vol cap) → top-10 portfolio weights
↓
AWS RDS (MySQL) → Streamlit Dashboard

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/your-username/mlba-portfolio.git
cd mlba-portfolio
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
```
Open `.env` and fill in your values:
- `FMP_API_KEY` — from financialmodelingprep.com (free tier works)
- `RDS_HOST` — your AWS RDS endpoint
- `RDS_PASSWORD` — your RDS master password
- `RDS_DB` — database name (e.g. `finalprojectdb`)
- `S3_BUCKET` — your S3 bucket name

---

## Running the Notebook (Local)

Open `notebooks/LatestVersion.ipynb` in Jupyter and run all cells top to bottom. 
The full run takes approximately 15–25 minutes. Outputs are saved to `outputs/`.

---

## AWS Deployment

### Prerequisites
- AWS Academy account with access to S3, SageMaker, and RDS
- IAM role: LabRole

### Step 1: S3
Upload `F-F_Research_Data_5_Factors_2x3.csv` to your S3 bucket root.  
Download the file from: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

### Step 2: SageMaker
1. Create a Notebook Instance: `ml.t3.medium`, IAM role `LabRole`
2. Wait for status: **InService**
3. Open Jupyter → upload `notebooks/LatestVersion.ipynb`
4. Select kernel: `conda_python3`
5. Run: **Kernel → Restart & Run All**
6. Full run: ~15–25 minutes

### Step 3: RDS
1. Create a MySQL instance: `db.t3.micro`, Free tier, Public access **Yes**
2. After creation, add inbound rule: MySQL/Aurora, port 3306, source 0.0.0.0/0
3. Run the RDS write cells at the end of the notebook to populate 4 tables:
   - `monthly_ic` — monthly IC values (47 rows)
   - `model_comparison` — model performance metrics (6 rows)
   - `monthly_performance` — strategy returns (47 rows)
   - `portfolio_weights` — top-10 monthly weights (470 rows)

### Step 4: Streamlit Dashboard
```bash
cd app
streamlit run app.py
```
Opens at `http://localhost:8501`. Connects to RDS directly — no EC2 needed.

---

## Data Sources

| Source | Content | Access |
|--------|---------|--------|
| Yahoo Finance (`yfinance`) | Daily prices, volume for 95 large-cap US stocks | Free, via API |
| Ken French Data Library | Monthly Fama-French 5 factors + risk-free rate | Free, CSV download |
| Financial Modeling Prep (FMP) | Quarterly fundamentals (optional) | Free tier (250 calls/day) |

**Note:** Raw data files are excluded from this repo (`.gitignore`). The notebook 
downloads Yahoo Finance and FMP data automatically at runtime. The FF5 CSV must 
be uploaded to S3 manually (see AWS Deployment above).

---

## Key Design Decisions

- **Target variable:** Next-month idiosyncratic return (FF5 residual), not raw return — removes market/factor noise
- **IC over R²:** Spearman rank correlation is the right metric for a ranking task; R² near zero is expected and acceptable
- **No FMP fundamentals in final model:** Adding FMP features degraded IC from 0.032 to 0.025 due to limited historical coverage causing distribution shift
- **25% vol cap:** Tighter caps (15%) caused frequent optimizer fallback to equal-weight; 25% allows meaningful MVO differentiation with 0/47 fallback months
- **Lambda not used:** Pipeline compute exceeds Lambda's 15-min timeout; SageMaker handles full training and inference

---

## References

- Behera, J., & Kumar, P. (2025). An approach to portfolio optimization with time series forecasting algorithms and machine learning techniques. *Applied Soft Computing*, 170, 112741.
- Cui, S., & Zhang, P. (2024). Multi-period mean–variance portfolio selection with real constraints based on machine learning. *International Journal of Machine Learning and Cybernetics*, 16(10), 7087–7105.
- Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77–91.
- Yan, Z. (2025). Investment portfolio optimization with supervised learning and attention mechanism. *Egyptian Informatics Journal*, 32, 100839.
