!pip install catboost
!pip install shap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error,r2_score


np.random.seed(42)
n = 100000

records = []

for _ in range(n):

    g1 = np.clip(np.random.normal(0.75, 0.15), 0, 1)
    g2 = np.random.randint(0, 12)
    g3 = np.random.uniform(-0.15, 0.25)

    u1 = np.random.randint(20000, 180000)
    u2 = np.random.uniform(0.6, 1.8)
    u3 = np.random.randint(10, 90)
    u4 = np.random.uniform(0.1, 0.9)

    e1 = np.random.randint(5, 45)
    e2 = np.random.uniform(-0.15, 0.25)

    f = 1 if (u4 > 0.75 and g2 > 8) else 0

    s = 500

    s += g1 * 140
    s -= g2 * 6
    s += g3 * 80

    s += u1 / 3500
    s += u2 * 40
    s += u3 * 1.2
    s -= u4 * 100

    s += e1 * 1.5
    s += e2 * 60

    if g1 > 0.8 and u2 > 1.4:
        s += 50

    if u4 > 0.7 and u2 < 1.0:
        s -= 60

    if g3 > 0.12 and u3 > 60:
        s += 40

    if f == 1:
        s -= 150

    s += np.random.normal(0, 20)

    s = int(np.clip(s, 300, 900))

    if s >= 750:
        r = "Low"
    elif s >= 600:
        r = "Medium"
    else:
        r = "High"

    records.append([g1, g2, g3, u1, u2, u3, u4, e1, e2, f, s, r])

cols = [
    "gst_consistency",
    "gst_delay",
    "invoice_growth",
    "avg_upi_inflow",
    "inflow_outflow_ratio",
    "transaction_frequency",
    "cashflow_volatility",
    "shipment_rate",
    "business_growth",
    "fraud_flag",
    "credit_score",
    "risk_band"
]

df = pd.DataFrame(records, columns=cols)

df["gst_income_interaction"] = df["gst_consistency"] * df["inflow_outflow_ratio"]
df["risk_interaction"] = df["cashflow_volatility"] * df["fraud_flag"]

df.index
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True,inplace=True)
df.index

from re import X
#train test split
X=df.drop(['credit_score','risk_band'],axis=1)
y=df['credit_score']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#fit model
model=CatBoostRegressor(iterations=1000,learning_rate=0.05,depth=6)
model.fit(X_train,y_train,eval_set=(X_test,y_test),verbose=100)

y_pred=model.predict(X_test)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print('MSE:',mse)
print('R2:',r2)


def get_base_features(gstin):
    seed = sum(ord(c) for c in gstin)
    rng = np.random.default_rng(seed)

    return {
        "gst_consistency": np.clip(rng.normal(0.75, 0.2), 0, 1),
        "gst_delay": rng.integers(0, 15),
        "invoice_growth": rng.uniform(-0.2, 0.3),
        "avg_upi_inflow": rng.integers(10000, 200000),
        "inflow_outflow_ratio": rng.uniform(0.5, 2.0),
        "transaction_frequency": rng.integers(5, 100),
        "cashflow_volatility": rng.uniform(0.1, 1.0),
        "shipment_rate": rng.integers(0, 50),
        "business_growth": rng.uniform(-0.2, 0.3),
        "fraud_flag": rng.choice([0, 1], p=[0.9, 0.1])
    }

import datetime

def get_time_seed():
    now = datetime.datetime.now()
    return int(now.strftime("%Y%m%d"))

def simulate_live_features(base, gstin):
    seed = sum(ord(c) for c in gstin) + get_time_seed()
    rng = np.random.default_rng(seed)

    live = base.copy()

    live["avg_upi_inflow"] *= rng.uniform(0.95, 1.05)
    live["transaction_frequency"] += rng.integers(-3, 3)

    live["invoice_growth"] += rng.normal(0, 0.02)
    live["inflow_outflow_ratio"] += rng.normal(0, 0.05)
    live["cashflow_volatility"] += rng.normal(0, 0.03)

    if rng.random() < 0.1:
        live["avg_upi_inflow"] *= rng.uniform(0.7, 0.9)
        live["cashflow_volatility"] += 0.2

    live["cashflow_volatility"] = np.clip(live["cashflow_volatility"], 0, 1)
    live["inflow_outflow_ratio"] = np.clip(live["inflow_outflow_ratio"], 0, 3)

    return live

def predict_from_gstin(model, gstin):
    base = get_base_features(gstin)
    live = simulate_live_features(base, gstin)

    df_live = pd.DataFrame([live])
    score = int(model.predict(df_live)[0])

    return score, live

sample_prediction=model.predict(X_test.iloc[0].values.reshape(1,-1))
print('sample features/input:\n',X_test.iloc[0])
print('Sample Prediction:',sample_prediction)


reason_map = {
    "gst_consistency": lambda x: (
        "Excellent GST compliance improves creditworthiness" if x > 0.85 else
        "Moderate GST compliance indicates average reliability" if x > 0.65 else
        "Poor GST compliance reduces trustworthiness"
    ),

    "gst_delay": lambda x: (
        "Timely GST filings indicate strong discipline" if x <= 2 else
        "Occasional GST delays slightly affect reliability" if x <= 8 else
        "Frequent GST filing delays reduce reliability"
    ),

    "avg_upi_inflow": lambda x: (
        "Very strong UPI inflow indicates high business activity" if x > 150000 else
        "Stable UPI inflow supports steady operations" if x > 70000 else
        "Low UPI inflow suggests weak revenue generation"
    ),

    "cashflow_volatility": lambda x: (
        "Stable cash flow indicates low financial risk" if x < 0.3 else
        "Moderate cash flow variation is manageable" if x < 0.7 else
        "High cash flow volatility increases financial risk"
    ),

    "invoice_growth": lambda x: (
        "Strong sales growth boosts business outlook" if x > 0.15 else
        "Positive sales growth supports stability" if x > 0 else
        "Declining sales trend impacts business stability"
    ),

    "transaction_frequency": lambda x: (
        "High transaction activity indicates strong demand" if x > 70 else
        "Moderate transaction activity shows steady business" if x > 30 else
        "Low transaction activity indicates limited business operations"
    ),

    "inflow_outflow_ratio": lambda x: (
        "Healthy inflow-outflow balance indicates profitability" if x > 1.5 else
        "Balanced cash flow supports business stability" if x > 0.8 else
        "Poor cash flow balance raises financial concerns"
    ),

    "shipment_rate": lambda x: (
        "Strong shipment activity supports business expansion" if x > 30 else
        "Moderate shipment activity reflects stable operations" if x > 10 else
        "Low shipment activity suggests limited scale"
    ),

    "business_growth": lambda x: (
        "Strong business growth improves future outlook" if x > 0.15 else
        "Stable business growth supports consistency" if x > 0 else
        "Negative growth indicates business decline"
    ),

    "fraud_flag": lambda x: (
        "Potential fraud signals detected, significantly increasing risk"
        if x == 1 else
        "No fraud signals detected, improving trust profile"
    )
}


def generate_reasons(features, shap_values, feature_names):

    shap_vals = shap_values.values[0]
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:7]

    reasons = []

    for i in top_idx:
        feature = feature_names[i]
        value = features[feature]
        impact = shap_vals[i]

        if feature in reason_map:
            text = reason_map[feature](value)
            reasons.append((text, impact))

    #  Separate negative and positive
    negatives = [r for r in reasons if r[1] < 0]
    positives = [r for r in reasons if r[1] > 0]

    #  Order: negatives first for low score
    ordered = negatives + positives

    return [r[0] for r in ordered[:5]]

import shap

explainer = shap.Explainer(model)
print(X.iloc[25])
shap_values = explainer(X.iloc[[25]])

shap.plots.waterfall(shap_values[0])

reasons=generate_reasons(X.iloc[25], shap_values, X.columns)
print("Reasons for Score 2:", reasons)

def recommend_loan(score, features):
    inflow = features["avg_upi_inflow"]
    volatility = features["cashflow_volatility"]
    ratio = features["inflow_outflow_ratio"]
    fraud = features["fraud_flag"]

    base_amount = inflow * 2.5

    if score >= 750:
        score_mult = 1.5
        tenure = "36 months"
    elif score >= 650:
        score_mult = 1.2
        tenure = "24 months"
    elif score >= 550:
        score_mult = 0.8
        tenure = "18 months"
    else:
        score_mult = 0.5
        tenure = "12 months"

    if volatility > 0.7:
        stability_mult = 0.6
    elif volatility > 0.4:
        stability_mult = 0.8
    else:
        stability_mult = 1.0

    if ratio < 0.8:
        ratio_mult = 0.7
    elif ratio > 1.5:
        ratio_mult = 1.1
    else:
        ratio_mult = 1.0

    fraud_mult = 0.4 if fraud == 1 else 1.0

    amount = base_amount * score_mult * stability_mult * ratio_mult * fraud_mult

    amount = max(50000, min(int(amount), 2000000))

    return amount, tenure
