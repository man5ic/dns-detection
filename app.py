"""
app.py — Flask Web UI for DNS Tunneling & Botnet Detection
Run:  python app.py
Open: http://127.0.0.1:5000
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify
from utils import extract_features

app = Flask(__name__)

MODEL_PATH  = "models/rf_model.joblib"
SCALER_PATH = "models/scaler.joblib"

FEATURES = ["domain_length","num_subdomains","entropy","query_frequency",
            "digit_count","special_char_count","longest_label_len"]

model = scaler = None

def load_model():
    global model, scaler
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return True
    return False

with app.app_context():
    load_model()

@app.route("/")
def index():
    return render_template("index.html", model_ready=(model is not None))

@app.route("/predict", methods=["POST"])
def predict():
    domain = request.form.get("domain", "").strip()
    if not domain:
        return jsonify({"error": "Please enter a domain name."}), 400
    if model is None and not load_model():
        return jsonify({"error": "Model not found. Run train_model.py first."}), 503
    try:
        feats  = extract_features(domain)
        X      = np.array([feats[f] for f in FEATURES]).reshape(1, -1)
        X_sc   = scaler.transform(X)
        pred   = int(model.predict(X_sc)[0])
        proba  = model.predict_proba(X_sc)[0]
        conf   = round(float(proba[pred]) * 100, 2)
        label  = "Malicious" if pred == 1 else "Normal"
        return jsonify({
            "domain": domain, "prediction": label,
            "confidence": conf,
            "verdict_class": "malicious" if pred == 1 else "normal",
            "features": {
                "Domain Length":    feats["domain_length"],
                "Subdomains":       feats["num_subdomains"],
                "Entropy":          feats["entropy"],
                "Query Frequency":  feats["query_frequency"],
                "Digit Count":      feats["digit_count"],
                "Special Chars":    feats["special_char_count"],
                "Longest Label":    feats["longest_label_len"],
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/samples")
def samples():
    return jsonify([
        {"domain": "google.com",                                      "expected": "Normal"},
        {"domain": "mail.yahoo.com",                                  "expected": "Normal"},
        {"domain": "cdn.cloudflare.net",                              "expected": "Normal"},
        {"domain": "dGhpcyBpcyBhIHRlc3Q.tunnel.xyz",                 "expected": "Malicious"},
        {"domain": "a1b2c3defghijklmnopqrstuvwxyz1234567890.evil.com","expected": "Malicious"},
        {"domain": "sub1.sub2.sub3.sub4.botnet.ru",                  "expected": "Malicious"},
    ])

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
