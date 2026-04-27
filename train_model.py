"""
train_model.py  –  Hybrid ML Pipeline
Phase 1: Synthetic DNS data → train + evaluate → "Synthetic Results"
Phase 2: CTU-13 real binetflow data → train + evaluate → "Real Data Results"
Both results saved in model_results.xlsx with full charts.
"""

import os, warnings
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from generate_dataset import create_dataset

warnings.filterwarnings("ignore")

# Paths
SYNTHETIC_CSV = "dataset/dns_data.csv"
REAL_CSV      = "dataset/ctu13_sample.csv"
MODEL_PATH    = "models/rf_model.joblib"
MODEL_REAL    = "models/rf_real.joblib"
SCALER_PATH   = "models/scaler.joblib"
SCALER_REAL   = "models/scaler_real.joblib"
EXCEL_PATH    = "model_results.xlsx"

SYNTH_FEATURES = ["domain_length","num_subdomains","entropy","query_frequency",
                   "digit_count","special_char_count","longest_label_len"]
REAL_FEATURES  = ["Dur","SrcBytes","DstBytes","TotPkts","TotBytes","SrcPkts","DstPkts"]

# Excel styles
DARK   = PatternFill("solid", start_color="1F3864", end_color="1F3864")
ALT    = PatternFill("solid", start_color="D9E1F2", end_color="D9E1F2")
WHITE  = PatternFill("solid", start_color="FFFFFF", end_color="FFFFFF")
GREEN  = PatternFill("solid", start_color="E2EFDA", end_color="E2EFDA")
AMBER  = PatternFill("solid", start_color="FFF2CC", end_color="FFF2CC")
RED    = PatternFill("solid", start_color="FCE4D6", end_color="FCE4D6")
TEAL   = PatternFill("solid", start_color="DDEBF7", end_color="DDEBF7")
HF     = Font(name="Arial", bold=True, color="FFFFFF", size=11)
TF     = Font(name="Arial", bold=True, color="1F3864", size=13)
BF     = Font(name="Arial", size=10)
CTR    = Alignment(horizontal="center", vertical="center", wrap_text=True)
THIN   = Side(style="thin", color="BFBFBF")
BDR    = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

def mfill(v):
    if v >= 0.90: return GREEN
    if v >= 0.75: return AMBER
    return RED

def hdr(ws, row, nc, fill=None):
    for c in range(1, nc+1):
        cell = ws.cell(row=row, column=c)
        cell.fill = fill or DARK; cell.font = HF
        cell.alignment = CTR; cell.border = BDR

def dat(ws, row, nc, alt=False):
    for c in range(1, nc+1):
        cell = ws.cell(row=row, column=c)
        cell.fill = ALT if alt else WHITE
        cell.font = BF; cell.alignment = CTR; cell.border = BDR

def auto_w(ws, extra=4):
    for col in ws.columns:
        mx = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(mx+extra, 55)

def title(ws, text, nc, row=1):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=nc)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = TF; cell.alignment = CTR
    ws.row_dimensions[row].height = 28

def evaluate(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    tn,fp,fn,tp = cm.ravel()
    return {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "tp":int(tp),"tn":int(tn),"fp":int(fp),"fn":int(fn),
        "y_pred":y_pred,"y_test":y_test,"cm":cm,
        "report": classification_report(y_test, y_pred,
                    target_names=["Normal","Malicious"], zero_division=0),
    }

# ── Phase 1: Synthetic ──────────────────────────────────────────────────────
def phase1():
    print("\n" + "="*55)
    print("  PHASE 1 — Synthetic DNS Dataset")
    print("="*55)
    if not os.path.exists(SYNTHETIC_CSV):
        create_dataset(SYNTHETIC_CSV)
    df = pd.read_csv(SYNTHETIC_CSV)
    print(f"[✓] {df.shape[0]} rows loaded")

    X = df[SYNTH_FEATURES].values
    y = df["label"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr); X_te = sc.transform(X_te)

    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    r = evaluate(clf, X_te, y_te)
    r["feature_names"]   = SYNTH_FEATURES
    r["feature_imports"] = clf.feature_importances_

    print(f"  Accuracy:{r['accuracy']:.4f}  Precision:{r['precision']:.4f}  "
          f"Recall:{r['recall']:.4f}  F1:{r['f1']:.4f}")
    print(r["report"])

    joblib.dump(clf, MODEL_PATH); joblib.dump(sc, SCALER_PATH)
    print(f"[✓] {MODEL_PATH}  |  {SCALER_PATH}")
    return r

# ── Phase 2: Real CTU-13 ────────────────────────────────────────────────────
def phase2():
    print("\n" + "="*55)
    print("  PHASE 2 — CTU-13 Real Dataset")
    print("="*55)
    if not os.path.exists(REAL_CSV):
        print(f"[!] {REAL_CSV} not found — skipping."); return None

    df = pd.read_csv(REAL_CSV, nrows=15000, low_memory=False)
    print(f"[✓] {df.shape[0]} rows loaded from CTU-13")

    drop_cols = ["SrcAddr","DstAddr","Sport","Dport","State","StartTime","LastTime",
                 "Proto","sTos","dTos","SrcWin","DstWin","sHops","dHops","sTtl","dTtl",
                 "TcpRtt","SynAck","AckDat","SAppBytes","DAppBytes","TotAppByte",
                 "Rate","SrcRate","DstRate"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Label: 1 = botnet, 0 = normal/background
    df["label"] = df["Label"].str.lower().apply(lambda s: 1 if "botnet" in s else 0)
    df.drop(columns=["Label"], inplace=True)

    avail = [f for f in REAL_FEATURES if f in df.columns]
    print(f"[✓] Features used: {avail}")
    df = df[avail + ["label"]].replace([np.inf, -np.inf], np.nan).dropna()

    counts = df["label"].value_counts()
    print(f"[✓] Normal:{counts.get(0,0)}  Malicious:{counts.get(1,0)}")
    if counts.get(1, 0) == 0:
        print("[!] No malicious samples — cannot train binary classifier."); return None

    X = df[avail].values; y = df["label"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr); X_te = sc.transform(X_te)

    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    r = evaluate(clf, X_te, y_te)
    r["feature_names"]   = avail
    r["feature_imports"] = clf.feature_importances_

    print(f"  Accuracy:{r['accuracy']:.4f}  Precision:{r['precision']:.4f}  "
          f"Recall:{r['recall']:.4f}  F1:{r['f1']:.4f}")
    print(r["report"])

    joblib.dump(clf, MODEL_REAL); joblib.dump(sc, SCALER_REAL)
    print(f"[✓] {MODEL_REAL}  |  {SCALER_REAL}")
    return r

# ── Charts ──────────────────────────────────────────────────────────────────
def fi_chart(importances, names, path, title_str):
    idx = np.argsort(importances)[::-1]
    n   = [names[i] for i in idx]; v = importances[idx]
    colors = plt.cm.Blues(np.linspace(0.35, 0.85, len(n)))
    fig, ax = plt.subplots(figsize=(9,5))
    bars = ax.barh(n[::-1], v[::-1], color=colors[::-1])
    for bar, val in zip(bars, v[::-1]):
        ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Importance Score",fontsize=11)
    ax.set_title(title_str,fontsize=12,fontweight="bold")
    ax.set_xlim(0, max(v)*1.20)
    plt.tight_layout(); plt.savefig(path,dpi=150); plt.close()
    print(f"[✓] {path}")

def cm_chart(cm, path, title_str):
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",
                xticklabels=["Normal","Malicious"],
                yticklabels=["Normal","Malicious"],
                ax=ax,linewidths=0.5)
    ax.set_xlabel("Predicted",fontsize=11); ax.set_ylabel("Actual",fontsize=11)
    ax.set_title(title_str,fontsize=12,fontweight="bold")
    plt.tight_layout(); plt.savefig(path,dpi=150); plt.close()
    print(f"[✓] {path}")

def cmp_chart(sr, rr):
    metrics = ["Accuracy","Precision","Recall","F1 Score"]
    sv = [sr["accuracy"],sr["precision"],sr["recall"],sr["f1"]]
    rv = [rr["accuracy"],rr["precision"],rr["recall"],rr["f1"]]
    x = np.arange(len(metrics)); w = 0.35
    fig, ax = plt.subplots(figsize=(9,5))
    b1 = ax.bar(x-w/2, sv, w, label="Synthetic",    color="#4f8ef7", zorder=3)
    b2 = ax.bar(x+w/2, rv, w, label="CTU-13 Real",  color="#22c55e", zorder=3)
    for bar in list(b1)+list(b2):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylim(0,1.12); ax.set_ylabel("Score",fontsize=11)
    ax.set_title("Synthetic vs CTU-13 Real Data — Performance Comparison",
                 fontsize=12, fontweight="bold")
    ax.legend(); ax.yaxis.grid(True,linestyle="--",alpha=0.6); ax.set_axisbelow(True)
    plt.tight_layout(); plt.savefig("static/comparison_chart.png",dpi=150); plt.close()
    print("[✓] static/comparison_chart.png")

# ── Excel ────────────────────────────────────────────────────────────────────
def metrics_sheet(ws, r, ttl, note=""):
    ws.sheet_view.showGridLines = False
    title(ws, ttl, 3, 1)
    if note:
        ws.merge_cells("A2:C2"); c = ws["A2"]
        c.value = note
        c.font  = Font(name="Arial",italic=True,size=9,color="595959")
        c.alignment = CTR
    for col,h in enumerate(["Metric","Value","Interpretation"],1):
        ws.cell(row=3,column=col,value=h)
    hdr(ws,3,3)
    rows=[("Accuracy",r["accuracy"],"Overall fraction of correct predictions"),
          ("Precision",r["precision"],"Of all Malicious predictions, how many are truly malicious"),
          ("Recall",r["recall"],"Of all actual Malicious flows, how many were detected"),
          ("F1 Score",r["f1"],"Harmonic mean of Precision & Recall")]
    for i,(n,v,desc) in enumerate(rows,4):
        ws.cell(row=i,column=1,value=n)
        ws.cell(row=i,column=2,value=round(v,4))
        ws.cell(row=i,column=3,value=desc)
        dat(ws,i,3,alt=(i%2==0))
        ws.cell(row=i,column=2).fill = mfill(v)
    ws.column_dimensions["A"].width=16
    ws.column_dimensions["B"].width=12
    ws.column_dimensions["C"].width=52

def cm_sheet(ws, r, ttl):
    ws.sheet_view.showGridLines = False
    title(ws, ttl, 3)
    for col,h in enumerate(["Metric","Value","Meaning"],1):
        ws.cell(row=2,column=col,value=h)
    hdr(ws,2,3)
    rows=[("True Positives (TP)",r["tp"],"Malicious → correctly predicted Malicious"),
          ("True Negatives (TN)",r["tn"],"Normal → correctly predicted Normal"),
          ("False Positives (FP)",r["fp"],"Normal → incorrectly predicted Malicious"),
          ("False Negatives (FN)",r["fn"],"Malicious → missed, predicted Normal")]
    for i,(n,v,m) in enumerate(rows,3):
        ws.cell(row=i,column=1,value=n)
        ws.cell(row=i,column=2,value=v)
        ws.cell(row=i,column=3,value=m)
        dat(ws,i,3,alt=(i%2==0))
        f = GREEN if "True" in n else RED
        ws.cell(row=i,column=1).fill=f; ws.cell(row=i,column=2).fill=f
    auto_w(ws)

def pred_sheet(ws, r, ttl, mx=200):
    ws.sheet_view.showGridLines = False
    title(ws, ttl, 4)
    for col,h in enumerate(["#","Actual","Predicted","Correct?"],1):
        ws.cell(row=2,column=col,value=h)
    hdr(ws,2,4)
    lm={0:"Normal",1:"Malicious"}
    for i,(a,p) in enumerate(zip(r["y_test"][:mx],r["y_pred"][:mx]),1):
        ws.cell(row=i+2,column=1,value=i)
        ws.cell(row=i+2,column=2,value=lm.get(int(a),str(a)))
        ws.cell(row=i+2,column=3,value=lm.get(int(p),str(p)))
        ws.cell(row=i+2,column=4,value="✓" if a==p else "✗")
        dat(ws,i+2,4,alt=(i%2==0))
        ws.cell(row=i+2,column=4).fill = GREEN if a==p else RED
    auto_w(ws)

def fi_sheet(ws, r, ttl):
    ws.sheet_view.showGridLines = False
    title(ws, ttl, 3)
    for col,h in enumerate(["Rank","Feature","Importance Score"],1):
        ws.cell(row=2,column=col,value=h)
    hdr(ws,2,3)
    idx = np.argsort(r["feature_imports"])[::-1]
    for rank,i in enumerate(idx,1):
        ws.cell(row=rank+2,column=1,value=rank)
        ws.cell(row=rank+2,column=2,value=r["feature_names"][i])
        ws.cell(row=rank+2,column=3,value=round(float(r["feature_imports"][i]),6))
        dat(ws,rank+2,3,alt=(rank%2==0))
    auto_w(ws)

def cmp_sheet(ws, sr, rr):
    ws.sheet_view.showGridLines = False
    title(ws, "Performance Comparison — Synthetic vs CTU-13 Real Data", 4)
    for col,h in enumerate(["Metric","Synthetic","CTU-13 Real","Δ Difference"],1):
        ws.cell(row=2,column=col,value=h)
    hdr(ws,2,4)
    rows=[("Accuracy",sr["accuracy"],rr["accuracy"]),
          ("Precision",sr["precision"],rr["precision"]),
          ("Recall",sr["recall"],rr["recall"]),
          ("F1 Score",sr["f1"],rr["f1"])]
    for i,(n,sv,rv) in enumerate(rows,3):
        d=round(rv-sv,4)
        ws.cell(row=i,column=1,value=n)
        ws.cell(row=i,column=2,value=round(sv,4))
        ws.cell(row=i,column=3,value=round(rv,4))
        ws.cell(row=i,column=4,value=d)
        dat(ws,i,4,alt=(i%2==0))
        ws.cell(row=i,column=2).fill=mfill(sv)
        ws.cell(row=i,column=3).fill=mfill(rv)
        ws.cell(row=i,column=4).fill=GREEN if d>=0 else RED
    ws.merge_cells("A8:D11")
    c=ws["A8"]
    c.value=("Note: Synthetic model uses DNS domain-name features (entropy, length, subdomains).\n"
             "CTU-13 model uses network-flow features (Dur, SrcBytes, TotPkts, etc.).\n"
             "Features differ between models; each is evaluated on its own data type.\n"
             "The synthetic model powers the Flask UI for domain-name predictions.")
    c.font=Font(name="Arial",size=9,italic=True)
    c.alignment=Alignment(wrap_text=True,vertical="top")
    c.fill=TEAL
    for r2 in range(8,12): ws.row_dimensions[r2].height=16
    auto_w(ws)

def write_excel(sr, rr):
    wb = Workbook()
    # Sheet 1
    ws1=wb.active; ws1.title="Synthetic Results"
    metrics_sheet(ws1, sr, "Synthetic DNS Dataset — Model Metrics",
                  "Trained & tested on 2,000 synthetic DNS domain-name records")
    # Sheet 2
    ws2=wb.create_sheet("Synthetic Conf Matrix")
    cm_sheet(ws2, sr, "Synthetic Data — Confusion Matrix")
    # Sheet 3
    ws3=wb.create_sheet("Synthetic Predictions")
    pred_sheet(ws3, sr, "Synthetic Data — Sample Predictions")
    # Sheet 4
    ws4=wb.create_sheet("Synthetic Feature Imp")
    fi_sheet(ws4, sr, "Synthetic Model — Feature Importance")

    if rr:
        ws5=wb.create_sheet("Real Data Results")
        metrics_sheet(ws5, rr, "CTU-13 Real Network Flow — Model Metrics",
                      "Trained & tested on CTU-13 binetflow records (Dur, SrcBytes, TotPkts, etc.)")
        ws6=wb.create_sheet("Real Data Conf Matrix")
        cm_sheet(ws6, rr, "CTU-13 Real Data — Confusion Matrix")
        ws7=wb.create_sheet("Real Data Predictions")
        pred_sheet(ws7, rr, "CTU-13 — Sample Predictions")
        ws8=wb.create_sheet("Real Feature Importance")
        fi_sheet(ws8, rr, "CTU-13 Model — Feature Importance")
        ws9=wb.create_sheet("Comparison")
        cmp_sheet(ws9, sr, rr)

    wb.save(EXCEL_PATH)
    print(f"[✓] {EXCEL_PATH}")

# ── Entry ────────────────────────────────────────────────────────────────────
def train():
    os.makedirs("models",  exist_ok=True)
    os.makedirs("static",  exist_ok=True)
    os.makedirs("dataset", exist_ok=True)

    sr = phase1()
    fi_chart(sr["feature_imports"], sr["feature_names"],
             "static/feature_importance.png",
             "Synthetic Model — Feature Importance")
    cm_chart(sr["cm"], "static/confusion_matrix.png",
             "Synthetic Data — Confusion Matrix")

    rr = phase2()
    if rr:
        fi_chart(rr["feature_imports"], rr["feature_names"],
                 "static/real_feature_importance.png",
                 "CTU-13 Real Model — Feature Importance")
        cm_chart(rr["cm"], "static/real_confusion_matrix.png",
                 "CTU-13 Real Data — Confusion Matrix")
        cmp_chart(sr, rr)

    write_excel(sr, rr)
    print("\n[✓] All outputs generated.\n")

if __name__ == "__main__":
    train()
