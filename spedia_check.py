"""Same protocol as cert_pipeline.py, applied to the SPEDIA dataset (human users only)."""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, average_precision_score

src = sys.argv[1]
d = pd.read_csv(src)
d["t"] = pd.to_datetime(d["Timestamp"])
d["day"] = d["t"].dt.normalize()
d["ah"] = ((d["t"].dt.hour < 8) | (d["t"].dt.hour >= 18)).astype(int)

HUMANS = ["camilo", "irene", "humberto", "olaya"]   # real people with all 25 days; system accounts excluded
d = d[d["User"].isin(HUMANS)]

def ext(s):
    return sum(1 for a in str(s).split(";") if a and "@" in a and not a.lower().endswith("dtaa.com"))
def natt(s):
    return 0 if pd.isna(s) or str(s).strip() == "" else len([a for a in str(s).split(";") if a.strip()])

d["ext_rcpt"] = np.where(d["Action"] == "Email sent", (d["To"].fillna("") + ";" + d["Cc"].fillna("") + ";" + d["Bcc"].fillna("")).map(ext), 0)
d["att"] = np.where(d["Action"] == "Email sent", d["Attachments"].map(natt), 0)
feat = {
    "logon_n": d["Action"] == "Login", "logon_failed": d["Action"] == "Login Failed",
    "logon_after_hours": (d["Action"] == "Login") & (d["ah"] == 1),
    "usb_n": d["Action"] == "Connect", "usb_after_hours": (d["Action"] == "Connect") & (d["ah"] == 1),
    "file_accessed": d["Action"] == "File accessed", "file_changed": d["Action"].isin(["File modified", "File added", "File deleted"]),
    "file_after_hours": (d["Activity"] == "file") & (d["ah"] == 1),
    "email_n": d["Action"] == "Email sent", "email_after_hours": (d["Action"] == "Email sent") & (d["ah"] == 1),
    "http_n": d["Activity"] == "http", "http_after_hours": (d["Activity"] == "http") & (d["ah"] == 1),
    "command_n": d["Activity"] == "command", "command_after_hours": (d["Activity"] == "command") & (d["ah"] == 1),
}
for k, v in feat.items():
    d[k] = v.astype(int)
cols = list(feat) + ["ext_rcpt", "att"]
ud = d.groupby(["User", "day"]).agg({**{c: "sum" for c in cols}, "Anomaly": "max"}).reset_index().rename(columns={"Anomaly": "label"})

days = np.sort(ud["day"].unique())
t1, t2 = days[int(len(days) * 0.5)], days[int(len(days) * 0.6)]
tr, te = ud[ud["day"] < t1], ud[ud["day"] >= t2]
print(f"user-days {len(ud)} ({ud.label.sum()} malicious) | train {len(tr)} ({tr.label.sum()}) | test {len(te)} ({te.label.sum()}), chance PR-AUC {te.label.mean():.3f}")

Xtr, Xte = np.log1p(tr[cols].values), np.log1p(te[cols].values)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

def per_user(s_tr, s_te):
    st = pd.DataFrame({"u": tr.User.values, "s": s_tr}).groupby("u")["s"].agg(["mean", "std"])
    return (s_te - te.User.map(st["mean"]).values) / te.User.map(st["std"]).replace(0, 1e-6).values

rows = []
for seed in range(5):
    models = {
        "Isolation Forest": IsolationForest(n_estimators=300, random_state=seed),
        "LOF": LocalOutlierFactor(n_neighbors=10, novelty=True),
        "One-Class SVM": OneClassSVM(kernel="rbf", nu=0.05),
        "Autoencoder": MLPRegressor(hidden_layer_sizes=(64, 32, 8, 32, 64), max_iter=500, random_state=seed),
    }
    for name, m in models.items():
        if name == "Autoencoder":
            m.fit(Xtr, Xtr)
            sc = lambda X: ((X - m.predict(X)) ** 2).sum(1)
        else:
            m.fit(Xtr)
            sc = lambda X: -m.score_samples(X)
        s_tr, s_te = sc(Xtr), sc(Xte)
        for v, s in [("global", s_te), ("per-user", per_user(s_tr, s_te))]:
            rows.append({"model": name, "variant": v, "seed": seed,
                         "ROC-AUC": roc_auc_score(te.label, s), "PR-AUC": average_precision_score(te.label, s)})
r = pd.DataFrame(rows)
r.to_csv("spedia_runs.csv", index=False)
print(r.groupby(["model", "variant"])[["ROC-AUC", "PR-AUC"]].agg(["mean", "std"]).round(3).to_string())
print(te.groupby("User")["label"].agg(["size", "sum"]))
