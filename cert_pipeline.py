"""
CERT r4.2 insider threat pipeline
=================================
Step 1  features : raw CERT logs  -> one row per user per day (user-day features + label)
Step 2  evaluate : user-day table -> IF, LOF, OC-SVM, Autoencoder scores + metrics (Tables 1 and 2)

Folder layout expected (after unpacking r4.2.tar.bz2 and answers.tar.bz2):
    data/r4.2/logon.csv, device.csv, file.csv, email.csv, http.csv, LDAP/*.csv
    data/answers/insiders.csv, data/answers/r4.2-1/..., r4.2-2/..., r4.2-3/...

Usage:
    python cert_pipeline.py features --data data/r4.2 --answers data/answers --out userdays.csv
    python cert_pipeline.py evaluate --table userdays.csv --out results

In PyCharm you can simply press Run: with no arguments the script installs what it needs,
then runs both steps using the default folders above.
"""
import argparse
import glob
import importlib.util
import os
import subprocess
import sys


# ----------------------------------------------------------------------------------------
# Step 0: install prerequisites into the Python that is running this script (PyCharm's)
# ----------------------------------------------------------------------------------------
REQUIRED = {"pandas": "pandas", "numpy": "numpy", "sklearn": "scikit-learn"}


def install_prerequisites():
    missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print("Installing missing packages:", ", ".join(missing))
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    except subprocess.CalledProcessError:
        sys.exit("Automatic install failed. In PyCharm open Settings > Project > Python Interpreter, "
                 "click +, and install: " + ", ".join(missing))
    print("Done.\n")


install_prerequisites()

import numpy as np   # noqa: E402  (imported after the install check on purpose)
import pandas as pd  # noqa: E402

DATE_FMT = "%m/%d/%Y %H:%M:%S"
WORK_START, WORK_END = 8, 18          # office hours 08:00-18:00
INTERNAL_DOMAIN = "dtaa.com"          # the simulated company's email domain
JOB_SITES = ["job", "career", "indeed", "monster", "linkedin", "hire", "recruit"]
CLOUD_SITES = ["dropbox", "drive.google", "box.com", "wikileaks", "mega", "onedrive", "4shared"]
CHUNK = 1_000_000                     # rows per chunk for the big files


# ----------------------------------------------------------------------------------------
# Step 1: feature extraction
# ----------------------------------------------------------------------------------------
def read_chunks(path, usecols):
    """Read a big CERT csv in chunks, adding 'day' and 'after_hours' columns."""
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNK):
        t = pd.to_datetime(chunk["date"], format=DATE_FMT)
        chunk["day"] = t.dt.normalize()
        chunk["after_hours"] = ((t.dt.hour < WORK_START) | (t.dt.hour >= WORK_END)).astype(int)
        yield chunk


def sum_chunks(parts):
    """Combine per-chunk aggregates into one user-day table."""
    return pd.concat(parts).groupby(["user", "day"]).sum()


def logon_features(data):
    print("  logon.csv ...")
    df = pd.concat(read_chunks(os.path.join(data, "logon.csv"),
                               ["date", "user", "pc", "activity"]))
    # A user's 'own' PC = the PC they log on to most often
    logons = df[df["activity"] == "Logon"]
    own_pc = logons.groupby("user")["pc"].agg(lambda s: s.value_counts().index[0])
    logons = logons.assign(other_pc=(logons["pc"] != logons["user"].map(own_pc)).astype(int))
    return logons.groupby(["user", "day"]).agg(
        logon_n=("pc", "size"),
        logon_after_hours=("after_hours", "sum"),
        logon_other_pc=("other_pc", "sum"),
    )


def device_features(data):
    print("  device.csv ...")
    parts = []
    for c in read_chunks(os.path.join(data, "device.csv"), ["date", "user", "activity"]):
        c = c[c["activity"] == "Connect"]
        parts.append(c.groupby(["user", "day"]).agg(
            usb_n=("activity", "size"), usb_after_hours=("after_hours", "sum")))
    return sum_chunks(parts)


def file_features(data):
    print("  file.csv ...")
    parts = []
    for c in read_chunks(os.path.join(data, "file.csv"), ["date", "user", "filename"]):
        ext = c["filename"].astype(str).str.lower().str.extract(r"\.([a-z0-9]+)$")[0]
        c["exe_zip"] = ext.isin(["exe", "zip"]).astype(int)
        parts.append(c.groupby(["user", "day"]).agg(
            file_n=("filename", "size"), file_exe_zip=("exe_zip", "sum"),
            file_after_hours=("after_hours", "sum")))
    out = sum_chunks(parts)
    out["file_exe_zip_share"] = out["file_exe_zip"] / out["file_n"].clip(lower=1)
    return out.drop(columns="file_exe_zip")


def email_features(data):
    print("  email.csv ...")
    parts = []
    cols = {"date", "user", "to", "cc", "bcc", "size", "attachments", "activity"}
    for c in read_chunks(os.path.join(data, "email.csv"), lambda col: col in cols):
        if "activity" in c.columns:  # r5.x and later also log emails viewed; keep only emails sent
            c = c[c["activity"].astype(str).str.lower() == "send"]
        rcpt = (c["to"].fillna("") + ";" + c["cc"].fillna("") + ";" + c["bcc"].fillna(""))
        c["external_rcpt"] = rcpt.apply(
            lambda s: sum(1 for a in s.split(";") if a and not a.lower().endswith(INTERNAL_DOMAIN)))
        att = pd.to_numeric(c["attachments"], errors="coerce")
        if att.isna().all():  # r5.x and later list attachment file names instead of a count
            att = c["attachments"].fillna("").astype(str).apply(lambda s: sum(1 for a in s.split(";") if a.strip()))
        c["attachments"] = att.fillna(0)
        parts.append(c.groupby(["user", "day"]).agg(
            email_n=("size", "size"), email_external_rcpt=("external_rcpt", "sum"),
            email_attachments=("attachments", "sum"), email_size=("size", "sum"),
            email_after_hours=("after_hours", "sum")))
    return sum_chunks(parts)


def http_features(data):
    print("  http.csv (largest file, takes a while) ...")
    parts = []
    job = "|".join(JOB_SITES)
    cloud = "|".join(CLOUD_SITES).replace(".", r"\.")
    for i, c in enumerate(read_chunks(os.path.join(data, "http.csv"), ["date", "user", "url"])):
        url = c["url"].astype(str).str.lower()
        c["job"] = url.str.contains(job, regex=True).astype(int)
        c["cloud"] = url.str.contains(cloud, regex=True).astype(int)
        parts.append(c.groupby(["user", "day"]).agg(
            http_n=("url", "size"), http_job=("job", "sum"), http_cloud=("cloud", "sum"),
            http_after_hours=("after_hours", "sum")))
        if (i + 1) % 10 == 0:
            print(f"    {(i + 1) * CHUNK:,} rows done")
    return sum_chunks(parts)


def role_table(data):
    """Most recent role per user from the monthly LDAP snapshots."""
    files = sorted(glob.glob(os.path.join(data, "LDAP", "*.csv")))
    if not files:
        return None
    ldap = pd.read_csv(files[-1], usecols=["user_id", "role"])
    return ldap.rename(columns={"user_id": "user"}).set_index("user")["role"]


def malicious_userdays(answers, release="r4.2"):
    """Set of (user, day) pairs marked malicious in the answer key for one release (e.g. r4.2, r5.2)."""
    bad = set()
    for f in glob.glob(os.path.join(answers, f"{release}-*", "*.csv")):
        # Each line: event type, id, date, user, pc, ...  (lines have different lengths)
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) < 4:
                    continue
                try:
                    day = pd.to_datetime(parts[2], format=DATE_FMT).normalize()
                except ValueError:
                    continue
                bad.add((parts[3], day))
    if not bad:
        raise SystemExit(f"No {release} answer files found under {answers}. Check the folder name.")
    return bad


def build_features(args):
    print("Reading logs from", args.data)
    tables = [logon_features(args.data), device_features(args.data), file_features(args.data),
              email_features(args.data), http_features(args.data)]
    df = pd.concat(tables, axis=1).fillna(0).reset_index()

    df["weekday"] = (df["day"].dt.day_of_week < 5).astype(int)
    roles = role_table(args.data)
    if roles is not None:
        df = df.join(pd.get_dummies(df["user"].map(roles), prefix="role", dtype=int))

    bad = malicious_userdays(args.answers, os.path.basename(os.path.normpath(args.data)))
    df["label"] = [int((u, d) in bad) for u, d in zip(df["user"], df["day"])]

    df.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}: {len(df):,} user-days, {df['user'].nunique()} users, "
          f"{df['label'].sum()} malicious user-days "
          f"({df[df.label == 1]['user'].nunique()} user accounts with malicious activity)")


# ----------------------------------------------------------------------------------------
# Step 2: models and evaluation
# ----------------------------------------------------------------------------------------
def recall_at_k_per_day(days, scores, labels, k):
    """Share of malicious user-days caught if an analyst reviews the top-k alerts each day."""
    d = pd.DataFrame({"day": days, "s": scores, "y": labels})
    top = d.sort_values("s", ascending=False).groupby("day").head(k)
    return top["y"].sum() / max(d["y"].sum(), 1)


def per_user_z(users_tr, s_tr, users_te, s_te):
    """Turn test scores into z-scores against each user's own training-period scores."""
    stats = pd.DataFrame({"u": users_tr, "s": s_tr}).groupby("u")["s"].agg(["mean", "std"])
    mu = pd.Series(users_te).map(stats["mean"]).fillna(np.mean(s_tr)).values
    sd = pd.Series(users_te).map(stats["std"]).fillna(np.std(s_tr)).replace(0, 1e-6).values
    return (s_te - mu) / sd


def make_models(seed, n_train):
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    from sklearn.neural_network import MLPRegressor

    class AE:  # autoencoder: score = reconstruction error
        def __init__(self):
            self.m = MLPRegressor(hidden_layer_sizes=(64, 32, 8, 32, 64), activation="relu",
                                  learning_rate_init=1e-3, max_iter=50, early_stopping=True,
                                  random_state=seed)
        def fit(self, X):
            self.m.fit(X, X); return self
        def score(self, X):
            return ((X - self.m.predict(X)) ** 2).sum(axis=1)

    class SK:  # wrap sklearn detectors so higher score = more anomalous
        def __init__(self, m, sub=None):
            self.m, self.sub = m, sub
        def fit(self, X):
            if self.sub and len(X) > self.sub:  # OC-SVM / LOF are slow on large data
                X = X[np.random.default_rng(seed).choice(len(X), self.sub, replace=False)]
            self.m.fit(X); return self
        def score(self, X):
            return -self.m.score_samples(X)

    return {
        "Isolation Forest": SK(IsolationForest(n_estimators=300, random_state=seed)),
        "LOF": SK(LocalOutlierFactor(n_neighbors=20, novelty=True), sub=50_000),
        "One-Class SVM": SK(OneClassSVM(kernel="rbf", nu=0.05), sub=20_000),
        "Autoencoder": AE(),
    }


def evaluate(args):
    from sklearn.metrics import average_precision_score, roc_auc_score

    df = pd.read_csv(args.table, parse_dates=["day"]).sort_values("day")
    feats = [c for c in df.columns if c not in ("user", "day", "label")]

    # Chronological split: first 50% train, next 10% validation, last 40% test
    days = np.sort(df["day"].unique())
    t1, t2 = days[int(len(days) * 0.5)], days[int(len(days) * 0.6)]
    tr, te = df[df["day"] < t1], df[df["day"] >= t2]
    print(f"Train {len(tr):,} rows ({tr.label.sum()} malicious) | "
          f"Test {len(te):,} rows ({te.label.sum()} malicious)")

    # log-transform counts, standardise on training statistics only
    Xtr, Xte = np.log1p(tr[feats].clip(lower=0).values), np.log1p(te[feats].clip(lower=0).values)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    rows = []
    for seed in range(args.seeds):
        for name, model in make_models(seed, len(Xtr)).items():
            print(f"  seed {seed}  {name} ...")
            model.fit(Xtr)
            s_te, s_tr = model.score(Xte), model.score(Xtr)
            for variant, s in [("global", s_te),
                               ("per-user", per_user_z(tr.user.values, s_tr, te.user.values, s_te))]:
                rows.append({
                    "model": name, "variant": variant, "seed": seed,
                    "ROC-AUC": roc_auc_score(te.label, s),
                    "PR-AUC": average_precision_score(te.label, s),
                    **{f"Recall@{k}/day": recall_at_k_per_day(te.day.values, s, te.label.values, k)
                       for k in (5, 10, 20)},
                })

    os.makedirs(args.out, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "all_runs.csv"), index=False)

    metrics = ["ROC-AUC", "PR-AUC", "Recall@5/day", "Recall@10/day", "Recall@20/day"]
    g = res[res.variant == "global"].groupby("model")[metrics]
    table1 = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    table1.to_csv(os.path.join(args.out, "table1_detection.csv"))

    pr = res.groupby(["model", "variant"])["PR-AUC"].mean().unstack()
    pr["change"] = pr["per-user"] - pr["global"]
    pr.round(3).to_csv(os.path.join(args.out, "table2_per_user.csv"))

    print("\nTable 1 (test period, mean ± std over seeds)\n", table1.to_string())
    print("\nTable 2 (PR-AUC, global vs per-user)\n", pr.round(3).to_string())


# ----------------------------------------------------------------------------------------
if __name__ == "__main__":
    import platform
    import time
    _start = time.time()
    print(f"Computer: {platform.processor() or platform.machine()} | {os.cpu_count()} logical cores | "
          f"{platform.system()} {platform.release()}")
    import atexit
    atexit.register(lambda: print(f"\nTotal runtime: {(time.time() - _start) / 60:.1f} minutes"))

    if len(sys.argv) == 1:  # pressed Run with no arguments: every release folder found in data/
        here = os.path.dirname(os.path.abspath(__file__))
        releases = sorted(d for d in os.listdir(os.path.join(here, "data"))
                          if d.startswith("r") and os.path.isdir(os.path.join(here, "data", d)))
        for rel in releases:
            print(f"\n==================== {rel} ====================")
            table = os.path.join(here, f"userdays_{rel}.csv")
            results = os.path.join(here, f"results_{rel}")
            if rel == "r4.2" and os.path.exists(os.path.join(here, "userdays.csv")):  # first run's names
                table, results = os.path.join(here, "userdays.csv"), os.path.join(here, "results")
            if not os.path.exists(table):
                build_features(argparse.Namespace(data=os.path.join(here, "data", rel),
                                                  answers=os.path.join(here, "data", "answers"), out=table))
            else:
                print(f"{table} already exists, skipping step 1 (delete it to rebuild).")
            if os.path.exists(os.path.join(results, "all_runs.csv")):
                print(f"{results} already has results, skipping step 2 (delete the folder to re-run).")
                continue
            evaluate(argparse.Namespace(table=table, out=results, seeds=5))
        sys.exit(0)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--data", required=True, help="folder with logon.csv, http.csv, ... (r4.2)")
    f.add_argument("--answers", required=True, help="unpacked answers folder")
    f.add_argument("--out", default="userdays.csv")
    e = sub.add_parser("evaluate")
    e.add_argument("--table", default="userdays.csv")
    e.add_argument("--out", default="results")
    e.add_argument("--seeds", type=int, default=5)
    a = p.parse_args()
    build_features(a) if a.cmd == "features" else evaluate(a)
