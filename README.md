[README.md](https://github.com/user-attachments/files/36200557/README.md)
# Per-User Baselines for Unsupervised Insider Threat Detection

Code for the article *"Per-User Baselines for Unsupervised Insider Threat Detection"* (Alvin Armein, Universitas Sumatera Utara).

The script turns the raw CERT Insider Threat Test Dataset r4.2 into daily behavioural features per user, then compares four unsupervised detectors (Isolation Forest, Local Outlier Factor, One-Class SVM, autoencoder) with global and per-user scoring on a time-based train/test split.

## Data

The dataset is not included here. Download it from Carnegie Mellon University:
https://doi.org/10.1184/R1/12841247.v1

You need two files: `r4.2.tar.bz2` and `answers.tar.bz2`. Unpack them so the folders look like this:

```
data/
  r4.2/      logon.csv, device.csv, file.csv, email.csv, http.csv, LDAP/
  answers/   insiders.csv, r4.2-1/, r4.2-2/, r4.2-3/
```

## Running

Requires Python 3.10 or later.

```
pip install -r requirements.txt
python cert_pipeline.py
```

With no arguments the script builds `userdays.csv` (about one hour, mostly reading `http.csv`) and then runs all detectors with five seeds. Results are written to `results/`:

- `table1_detection.csv`: detection with global scoring
- `table2_per_user.csv`: global vs per-user PR-AUC
- `all_runs.csv`: every metric for every detector, scoring mode and seed

The two steps can also be run separately:

```
python cert_pipeline.py features --data data/r4.2 --answers data/answers --out userdays.csv
python cert_pipeline.py evaluate --table userdays.csv --out results
```

## SPEDIA check

`spedia_check.py` applies the same protocol to the SPEDIA dataset (real human attacks), using the four human accounts active on all 25 days. Download the annotated log file from https://doi.org/10.5281/zenodo.15525713 and run:

```
python spedia_check.py logs_SPEDIA_annotated_en.csv
```

It prints ROC-AUC and PR-AUC for global and per-user scoring and saves every run to `spedia_runs.csv`.

## Licence

MIT
