# Log generator & anomaly detector

Flask app that **generates** synthetic flow CSV rows and runs **unsupervised** anomaly detection (**Isolation Forest**, **Local Outlier Factor**, or **One-Class SVM**).

## CSV format

**Generate** writes a **header row** first, then data rows. **`label`** is always the last column (`0` = normal, `1` = attack). You can still paste CSV **without** a header for Analyze.

`timestamp,src_ip,src_port,dst_ip,dst_port,ports,protocol,flow_bytes,failed_logins,event,attack_type,label`

- **failed_logins**: non‑negative integer (high on synthetic **bruteforce**, usually **0** for DoS/DDoS, low for normal). Older CSV without this column parses as **`0`**.
- **ports**: shorthand `src_port->dst_port`. Older files without **`ports`** are reconstructed from **`src_port`** / **`dst_port`**.
- **attack_type** / **label**: Feature extraction ignores **`attack_type`** text; **`label`** is used only for the optional **confusion matrix**, not for model scores.

## APIs

- **`GET` `/api/health`** — `{"ok": true, "service": "log-anomaly"}`.
- **`GET` / `POST` `/api/generate_logs`** — `parameters.count`, `anomaly_fraction`, `attack_type`, `profile`, optional `seed`. Returns `text` / `csv` with a **header row** and **`label`** on every data row, plus `records`, `behavior_counts`.
- **`POST` `/api/analyze`** (alias **`/api/analyze_logs`**) — per-line `anomaly` + `score` JSON. CORS is enabled for `/api/*`.
  - **Default (`mode=auto`)** — if the body looks like **flow CSV** (this app’s schema), it uses **network-flow features** (`feature_mode`: `simple_flow_csv`). Otherwise it uses **line-based text** features. Anomalies are **structural** (length, character mix, entropy, tokens, position), not semantic classification.
  - **`mode=flow`** — only flow CSV; **400** if fewer than 10 valid rows.
  - **`mode=generic`** — only line-based text.
  - **`log_format`** (with `mode=generic` or in **auto** after flow fails): `custom` (default), `apache`, `nginx`, or `web_access`. **Apache** / **nginx** use extra features parsed from **combined-style** access lines (`"GET /path HTTP/1.1" status bytes`). **custom** is any one-line-per-event text (syslog, app logs, odd formats).
  - **JSON** body: `logData` (or `logs` / `csv`) as a **string** or **array of lines**; `method` (`isolation_forest` | `local_outlier_factor` | `one_class_svm`, aliases `lof` / `ocsvm`), optional `options` or top-level `contamination` / `n_neighbors` (LOF) / `nu` / `gamma` (One-Class SVM) / `mode` / `log_format`.
  - **Raw body**: entire file as one string (CSV, syslog, or anything with newline-separated events).
  - **Multipart** / **form**: same as before.
  - **Query**: `?method=isolation_forest&contamination=0.1`, `?method=local_outlier_factor&contamination=0.1&n_neighbors=20`, `?method=one_class_svm&nu=0.1&gamma=scale`, plus `mode` / `log_format` as needed.
  - Response includes `feature_mode` and `analysis_mode` so clients know which path ran.
  - **`confusion_matrix`** (optional) — when **every** row has a parseable **`label`** (`0` = normal, `1` = attack). Fields: `tn`, `fp`, `fn`, `tp`, `matrix`, `accuracy`, `precision`, `recall`, `f1`, **`auc_roc`**, **`average_precision`** (PR-AUC). `auc_roc` / `average_precision` rank rows by anomaly **`score`** vs ground truth (need both classes in labels; otherwise see `notes`).
  - **`evaluation_report`** (optional) — same condition as `confusion_matrix`. Structured summary: **`metrics`** (`accuracy`, `precision`, `recall`, `f1_score`, `auc_roc`, `average_precision`), **`confusion_matrix`**, **`definitions`**, optional **`notes`**. Use this for reporting / dashboards.
  - **`chart_payload`** (optional) — when **`include_charts`: true** in JSON `options` (default) or unless `?charts=0`. Contains **`time_series`** (row index, score, anomaly, optional `ts` and `label`), **`confusion_heatmap`** (2×2 counts, if `confusion_matrix` exists), **`feature_histograms`** (per-dimension bin counts for model input features), **`feature_names`**. Used by the web UI (Plotly) for **time-series-style anomaly plot**, **confusion heatmap**, and **feature distribution** charts. Disable with `options: { "include_charts": false }` or `?charts=0` to reduce payload size.

### Example: JSON

```bash
curl -s -X POST "http://127.0.0.1:5000/api/analyze" ^
  -H "Content-Type: application/json" ^
  -d "{\"logData\": \"<paste at least 10 CSV lines>\", \"method\": \"isolation_forest\"}"
```

### Example: raw CSV body

```bash
curl -s -X POST "http://127.0.0.1:5000/api/analyze?method=local_outlier_factor&contamination=0.1&n_neighbors=15" ^
  -H "Content-Type: text/csv" --data-binary @synthetic_logs.csv
```

### Example: another origin (browser)

```javascript
await fetch("http://127.0.0.1:5000/api/analyze", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ logData: csvString, method: "isolation_forest", options: { contamination: 0.1 } }),
});
```

## Run

```bash
cd path\to\Cybersecurity tool
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.
