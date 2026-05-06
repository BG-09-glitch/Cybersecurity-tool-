"""
Synthetic flow CSV generator + unsupervised anomaly detection
(Isolation Forest, Local Outlier Factor, One-Class SVM).
Accepts flow-shaped CSV or arbitrary line-oriented logs (syslog, JSON per line, etc.) in generic mode.
"""
import csv
import io
import json
import os
import re
from collections import Counter
from datetime import datetime

import numpy as np
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATES_DIR)

try:
    from flask_cors import CORS

    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": "*",
                "methods": ["GET", "POST", "OPTIONS"],
                "allow_headers": ["Content-Type", "Authorization"],
            }
        },
    )
except ImportError:
    pass

CSV_COLUMNS = [
    "timestamp",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "ports",
    "protocol",
    "flow_bytes",
    "failed_logins",
    "event",
    "attack_type",
    "label",
]

CSV_COLUMNS_WITHOUT_FAILED_LOGIN = [
    "timestamp",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "ports",
    "protocol",
    "flow_bytes",
    "event",
    "attack_type",
    "label",
]

# 10-column rows: no composite `ports` and no failed_logins.
CSV_COLUMNS_LEGACY_FULL_NO_PORTS = [
    "timestamp",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "protocol",
    "flow_bytes",
    "event",
    "attack_type",
    "label",
]

CSV_COLUMNS_LEGACY_NO_ATTACK = [
    "timestamp",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "protocol",
    "flow_bytes",
    "event",
    "label",
]

PROTO_ENCODE = {"TCP": 0.0, "UDP": 1.0, "ICMP": 2.0}

FEATURE_NAMES_FLOW = [
    "time_norm",
    "src_port_n",
    "dst_port_n",
    "proto_enc",
    "log_flow_bytes",
    "log_failed_logins_n",
    "event_hash",
    "src_ip_b1",
    "src_ip_b2",
    "src_ip_b3",
    "src_ip_b4",
    "dst_ip_b1",
    "dst_ip_b2",
    "dst_ip_b3",
    "dst_ip_b4",
]
FEATURE_NAMES_GENERIC = [
    "log1p_len",
    "log1p_words",
    "digit_ratio",
    "alpha_ratio",
    "upper_ratio",
    "punct_ratio",
    "tab_ratio",
    "pipe_ratio",
    "comma_ratio",
    "space_ratio",
    "uniq_ratio",
    "entropy_n",
    "log_ip_ct",
    "log_hex_ct",
    "file_pos",
    "log_line_idx",
]
FEATURE_NAMES_WEB_EXTRA = ["http_status_n", "resp_bytes_n", "method_bucket", "path_depth"]

# Generic text logs: one event per non-empty line; features are structural stats (length, entropy, IPs, etc.).
_RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_RE_HEX_RUN = re.compile(r"\b[0-9a-fA-F]{8,}\b")
# Apache / Nginx combined-style: ... "METHOD path HTTP/1.x" status bytes ...
_RE_COMBINED_ACCESS = re.compile(
    r'"([A-Z]+)\s+(\S+)\s+HTTP/[^"]+"\s+(\d{3})\s+(\d+|-)'
)
_RE_TAIL_STATUS_BYTES = re.compile(r"\s(\d{3})\s+(\d+|-)\s*$")
_METHOD_BUCKET = {
    "GET": 0.1,
    "POST": 0.2,
    "HEAD": 0.15,
    "PUT": 0.3,
    "DELETE": 0.35,
    "OPTIONS": 0.05,
    "PATCH": 0.25,
    "CONNECT": 0.4,
    "TRACE": 0.12,
}
MIN_ANALYZE_SAMPLES = 10
LOG_FORMAT_ALIASES = frozenset({"custom", "apache", "nginx", "web_access"})

# Synthetic generator: vectorized base time (UTC-naive, matches prior fixed calendar base).
_SIM_BASE_DT64 = np.datetime64("2026-04-30T08:00:00")


def _random_ipv4(rng: np.random.Generator) -> str:
    return f"{int(rng.integers(1, 223))}.{int(rng.integers(0, 255))}.{int(rng.integers(0, 255))}.{int(rng.integers(2, 254))}"


class SimulationEngine:
    """Lightweight RNG-driven synthetic flows as CSV rows."""

    def __init__(self, profile="enterprise_web", seed=42):
        self.profile = profile
        self.rng = np.random.default_rng(seed)

    def generate_dataset(self, num_records=500, attack_type="mixed", parameters=None):
        p = dict(parameters or {})
        n = int(np.clip(int(p.get("count", num_records)), 10, 10_000))
        rng = self.rng
        frac = float(np.clip(float(p.get("anomaly_fraction", 0.12)), 0.0, 0.5))
        atk = str(attack_type).strip().lower()

        behaviors_li = []
        if atk == "mixed":
            n_attack = int(round(n * frac))
            if n > 10:
                n_attack = min(n_attack, n - 10)
            n_attack = min(max(0, n_attack), n)
            n_norm = n - n_attack
            behaviors_li = ["normal"] * n_norm
            atk_pool = ["dos", "ddos", "bruteforce", "scan"]
            behaviors_li.extend([str(x) for x in rng.choice(atk_pool, size=n_attack)])
            rng.shuffle(behaviors_li)
        elif atk == "normal":
            behaviors_li = ["normal"] * n
        elif atk == "dos":
            behaviors_li = ["dos"] * n
        elif atk == "ddos":
            behaviors_li = ["ddos"] * n
        elif atk in ("bruteforce", "brute_force"):
            behaviors_li = ["bruteforce"] * n
        elif atk == "scan":
            behaviors_li = ["scan"] * n
        else:
            behaviors_li = ["normal"] * n

        seq = np.arange(n, dtype=np.int64)
        k = rng.integers(1, 12, size=n)
        ts_strings = np.datetime_as_string(
            _SIM_BASE_DT64 + (seq * k).astype("timedelta64[s]"), unit="s"
        )

        row_tuples: list[tuple] = []

        ddos_tgt = (_random_ipv4(rng), int(rng.integers(1, 5)))
        dos_src_ip, dos_sport = _random_ipv4(rng), int(rng.integers(49152, 60000))

        for i, behavior in enumerate(behaviors_li):
            ts_str = ts_strings[i]
            label = 0 if behavior == "normal" else 1
            proto = str(rng.choice(["TCP", "TCP", "UDP", "ICMP"], p=[0.72, 0.1, 0.13, 0.05]))

            if behavior == "normal":
                src = _random_ipv4(rng)
                dst = _random_ipv4(rng)
                sport = int(rng.integers(32768, 65000))
                dport = int(rng.choice([80, 443, 443, 53, 22, 25, 587]))
                nbytes = int(rng.integers(800, 1_800_000))
                event = rng.choice(["web_session", "dns_query", "mail_flow", "api_call", "-"], p=[0.45, 0.15, 0.08, 0.29, 0.03])
                fails = int(np.clip(rng.poisson(0.12), 0, 12))

            elif behavior == "dos":
                src_ip, sport = dos_src_ip, dos_sport
                dst = _random_ipv4(rng)
                dport = int(rng.choice([80, 443]))
                nbytes = int(rng.integers(50_000_000, 900_000_000))
                event = "flood_burst"
                fails = 0

            elif behavior == "ddos":
                src = _random_ipv4(rng)
                tgt_ip, tgt_port_roll = ddos_tgt
                dst = tgt_ip
                sport = int(rng.integers(1024, 65000))
                dport = 443 if tgt_port_roll > 2 else int(rng.choice([80, 443]))
                nbytes = int(rng.integers(200_000, 120_000_000))
                event = "distributed_flood"
                fails = 0

            elif behavior == "bruteforce":
                dst = _random_ipv4(rng)
                src = _random_ipv4(rng)
                sport = int(rng.integers(43000, 61000))
                dport = int(rng.choice([22, 22, 3389, 589]))
                nbytes = int(rng.integers(1200, 90000))
                event = "auth_guess"
                fails = int(np.clip(rng.poisson(lam=58.0) + rng.integers(8, 45), 15, 800))

            else:  # scan
                dst = _random_ipv4(rng)
                src = _random_ipv4(rng)
                sport = int(rng.integers(49000, 60000))
                dport = int(rng.integers(1, 1024))
                nbytes = int(rng.integers(40, 4000))
                event = rng.choice(["port_probe", "service_fingerprint", "sweep"])
                fails = int(rng.choice([0, 1, 2], p=[0.93, 0.05, 0.02]))

            sip = src if behavior != "dos" else src_ip
            row_tuples.append(
                (
                    ts_str,
                    sip,
                    sport,
                    dst,
                    dport,
                    f"{sport}->{dport}",
                    proto,
                    nbytes,
                    fails,
                    event,
                    behavior,
                    label,
                )
            )

        rows = [dict(zip(CSV_COLUMNS, t)) for t in row_tuples]

        buf = io.StringIO()
        w = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
        w.writerow(CSV_COLUMNS)
        w.writerows(row_tuples)
        return buf.getvalue(), rows


def _ipv4_octets(ip: str) -> list[float]:
    try:
        p = ip.strip().split(".")
        if len(p) != 4:
            return [0.0, 0.0, 0.0, 0.0]
        return [float(int(x)) / 255.0 for x in p]
    except (ValueError, TypeError):
        return [0.0, 0.0, 0.0, 0.0]


def _ipv4_octets_matrix(ips: list[str]) -> np.ndarray:
    """Shape (n, 4) float64; invalid octets -> 0 (same as ``_ipv4_octets``)."""
    n = len(ips)
    out = np.zeros((n, 4), dtype=np.float64)
    for i, ip in enumerate(ips):
        try:
            p = str(ip).strip().split(".")
            if len(p) != 4:
                continue
            out[i, 0] = float(int(p[0])) / 255.0
            out[i, 1] = float(int(p[1])) / 255.0
            out[i, 2] = float(int(p[2])) / 255.0
            out[i, 3] = float(int(p[3])) / 255.0
        except (ValueError, TypeError):
            pass
    return out


def _event_embed(s: str) -> float:
    t = (s or "").strip()
    return (hash(t) % 10_007) / 10_007.0


def _parse_ts_iso(s: str) -> float:
    try:
        return datetime.fromisoformat(s.strip()).timestamp()
    except (ValueError, TypeError):
        return 0.0


def _is_flow_csv_header(parts: list) -> bool:
    if len(parts) < 3:
        return False
    return parts[0].strip().lower() == "timestamp" and parts[1].strip().lower() == "src_ip"


def _fill_ports_field(row: dict) -> dict:
    if str(row.get("ports", "")).strip():
        return row
    try:
        sp = int(float(row["src_port"]))
        dp = int(float(row["dst_port"]))
        row["ports"] = f"{sp}->{dp}"
    except (ValueError, TypeError, KeyError):
        row["ports"] = ""
    return row


def _fill_failed_logins_field(row: dict) -> dict:
    v = row.get("failed_logins", "")
    if v == "" or v is None:
        row["failed_logins"] = 0
    else:
        try:
            row["failed_logins"] = max(0, int(float(str(v).strip())))
        except (ValueError, TypeError):
            row["failed_logins"] = 0
    return row


def parse_flow_csv_rows(csv_text: str) -> tuple[list[dict], bool]:
    """Return rows keyed by CSV_COLUMNS. Accepts legacy exports without ``failed_logins`` / ``ports``."""
    text = csv_text.strip().lstrip("\ufeff")
    if not text:
        return [], False

    rows_raw = []
    reader = csv.reader(io.StringIO(text))
    had_header = False
    first = True
    for parts in reader:
        if not parts or all(not str(c).strip() for c in parts):
            continue
        parts = [p.strip() for p in parts]
        if first and _is_flow_csv_header(parts):
            had_header = True
            first = False
            continue
        first = False
        if len(parts) >= len(CSV_COLUMNS):
            row = dict(zip(CSV_COLUMNS, parts[: len(CSV_COLUMNS)]))
        elif len(parts) >= len(CSV_COLUMNS_WITHOUT_FAILED_LOGIN):
            row = dict(zip(CSV_COLUMNS_WITHOUT_FAILED_LOGIN, parts[: len(CSV_COLUMNS_WITHOUT_FAILED_LOGIN)]))
            row.setdefault("failed_logins", 0)
        elif len(parts) >= len(CSV_COLUMNS_LEGACY_FULL_NO_PORTS):
            row = dict(zip(CSV_COLUMNS_LEGACY_FULL_NO_PORTS, parts[: len(CSV_COLUMNS_LEGACY_FULL_NO_PORTS)]))
            row.setdefault("ports", "")
            row.setdefault("failed_logins", 0)
        elif len(parts) >= len(CSV_COLUMNS_LEGACY_NO_ATTACK):
            base = dict(zip(CSV_COLUMNS_LEGACY_NO_ATTACK, parts[: len(CSV_COLUMNS_LEGACY_NO_ATTACK)]))
            row = {**base, "attack_type": "", "ports": "", "failed_logins": 0}
        else:
            continue
        rows_raw.append(_fill_failed_logins_field(_fill_ports_field(row)))
    return rows_raw, had_header


def row_to_features(row: dict, t0_epoch: float, t_span: float) -> np.ndarray | None:
    ts = _parse_ts_iso(row["timestamp"])
    if t_span > 1e-6:
        t_norm = (ts - t0_epoch) / t_span
    else:
        t_norm = 0.0
    try:
        sp = float(row["src_port"])
        dp = float(row["dst_port"])
        nbytes = float(row["flow_bytes"])
        fl = float(row.get("failed_logins", 0) or 0)
    except (ValueError, TypeError):
        return None
    fl = max(0.0, fl)
    proto_key = str(row["protocol"]).strip().upper()
    proto_val = PROTO_ENCODE.get(proto_key, 5.0) / 6.0
    feats = (
        [
            float(t_norm),
            float(sp / 65535.0),
            float(dp / 65535.0),
            float(proto_val),
            float(np.log1p(max(0.0, nbytes))),
            float(np.log1p(fl) / np.log1p(1000.0)),
            float(_event_embed(row["event"])),
        ]
        + _ipv4_octets(row["src_ip"])
        + _ipv4_octets(row["dst_ip"])
    )
    return np.asarray(feats, dtype=np.float64)


def _eval_label_from_flow_row(row: dict) -> int | None:
    """
    Ground-truth label for evaluation: 0 normal, 1 attack.
    Prefer numeric ``label`` column; fall back to ``attack_type`` (synthetic generator style).
    """
    v = row.get("label")
    if v is not None and str(v).strip() != "":
        t = str(v).strip().strip("\ufeff").replace("\r", "").replace("\n", "")
        if t != "":
            try:
                return 1 if int(float(t)) != 0 else 0
            except (ValueError, TypeError):
                pass
    at = str(row.get("attack_type", "")).strip().lower()
    if at == "normal":
        return 0
    if at in ("dos", "ddos", "bruteforce", "brute_force", "scan"):
        return 1
    return None


def extract_features_xy(rows_raw: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Features exclude `label` and `attack_type`; include scaled ``failed_logins``."""
    if not rows_raw:
        return np.empty((0, 15)), []

    try:
        epochs = np.fromiter(
            (_parse_ts_iso(r["timestamp"]) for r in rows_raw),
            dtype=np.float64,
            count=len(rows_raw),
        )
        t0_epoch = float(epochs.min())
        t1_epoch = float(epochs.max())
        t_span = max(t1_epoch - t0_epoch, 1e-6)
        t_norm = (epochs - t0_epoch) / t_span

        sp = np.array([float(r["src_port"]) for r in rows_raw], dtype=np.float64)
        dp = np.array([float(r["dst_port"]) for r in rows_raw], dtype=np.float64)
        nbytes = np.array([float(r["flow_bytes"]) for r in rows_raw], dtype=np.float64)
        fl = np.array(
            [max(0.0, float(r.get("failed_logins", 0) or 0)) for r in rows_raw],
            dtype=np.float64,
        )
    except (ValueError, TypeError, KeyError):
        return _extract_features_xy_rowwise(rows_raw)

    proto_val = np.empty(len(rows_raw), dtype=np.float64)
    for i, row in enumerate(rows_raw):
        proto_key = str(row["protocol"]).strip().upper()
        proto_val[i] = PROTO_ENCODE.get(proto_key, 5.0) / 6.0

    event_emb = np.array([_event_embed(r["event"]) for r in rows_raw], dtype=np.float64)
    src_ips = [str(r["src_ip"]) for r in rows_raw]
    dst_ips = [str(r["dst_ip"]) for r in rows_raw]
    src_oct = _ipv4_octets_matrix(src_ips)
    dst_oct = _ipv4_octets_matrix(dst_ips)

    log_nbytes = np.log1p(np.maximum(nbytes, 0.0))
    log_fl = np.log1p(fl) / np.log1p(1000.0)

    X = np.column_stack(
        (
            t_norm,
            sp / 65535.0,
            dp / 65535.0,
            proto_val,
            log_nbytes,
            log_fl,
            event_emb,
            src_oct[:, 0],
            src_oct[:, 1],
            src_oct[:, 2],
            src_oct[:, 3],
            dst_oct[:, 0],
            dst_oct[:, 1],
            dst_oct[:, 2],
            dst_oct[:, 3],
        )
    ).astype(np.float64, copy=False)

    parsed: list[dict] = []
    cols_snip = ["timestamp", "src_ip", "ports", "failed_logins", "dst_ip", "event", "attack_type"]
    for idx, row in enumerate(rows_raw):
        snippet = ",".join(str(row[c]) for c in cols_snip)[:240]
        pl = {
            "index": idx + 1,
            "raw": snippet,
            "length": len(snippet),
            "ts": str(row.get("timestamp", "") or "").strip(),
        }
        ev = _eval_label_from_flow_row(row)
        if ev is not None:
            pl["label"] = int(ev)
        parsed.append(pl)

    return X, parsed


def _extract_features_xy_rowwise(rows_raw: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Fallback when batch numeric parse fails (legacy / messy CSV cells)."""
    epochs = [_parse_ts_iso(r["timestamp"]) for r in rows_raw]
    t0_epoch = float(min(epochs))
    t1_epoch = float(max(epochs))
    t_span = max(t1_epoch - t0_epoch, 1e-6)

    features: list[np.ndarray] = []
    parsed: list[dict] = []
    cols_snip = ["timestamp", "src_ip", "ports", "failed_logins", "dst_ip", "event", "attack_type"]
    for row in rows_raw:
        x = row_to_features(row, t0_epoch, t_span)
        if x is None:
            continue
        features.append(x)
        snippet = ",".join(str(row[c]) for c in cols_snip)[:240]
        pl = {
            "index": len(features),
            "raw": snippet,
            "length": len(snippet),
            "ts": str(row.get("timestamp", "") or "").strip(),
        }
        ev = _eval_label_from_flow_row(row)
        if ev is not None:
            pl["label"] = int(ev)
        parsed.append(pl)
    X = np.vstack(features) if features else np.empty((0, 15))
    return X, parsed


def confusion_matrix_vs_labels(results: list[dict], method: str = "") -> dict | None:
    """
    When every row has ground-truth ``label`` (0 normal, 1 attack), build confusion counts,
    precision/recall/F1 (attack positive), and AUC-ROC / average precision using ``score``
    as a ranking signal (higher = more anomalous). ``None`` if labels missing or invalid.
    """
    if not results:
        return None
    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []
    for r in results:
        if "label" not in r or r.get("label") is None:
            return None
        lab = r["label"]
        try:
            if isinstance(lab, bool):
                yt = 1 if lab else 0
            else:
                yt = 1 if int(float(str(lab).strip())) != 0 else 0
        except (TypeError, ValueError):
            return None
        y_true.append(yt)
        y_pred.append(1 if r.get("anomaly") else 0)
        try:
            y_score.append(float(r.get("score", 0.0)))
        except (TypeError, ValueError):
            y_score.append(0.0)
    tn = fp = fn = tp = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 0 and yp == 0:
            tn += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        else:
            tp += 1
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if prec is not None and rec is not None and (prec + rec) > 0 else None
    acc = (tp + tn) / n if n else None

    auc_roc = None
    auc_pr = None
    notes: list[str] = []
    labels_present = set(y_true)
    if len(labels_present) < 2:
        notes.append(
            "AUC-ROC and average precision require at least one normal and one attack row in ground-truth labels."
        )
    else:
        try:
            auc_roc = float(roc_auc_score(y_true, y_score))
        except ValueError as e:
            notes.append(f"auc_roc: {e}")
        try:
            auc_pr = float(average_precision_score(y_true, y_score))
        except ValueError as e:
            notes.append(f"average_precision: {e}")

    base = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "accuracy": None if acc is None else round(float(acc), 4),
        "precision": None if prec is None else round(float(prec), 4),
        "recall": None if rec is None else round(float(rec), 4),
        "f1": None if f1 is None else round(float(f1), 4),
        "auc_roc": None if auc_roc is None else round(float(auc_roc), 4),
        "average_precision": None if auc_pr is None else round(float(auc_pr), 4),
        "note": "Rows: true normal (0), true attack (1). Cols: predicted normal, predicted anomaly.",
    }
    if notes:
        base["notes"] = notes

    report = {
        "metrics": {
            "accuracy": base["accuracy"],
            "precision": base["precision"],
            "recall": base["recall"],
            "f1_score": base["f1"],
            "auc_roc": base["auc_roc"],
            "average_precision": base["average_precision"],
        },
        "confusion_matrix": {
            "tn": base["tn"],
            "fp": base["fp"],
            "fn": base["fn"],
            "tp": base["tp"],
            "matrix": base["matrix"],
        },
        "definitions": {
            "positive_class": "attack (label=1)",
            "score_interpretation": "Higher anomaly score means stronger model suspicion (unsupervised).",
            "detector_method": method or None,
            "auc_roc": "Area under ROC curve; ranks rows by score vs binary attack label.",
            "average_precision": "Area under precision-recall curve (same ranking); informative when classes are imbalanced.",
        },
    }
    if notes:
        report["notes"] = notes

    base["evaluation_report"] = report
    return base


def _feature_labels_for_mode(feature_mode: str, n_dim: int) -> list[str]:
    if feature_mode == "simple_flow_csv":
        base = list(FEATURE_NAMES_FLOW)
    elif feature_mode == "web_access_text":
        base = FEATURE_NAMES_GENERIC + FEATURE_NAMES_WEB_EXTRA
    elif feature_mode == "generic_text":
        base = list(FEATURE_NAMES_GENERIC)
    else:
        base = []
    if len(base) >= n_dim:
        return base[:n_dim]
    return base + [f"f{i}" for i in range(len(base), n_dim)]


def build_chart_payload(
    X: np.ndarray,
    results: list[dict],
    confusion: dict | None,
    feature_mode: str,
) -> dict:
    """Compact data for Plotly: time series, confusion heatmap, per-feature histograms."""
    n, d = X.shape
    names = _feature_labels_for_mode(feature_mode, d)
    series = []
    for i, r in enumerate(results):
        pt: dict = {
            "x": i,
            "score": float(r["score"]),
            "anomaly": bool(r["anomaly"]),
        }
        if "label" in r and r.get("label") is not None:
            try:
                pt["label"] = 1 if int(float(str(r["label"]).strip())) != 0 else 0
            except (TypeError, ValueError):
                pt["label"] = None
        ts = r.get("ts")
        if ts:
            pt["ts"] = str(ts)
        series.append(pt)

    hists = []
    n_bins = int(np.clip(max(8, min(40, int(np.sqrt(max(n, 2))))), 8, 48))
    for j in range(d):
        col = np.asarray(X[:, j], dtype=np.float64)
        counts, edges = np.histogram(col, bins=n_bins)
        mids = (edges[:-1] + edges[1:]) / 2.0
        hists.append(
            {
                "name": names[j] if j < len(names) else f"f{j}",
                "x": mids.tolist(),
                "y": counts.astype(int).tolist(),
            }
        )

    cm_h = None
    if confusion and all(k in confusion for k in ("tn", "fp", "fn", "tp")):
        cm_h = {
            "z": [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]],
            "x_labels": ["Predicted normal", "Predicted anomaly"],
            "y_labels": ["True normal (0)", "True attack (1)"],
        }

    return {
        "time_series": series,
        "confusion_heatmap": cm_h,
        "feature_histograms": hists,
        "feature_names": names,
    }


def _want_charts(request, options: dict) -> bool:
    ic = options.get("include_charts")
    if ic is False or str(ic).lower() in ("0", "false", "no", "off"):
        return False
    if ic is True or str(ic).lower() in ("1", "true", "yes"):
        return True
    q = (request.args.get("charts") or "1").strip().lower()
    return q not in ("0", "false", "no", "off")


def split_generic_log_lines(text: str) -> list[str]:
    """One event per line (syslog, JSON-per-line, plain text)."""
    text = text.strip().lstrip("\ufeff")
    if not text:
        return []
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _generic_line_features(line: str, idx: int, n_lines: int) -> np.ndarray | None:
    s = line
    L = len(s)
    if L == 0:
        return None
    words = s.split()
    cnt_chars: dict[str, int] = {}
    digits = alpha = upper = punct = spaces = tabs = pipes = commas = 0
    for ch in s:
        cnt_chars[ch] = cnt_chars.get(ch, 0) + 1
        if ch.isdigit():
            digits += 1
        if ch.isalpha():
            alpha += 1
        if ch.isupper():
            upper += 1
        if not ch.isalnum() and not ch.isspace():
            punct += 1
        if ch == " ":
            spaces += 1
        elif ch == "\t":
            tabs += 1
        elif ch == "|":
            pipes += 1
        elif ch == ",":
            commas += 1
    uniq = len(cnt_chars)
    inv_L = 1.0 / L
    ent = 0.0
    for c in cnt_chars.values():
        p = c * inv_L
        ent -= p * np.log2(p + 1e-15)
    ip_n = sum(1 for _ in _RE_IPV4.finditer(s))
    hex_n = sum(1 for _ in _RE_HEX_RUN.finditer(s))
    span = max(n_lines - 1, 1)
    pos = idx / span

    def r(a: float, b: float) -> float:
        return float(a) / float(max(b, 1.0))

    return np.array(
        [
            np.log1p(L),
            np.log1p(max(len(words), 0)),
            r(digits, L),
            r(alpha, L),
            r(upper, max(alpha, 1)),
            r(punct, L),
            r(tabs, L),
            r(pipes, L),
            r(commas, L),
            r(spaces, L),
            uniq * inv_L,
            min(ent / 8.0, 2.0),
            np.log1p(ip_n),
            np.log1p(hex_n),
            pos,
            np.log1p(idx + 1),
        ],
        dtype=np.float64,
    )


def _web_access_extra_features(line: str) -> np.ndarray:
    """4-D hints for combined Apache/Nginx-style access logs (optional; zeros if no match)."""
    method_n = 0.5
    status_n = 0.0
    bytes_n = 0.0
    path_depth = min(line.count("/"), 40) / 40.0
    m = _RE_COMBINED_ACCESS.search(line)
    if m:
        method = m.group(1).upper()
        path = m.group(2)
        status_n = int(m.group(3)) / 599.0
        bs = m.group(4)
        if str(bs).isdigit():
            bytes_n = float(np.log1p(float(bs))) / 20.0
        method_n = _METHOD_BUCKET.get(method, 0.5)
        segs = path.strip("/").split("/") if path else []
        path_depth = min(len(segs), 20) / 20.0
    else:
        t = _RE_TAIL_STATUS_BYTES.search(line.strip())
        if t:
            status_n = int(t.group(1)) / 599.0
            b = t.group(2)
            if str(b).isdigit():
                bytes_n = float(np.log1p(float(b))) / 20.0
    return np.array([status_n, bytes_n, method_n, path_depth], dtype=np.float64)


def extract_features_generic_lines(lines: list[str]) -> tuple[np.ndarray, list[dict]]:
    """16-D structural features per line — works for syslog, NDJSON, CSV-ish dumps, etc."""
    n = len(lines)
    if n == 0:
        return np.empty((0, 16)), []
    X = np.empty((n, 16), dtype=np.float64)
    parsed: list[dict] = []
    j = 0
    for idx, line in enumerate(lines):
        x = _generic_line_features(line, idx, n)
        if x is None:
            continue
        X[j] = x
        j += 1
        show = line if len(line) <= 2000 else line[:1997] + "..."
        parsed.append({"index": j, "raw": show, "length": len(line)})
    if j == 0:
        return np.empty((0, 16)), []
    return X[:j], parsed


def extract_features_web_access_lines(lines: list[str]) -> tuple[np.ndarray, list[dict]]:
    """16 generic + 4 web-specific features (status, bytes, verb, path depth)."""
    n = len(lines)
    if n == 0:
        return np.empty((0, 20)), []
    X = np.empty((n, 20), dtype=np.float64)
    parsed: list[dict] = []
    j = 0
    for idx, line in enumerate(lines):
        g = _generic_line_features(line, idx, n)
        if g is None:
            continue
        w = _web_access_extra_features(line)
        X[j, :16] = g
        X[j, 16:20] = w
        j += 1
        show = line if len(line) <= 2000 else line[:1997] + "..."
        parsed.append({"index": j, "raw": show, "length": len(line)})
    if j == 0:
        return np.empty((0, 20)), []
    return X[:j], parsed


def _effective_line_format(log_format: str) -> str:
    lf = (log_format or "custom").strip().lower()
    if lf not in LOG_FORMAT_ALIASES:
        lf = "custom"
    if lf in ("apache", "nginx", "web_access"):
        return "web_access"
    return "custom"


def try_extract_flow_csv(log_text: str) -> tuple[np.ndarray, list[dict], str] | None:
    rows_raw, _had = parse_flow_csv_rows(log_text)
    if len(rows_raw) < MIN_ANALYZE_SAMPLES:
        return None
    X, parsed = extract_features_xy(rows_raw)
    if len(X) < MIN_ANALYZE_SAMPLES:
        return None
    return X, parsed, "simple_flow_csv"


def try_extract_generic_text(
    log_text: str, log_format: str = "custom"
) -> tuple[np.ndarray, list[dict], str] | None:
    lines = split_generic_log_lines(log_text)
    if len(lines) < MIN_ANALYZE_SAMPLES:
        return None
    eff = _effective_line_format(log_format)
    if eff == "web_access":
        X, parsed = extract_features_web_access_lines(lines)
        label = "web_access_text"
    else:
        X, parsed = extract_features_generic_lines(lines)
        label = "generic_text"
    if len(X) < MIN_ANALYZE_SAMPLES:
        return None
    return X, parsed, label


def pick_analyze_features(
    log_text: str, mode: str, log_format: str = "custom"
) -> tuple[np.ndarray, list[dict], str] | None:
    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "flow", "generic"):
        mode = "auto"
    if mode == "flow":
        return try_extract_flow_csv(log_text)
    if mode == "generic":
        return try_extract_generic_text(log_text, log_format)
    r = try_extract_flow_csv(log_text)
    if r is not None:
        return r
    return try_extract_generic_text(log_text, log_format)


def detect_anomalies_isolation_forest(X, contamination=0.1):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        contamination=min(float(contamination), 0.5), random_state=42, n_jobs=-1
    )
    predictions = iso.fit_predict(X_scaled)
    scores = -iso.score_samples(X_scaled)

    anomalies = (predictions == -1).astype(int)
    return anomalies, scores.tolist()


def detect_anomalies_local_outlier_factor(X, contamination=0.1, n_neighbors=None):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    n = len(X_scaled)
    max_nn = max(1, n - 1)
    if n_neighbors is None:
        nn = max(2, min(20, max_nn))
    else:
        nn = max(2, min(int(n_neighbors), max_nn))
    contamination = float(np.clip(float(contamination), 0.001, 0.5))
    lof = LocalOutlierFactor(
        n_neighbors=nn,
        contamination=contamination,
        novelty=False,
        n_jobs=-1,
    )
    preds = lof.fit_predict(X_scaled)
    anomalies = (preds == -1).astype(int)
    # negative_outlier_factor_: higher = more inlier; negate so higher score = more anomalous (like Isolation Forest).
    scores = (-np.asarray(lof.negative_outlier_factor_, dtype=np.float64)).tolist()
    return anomalies, scores


def detect_anomalies_one_class_svm(X, nu=0.1, gamma="scale"):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    nu = float(np.clip(float(nu), 0.01, 0.99))
    g = gamma
    if isinstance(g, str) and g not in ("scale", "auto"):
        try:
            g = float(g)
        except (TypeError, ValueError):
            g = "scale"
    oc = OneClassSVM(kernel="rbf", nu=nu, gamma=g)
    oc.fit(X_scaled)
    preds = oc.predict(X_scaled)
    anomalies = (preds == -1).astype(int)
    scores = (-oc.score_samples(X_scaled)).tolist()
    return anomalies, scores


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/generate_logs", methods=["GET", "POST"])
def generate_logs():
    try:
        if request.method == "GET":
            q = request.args
            profile = str(q.get("profile", "enterprise_web"))
            attack_type = str(q.get("attack_type", "mixed")).lower()
            params = {}
            if "num_records" in q and "count" not in q:
                try:
                    params["count"] = int(q["num_records"])
                except (TypeError, ValueError):
                    pass
            if "count" in q:
                try:
                    params["count"] = int(q["count"])
                except (TypeError, ValueError):
                    pass
            if "anomaly_fraction" in q:
                try:
                    params["anomaly_fraction"] = float(q["anomaly_fraction"])
                except (TypeError, ValueError):
                    pass
            seed = q.get("seed", 42)
            output_format = str(q.get("output_format", "json")).lower()
        else:
            data = request.get_json(silent=True) or {}
            profile = str(data.get("profile", "enterprise_web"))
            attack_type = str(data.get("attack_type", "mixed")).lower()
            params = dict(data.get("parameters", {}) or {})
            if (
                data.get("num_records") is not None
                and "count" not in params
                and "count" not in (data.get("parameters") or {})
            ):
                try:
                    params["count"] = int(data["num_records"])
                except (TypeError, ValueError):
                    pass
            if "count" in data and "count" not in params:
                params["count"] = data.get("count")
            if "anomaly_fraction" in data and "anomaly_fraction" not in params:
                params["anomaly_fraction"] = data.get("anomaly_fraction")
            seed = data.get("seed", 42)
            output_format = str(data.get("output_format", "json")).lower()

        try:
            seed = int(seed) if seed is not None and str(seed).strip() != "" else None
        except (TypeError, ValueError):
            seed = None

        engine = SimulationEngine(profile=profile, seed=seed)
        csv_text, rows = engine.generate_dataset(attack_type=attack_type, parameters=params)
        csv_text_stripped = csv_text.strip()

        n = len(rows)
        n_attack = sum(int(r["label"]) for r in rows)
        benign = max(0, n - n_attack)
        atc = Counter(str(r.get("attack_type") or "").strip() or "-" for r in rows)

        payload = {
            "success": True,
            "profile": profile,
            "attack_type": attack_type,
            "total": int(n),
            "behavior_counts": {"normal": int(benign), "attack": int(n_attack)},
            "attack_type_counts": dict(sorted(atc.items(), key=lambda kv: (-kv[1], kv[0]))),
            "text": csv_text_stripped,
            "csv": csv_text_stripped,
            "columns": list(CSV_COLUMNS),
        }

        if output_format == "csv":
            pass
        else:
            payload["records"] = rows

        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _coerce_log_text_from_json_fields(data: dict) -> str:
    """Accept string blobs or arrays of lines/events (``logData`` / ``logs`` / ``csv``)."""
    ld = data.get("logData")
    logs = data.get("logs")
    csv_field = data.get("csv")
    if isinstance(ld, list):
        return "\n".join(str(x) for x in ld)
    if ld is not None and str(ld).strip() != "":
        return str(ld)
    if isinstance(logs, list):
        return "\n".join(str(x) for x in logs)
    if logs is not None and str(logs).strip() != "":
        return str(logs)
    if csv_field is not None and str(csv_field).strip() != "":
        return str(csv_field)
    return ""


def _merge_analyze_json_dict(data, method, options):
    """Merge body JSON object into log text, method, and options (query options kept, JSON overrides)."""
    log_text = _coerce_log_text_from_json_fields(data)
    if data.get("method"):
        method = str(data["method"]).strip().lower()
    jo = data.get("options")
    if isinstance(jo, dict):
        options = {**options, **jo}
        if jo.get("mode"):
            options["__mode__"] = str(jo["mode"]).strip().lower()
        if jo.get("log_format"):
            options["__log_format__"] = str(jo["log_format"]).strip().lower()
    for k in ("contamination", "n_neighbors", "nu", "gamma"):
        if data.get(k) is not None:
            options[k] = data[k]
    if data.get("mode"):
        options["__mode__"] = str(data["mode"]).strip().lower()
    if data.get("log_format"):
        options["__log_format__"] = str(data["log_format"]).strip().lower()
    if data.get("include_charts") is not None:
        options["include_charts"] = data["include_charts"]
    return log_text, method, options


def _options_from_query(request):
    options = {}
    for key, cast in (("n_neighbors", int), ("contamination", float), ("nu", float)):
        v = request.args.get(key)
        if v is None or str(v).strip() == "":
            continue
        try:
            options[key] = int(float(v)) if cast is int else float(v)
        except (TypeError, ValueError):
            pass
    gv = request.args.get("gamma")
    if gv is not None and str(gv).strip() != "":
        s = str(gv).strip()
        if s in ("scale", "auto"):
            options["gamma"] = s
        else:
            try:
                options["gamma"] = float(s)
            except (TypeError, ValueError):
                pass
    return options


def _normalize_options(options):
    out = dict(options)
    if "n_neighbors" in out:
        try:
            out["n_neighbors"] = int(float(out["n_neighbors"]))
        except (TypeError, ValueError):
            out.pop("n_neighbors", None)
    if "contamination" in out:
        try:
            out["contamination"] = float(out["contamination"])
        except (TypeError, ValueError):
            out.pop("contamination", None)
    if "nu" in out:
        try:
            out["nu"] = float(out["nu"])
        except (TypeError, ValueError):
            out.pop("nu", None)
    if "gamma" in out:
        g = out["gamma"]
        if isinstance(g, str) and g not in ("scale", "auto"):
            try:
                out["gamma"] = float(g)
            except (TypeError, ValueError):
                del out["gamma"]
    return out


def parse_analyze_request(request):
    """
    Accept logs from JSON (logData / logs / csv as strings or line arrays), raw body,
    multipart (file|logs|logfile), or form fields.
    Query: method, mode (auto|flow|generic), log_format (custom|apache|nginx|web_access),
    contamination (Isolation Forest / LOF), n_neighbors (LOF), nu / gamma (One-Class SVM).
    """
    options = _options_from_query(request)
    method = (request.args.get("method") or "isolation_forest").strip().lower()
    log_text = ""
    form_log_format = None

    if request.files:
        for key in ("file", "logs", "logfile"):
            if key in request.files:
                f = request.files[key]
                if f and getattr(f, "filename", None):
                    log_text = f.read().decode("utf-8", errors="replace")
                    break
        if not log_text.strip():
            for f in request.files.values():
                if f and getattr(f, "filename", None):
                    log_text = f.read().decode("utf-8", errors="replace")
                    break

    if not log_text.strip() and request.form:
        log_text = (
            request.form.get("logData")
            or request.form.get("logs")
            or request.form.get("csv")
            or ""
        )
        form_log_format = request.form.get("log_format")

    ct = (request.content_type or "").split(";")[0].strip().lower()

    if not log_text.strip() and ct == "application/json":
        data = request.get_json(silent=True)
        if isinstance(data, dict):
            log_text, method, options = _merge_analyze_json_dict(data, method, options)

    if not log_text.strip():
        raw = request.get_data(as_text=True)
        if raw and raw.strip():
            s = raw.strip()
            if s.startswith("{"):
                try:
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        log_text, method, options = _merge_analyze_json_dict(data, method, options)
                except json.JSONDecodeError:
                    log_text = raw
            else:
                log_text = raw

    if form_log_format is None and request.form and request.form.get("log_format"):
        form_log_format = request.form.get("log_format")

    mode = (request.args.get("mode") or options.pop("__mode__", None) or "auto").strip().lower()
    if mode not in ("auto", "flow", "generic"):
        mode = "auto"
    log_format = (
        request.args.get("log_format")
        or options.pop("__log_format__", None)
        or (str(form_log_format).strip() if form_log_format else None)
        or "custom"
    )
    log_format = str(log_format).strip().lower()
    if log_format not in LOG_FORMAT_ALIASES:
        log_format = "custom"
    options = _normalize_options(options)
    return str(log_text).strip(), method, options, mode, log_format


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({"ok": True, "service": "log-anomaly"})


@app.route("/api/analyze", methods=["POST"])
@app.route("/api/analyze_logs", methods=["POST"])
def analyze():
    try:
        log_text, method, options, mode, log_format = parse_analyze_request(request)

        if not log_text:
            return (
                jsonify(
                    {
                        "error": "No log data: use JSON {logData}, raw CSV body, "
                        "multipart file field file|logs|logfile, or form logData."
                    }
                ),
                400,
            )

        picked = pick_analyze_features(log_text, mode, log_format)
        if picked is None:
            return (
                jsonify(
                    {
                        "error": "Need at least 10 lines or 10 parseable flow-CSV rows. "
                        "Paste syslog / JSON-lines / any text (one event per line), "
                        "or use flow CSV. Query mode=generic forces text mode; mode=flow forces CSV.",
                    }
                ),
                400,
            )

        X, parsed_lines, feature_mode = picked

        allowed = {"isolation_forest", "local_outlier_factor", "one_class_svm"}
        aliases = {"lof": "local_outlier_factor", "ocsvm": "one_class_svm"}
        method = aliases.get(method, method)
        if method not in allowed:
            return (
                jsonify(
                    {
                        "error": f"Unknown method {method!r}. "
                        "Use isolation_forest, local_outlier_factor, or one_class_svm.",
                    }
                ),
                400,
            )

        if method == "isolation_forest":
            contamination = min(float(options.get("contamination", 0.1)), 0.5)
            anomalies, scores = detect_anomalies_isolation_forest(X, contamination=contamination)
        elif method == "local_outlier_factor":
            contamination = min(float(options.get("contamination", 0.1)), 0.5)
            nn = options.get("n_neighbors")
            if nn is not None:
                nn = int(nn)
            anomalies, scores = detect_anomalies_local_outlier_factor(
                X, contamination=contamination, n_neighbors=nn
            )
        else:
            nu = float(options.get("nu", 0.1))
            gamma = options.get("gamma", "scale")
            anomalies, scores = detect_anomalies_one_class_svm(X, nu=nu, gamma=gamma)

        results = []
        for pl, is_anomaly, score in zip(parsed_lines, anomalies, scores):
            results.append(
                {
                    **pl,
                    "anomaly": bool(is_anomaly),
                    "score": round(float(score), 4),
                }
            )

        cm = confusion_matrix_vs_labels(results, method=method)
        payload = {
            "success": True,
            "feature_mode": feature_mode,
            "analysis_mode": mode,
            "log_format": log_format,
            "feature_dim": int(X.shape[1]),
            "total": len(results),
            "anomalies_count": int(anomalies.sum()),
            "results": results,
            "method": method,
        }
        if cm is not None:
            er = cm.pop("evaluation_report", None)
            payload["confusion_matrix"] = cm
            if er is not None:
                payload["evaluation_report"] = er

        if _want_charts(request, options) and len(results) > 0:
            payload["chart_payload"] = build_chart_payload(
                X,
                results,
                payload.get("confusion_matrix"),
                feature_mode,
            )

        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
