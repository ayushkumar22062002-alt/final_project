"""Dataset schemas, feature groups, and canonical label mappings for NSL-KDD and CICIDS2017."""

from __future__ import annotations

import re

# Exact 41 features of NSL-KDD in standard column order (plus label & difficulty_level)
NSL_KDD_FEATURE_NAMES: list[str] = [
    # Basic Features (9)
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    # Content Features (13)
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    # Temporal / Time-based Traffic Features (9)
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    # Host-based Traffic Features (10)
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

NSL_KDD_COLUMNS_WITH_LABEL: list[str] = NSL_KDD_FEATURE_NAMES + ["label", "difficulty_level"]

NSL_KDD_CATEGORICAL_FEATURES: list[str] = ["protocol_type", "service", "flag"]
NSL_KDD_BINARY_DISCRETE_FEATURES: list[str] = [
    "land",
    "logged_in",
    "root_shell",
    "su_attempted",
    "is_host_login",
    "is_guest_login",
]
NSL_KDD_NUMERICAL_FEATURES: list[str] = [
    col for col in NSL_KDD_FEATURE_NAMES if col not in NSL_KDD_CATEGORICAL_FEATURES
]

# Feature groups matching Table II of the IEEE 2025 paper
NSL_KDD_FEATURE_GROUPS: dict[str, list[str]] = {
    "basic": NSL_KDD_FEATURE_NAMES[0:9],
    "content": NSL_KDD_FEATURE_NAMES[9:22],
    "temporal": NSL_KDD_FEATURE_NAMES[22:31],
    "host": NSL_KDD_FEATURE_NAMES[31:41],
}

# Mapping between paper's Table II/III compact names (without underscores) and NSL-KDD column names
PAPER_TO_NSL_KDD_NAME_MAP: dict[str, str] = {
    col.replace("_", ""): col for col in NSL_KDD_FEATURE_NAMES
}

# Paper Table III top-23 features (for comparison/documentation only; never hardcoded as selection)
PAPER_TOP_23_FEATURES: list[str] = [
    PAPER_TO_NSL_KDD_NAME_MAP[name]
    for name in [
        "dsthostsrvdiffhostrate",
        "dstbytes",
        "service",
        "flag",
        "diffsrvrate",
        "dsthostsamesrvrate",
        "protocoltype",
        "srcbytes",
        "dsthostsrvcount",
        "loggedin",
        "count",
        "srvcount",
        "serrorrate",
        "srvserrorrate",
        "dsthostserrorrate",
        "dsthostsrvserrorrate",
        "dsthostcount",
        "samesrvrate",
        "duration",
        "rerrorrate",
        "srvrerrorrate",
        "dsthostrerrorrate",
        "dsthostsamesrcportrate",
    ]
]

# Standard NSL-KDD attack subtype -> 5-class category mapping (Tavallaee et al., 2009)
NSL_KDD_ATTACK_CATEGORY_MAP: dict[str, str] = {
    "normal": "Normal",
    # DoS
    "apache2": "DoS",
    "back": "DoS",
    "land": "DoS",
    "mailbomb": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "processtable": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe",
    "mscan": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "saint": "Probe",
    "satan": "Probe",
    # R2L
    "ftp_write": "R2L",
    "guess_passwd": "R2L",
    "httptunnel": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "named": "R2L",
    "phf": "R2L",
    "sendmail": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "worm": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    # U2R
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "ps": "U2R",
    "rootkit": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
}


def map_nsl_kdd_label(raw_label: str, mode: str = "multiclass") -> str:
    """Map an NSL-KDD attack label to multiclass (Normal/DoS/Probe/R2L/U2R) or binary."""
    cleaned = str(raw_label).strip().lower().rstrip(".")
    category = NSL_KDD_ATTACK_CATEGORY_MAP.get(cleaned)
    if category is None:
        raise ValueError(f"Unknown NSL-KDD raw label: {raw_label!r}")
    if mode == "multiclass":
        return category
    if mode == "binary":
        return "Normal" if category == "Normal" else "Attack"
    raise ValueError(f"Unsupported classification mode: {mode!r}")


# CICIDS2017 label normalization and mapping to Table VI broader categories
def normalize_cicids_raw_label(raw_label: str) -> str:
    """Normalize mojibake/whitespace quirks in CICIDS2017 CSV labels."""
    text = str(raw_label).strip()
    # Common Windows-1252 / UTF-8 en-dash artifact in Thursday WebAttacks CSV
    text = text.replace("\ufffd", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text)
    return text


CICIDS_LABEL_TO_CATEGORY: dict[str, str] = {
    "BENIGN": "Normal Traffic",
    # DoS / DDoS
    "DDoS": "DoS/DDoS",
    "DoS Hulk": "DoS/DDoS",
    "DoS GoldenEye": "DoS/DDoS",
    "DoS slowloris": "DoS/DDoS",
    "DoS Slowhttptest": "DoS/DDoS",
    # Port Scanning
    "PortScan": "Port Scanning",
    # Brute Force
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    # Web Attack (handles both cleaned hyphen and raw double-space variants)
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    "Web Attack Brute Force": "Web Attack",
    "Web Attack XSS": "Web Attack",
    "Web Attack Sql Injection": "Web Attack",
    # Botnet
    "Bot": "Botnet",
    # Rare classes in CICIDS2017 not listed in paper Table VI: kept transparently as Other Attack
    "Infiltration": "Other Attack",
    "Heartbleed": "Other Attack",
}


def map_cicids_label(raw_label: str, mode: str = "multiclass") -> str:
    """Map a CICIDS2017 raw label to Table VI broader categories (plus Other Attack) or binary."""
    normalized = normalize_cicids_raw_label(raw_label)
    category = CICIDS_LABEL_TO_CATEGORY.get(normalized)
    if category is None:
        # Fallback substring matching for encoding variants like "Web Attack \x96 XSS"
        lowered = normalized.lower()
        if lowered.startswith("web attack"):
            category = "Web Attack"
        elif lowered.startswith("dos") or "ddos" in lowered:
            category = "DoS/DDoS"
        else:
            raise ValueError(f"Unknown CICIDS2017 raw label: {raw_label!r} (normalized: {normalized!r})")
    if mode == "multiclass":
        return category
    if mode == "binary":
        return "Normal" if category == "Normal Traffic" else "Attack"
    raise ValueError(f"Unsupported classification mode: {mode!r}")
