import csv
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT / "sources" if (OUT / "sources").exists() else OUT.parents[1]
E = ROOT / "major_revision" / "evidence"
IP = E / "v9_1_ip02_full_displacement"
EP = E / "v9_1_energy_transition_investment_paradoxes"
PF = E / "v9_pf_robustness"
MU = E / "v9_mu_gradient_01"
MR = E / "mr08"
ARCHIVE = MR / "full.manifest.json"
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def dump(name, obj):
    write(name, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def table(name, rows):
    rows = list(rows)
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows):
    rows = list(rows)
    fields = list(rows[0])
    return "\n".join(["| " + " | ".join(fields) + " |",
                      "| " + " | ".join(["---"] * len(fields)) + " |",
                      *["| " + " | ".join(str(row[key]).replace("|", "\\|") for key in fields) + " |"
                        for row in rows]]) + "\n"
