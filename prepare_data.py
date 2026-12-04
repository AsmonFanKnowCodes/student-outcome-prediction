"""Make the academic subset from UCI dataset 697."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_SHA = "3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"

def prepare(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != RAW_SHA:
        raise ValueError("Use data.csv from the pinned UCI archive.")
    raw = pd.read_csv(source, sep=";")
    raw.columns = raw.columns.str.strip()
    columns = {
        "Course": "course",
        "Daytime/evening attendance": "daytime",
        "Curricular units 1st sem (enrolled)": "enrolled",
        "Curricular units 1st sem (approved)": "passed",
        "Curricular units 1st sem (evaluations)": "evaluations",
        "Curricular units 1st sem (grade)": "grade",
        "Target": "outcome",
    }
    data = raw[list(columns)].rename(columns=columns).copy()
    assert len(data) == 4424 and not data.isna().any().any()
    assert data.groupby("course").daytime.nunique().max() == 1
    assert (data.passed <= data.enrolled).all() and (data.passed <= data.evaluations).all()
    assert data.passed.eq(0).equals(data.grade.eq(0))
    dest = ROOT / "data" / "semester.csv"
    dest.parent.mkdir(exist_ok=True)
    data.to_csv(dest, index=False, lineterminator="\n")
    print(dest.name, len(data), hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original UCI data.csv")
    prepare(parser.parse_args().source)
