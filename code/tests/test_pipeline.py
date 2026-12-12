import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def test_full_demo_budget_pairing_resume_and_summary(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path/"demo"
    env = dict(os.environ, MPLCONFIGDIR=str(tmp_path/"mpl"))
    command = [sys.executable,"-m","speechlink.run","--mode","demo","--out",str(out)]
    subprocess.run(command,cwd=root,env=env,check=True,capture_output=True)
    before = hashlib.sha256((out/"trials.csv").read_bytes()).hexdigest()
    subprocess.run(command,cwd=root,env=env,check=True,capture_output=True)
    after = hashlib.sha256((out/"trials.csv").read_bytes()).hexdigest()
    assert before == after
    with (out/"trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==96
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ["clip_id","repeat","target_ber","bad_mean"])
        groups.setdefault(key,[]).append(row)
    for values in groups.values():
        assert len({v["raw_ber"] for v in values})==1
        assert len({v["coded_bits"] for v in values})==1
        assert len({v["padding_bits"] for v in values})==1
        assert {int(v["depth"]) for v in values}=={1,4,16,64}
        assert all(np.isnan(float(v["stoi"])) for v in values)
    subprocess.run([sys.executable,"-m","speechlink.summarize",str(out)],cwd=root,env=env,
                   check=True,capture_output=True)
    assert (out/"summary.csv").exists()
    assert (out/"figures/decoded_ber.png").stat().st_size > 1000
