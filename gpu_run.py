"""Run EuroSAT training on CUDA and record the environment and metrics."""
import json
from pathlib import Path
import subprocess
import sys
import torch

ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime before running this script")
    subprocess.run([sys.executable,"train.py"],cwd=ROOT,check=True)
    evidence={"gpu":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,
              "torch":torch.__version__,
              "metrics":json.loads((ROOT/"results/metrics.json").read_text(encoding="utf-8"))}
    (ROOT/"results/gpu_evidence.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(json.dumps(evidence,indent=2))
