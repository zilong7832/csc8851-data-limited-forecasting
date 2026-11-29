"""Build the self-contained extension from the repository and a completed original run."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--original',type=Path,required=True,help='Extracted Team17_RESULTS directory')
p.add_argument('--out',type=Path,required=True,help='New package directory')
a=p.parse_args()
here=Path(__file__).resolve().parent
repo=here.parent
a.out.mkdir(parents=True,exist_ok=False)
for name in ['completed_analysis.py','ts_methods.py','run_supplement.py','make_diagnostic_figures.py','README.md','inputs_sha256.json']:
    shutil.copy2(here/name,a.out/name)
for name in ['models.py','data.py','data/ETTh1.csv','data/ETTh2.csv','final/__init__.py','final/protocol.py','final/engine.py','final/summarize.py']:
    dst=a.out/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/name,dst)
target=a.out/'original';(target/'checkpoints').mkdir(parents=True)
shutil.copy2(a.original/'test_by_seed.csv',target/'test_by_seed.csv')
rows=pd.read_csv(target/'test_by_seed.csv')
for row in rows.query("model in ['linear','transformer'] and variant=='main'").itertuples():
    name=f'{row.dataset}_h{row.horizon}_p{row.percent}_{row.model}_main_lr{row.lr:g}_s{row.seed}.pt'
    shutil.copy2(a.original/'checkpoints'/name,target/'checkpoints'/name)
# An independently reproduced original GPU run can legitimately differ in binary weights.
# Pin that run's own files; retain the published manifest separately for exact comparisons.
pinned=json.loads((here/'inputs_sha256.json').read_text())
sources=[k for k in pinned if not k.startswith('original/')]
originals=[str(v.relative_to(a.out)) for v in target.rglob('*') if v.is_file()]
actual={k:hashlib.sha256((a.out/k).read_bytes()).hexdigest() for k in sources+originals}
for k in pinned:
    if not k.startswith('original/') and actual[k]!=pinned[k]:raise ValueError(f'Unexpected source/data change: {k}')
(a.out/'inputs_sha256.json').write_text(json.dumps(actual,indent=2)+'\n')
print('Ready in',a.out)
