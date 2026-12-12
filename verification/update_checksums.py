"""Refresh the local repository payload manifest after intentional changes."""
import hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
excluded={'.git','.venv','__pycache__','.pytest_cache','recomputed'}
rows=[]
for p in sorted(root.rglob('*')):
    rel=p.relative_to(root)
    if not p.is_file() or p.name=='SHA256SUMS.txt' or any(x in excluded for x in rel.parts):continue
    rows.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+rel.as_posix()+'\n')
(root/'SHA256SUMS.txt').write_text(''.join(rows))
print('Checksums written:',len(rows))
