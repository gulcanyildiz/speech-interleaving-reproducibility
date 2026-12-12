"""Verify every distributed file against SHA256SUMS.txt (standard library only)."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
checked = 0
failures = []
for line in (root / 'SHA256SUMS.txt').read_text().splitlines():
    expected, relative = line.split('  ', 1)
    path = root / relative
    if not path.is_file():
        failures.append((relative, 'missing'))
        continue
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    checked += 1
    if h.hexdigest() != expected:
        failures.append((relative, 'hash mismatch'))
print('Files checked:', checked)
print('Failures:', failures)
if failures:
    raise SystemExit(1)
