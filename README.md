# Speech interleaving: reproducibility materials

Code, prepared speech inputs and numerical results for **Interleaving Depth and
the Tradeoff between Intelligibility and Delay in Wavelet Based Speech Transmission**.

Study authors: Doğan Yıldız and Gülcan Yıldız. Prepared snapshot: 12 December 2026,
version 1.0.0. This package contains the research materials; it does not assert
that the manuscript has been accepted or published. No article DOI or repository
DOI has been assigned in this snapshot.

## Study and data

The controlled transmission chain uses approximation-only level-one Haar source
coding, signed eight-bit quantization, systematic BCH(31,16,7), and interleaving
depths 1, 4, 16 and 64. Independent BSC and stationary Gilbert–Elliott bit channels
are evaluated at target raw BER 0.005, 0.01, 0.02 and 0.05; GE mean bad-state
durations are 4, 16 and 64 transmitted-bit intervals. The main design comprises
20 speakers × 20 repetitions × 64 conditions = **25,600 trial rows**. Four other
speakers belong only to the pilot.

Each prepared input is a five-second, mono, 8 kHz floating-point WAV. The source
is LibriSpeech test-clean, available from [OpenSLR SLR12](https://www.openslr.org/12/).
Attribution, preprocessing and the CC BY 4.0 speech-data license are documented
in [DATA_LICENSE.md](DATA_LICENSE.md). The original corpus archive and original
FLAC recordings are not redistributed here. The exact 24 prepared inputs are included.

## Files

| Path | Contents |
| --- | --- |
| `data/main_trials.csv` | All 25,600 original main trial rows; exact bytes from the original main archive |
| `data/main_results.zip` | Original main archive, including trials, summaries, configuration and historical plots |
| `data/pilot_results.zip` | Original four-speaker pilot archive |
| `data/wav/` | 24 prepared inputs: 20 main and four pilot |
| `data/manifest.csv` | Identities, splits, original archive members and input hashes |
| `data/*full_precision.csv` | Full-precision condition and source-reference summaries |
| `code/` | Original simulation, data preparation, dependencies and tests |
| `analysis/` | Statistical audit and additional input, error-location, bit-significance and STOI-band diagnostics |
| `figures/` | Current publication figures and vector drawing source |
| `tables/` | All twelve rounded tables exported from the revised manuscript, including the expanded timing table |
| `verification/` | Input reconstruction, checksum tools and declared numerical replay evidence |
| `CITATION.cff` | Research-material citation metadata |

The data archives and original scientific simulation code are unchanged from
the verified experiment. Figure exports inside `data/main_results.zip` are
historical; use root `figures/` for the current figures. Table CSVs retain the
manuscript's rounded display precision. Use full-precision data for calculations.

## Quick checks

From the repository root:

```bash
python verification/verify_package.py
```

This standard-library check verifies every payload listed in SHA256SUMS.txt.
The root README, citation metadata and this release's checksums describe the
prepared snapshot. Changes after upload require regenerating SHA256SUMS.txt:

```bash
python verification/update_checksums.py
python verification/verify_package.py
```

To inspect the complete trial table without installing scientific packages:

```bash
python -c "import csv; print(sum(1 for _ in csv.DictReader(open('data/main_trials.csv'))))"
```

Expected output: `25600`.

## Run the simulation

Use an isolated Python environment. The original main-run versions are recorded
in `data/main_environment.json`; the separately tested environment is recorded
in `code/requirements-tested.txt`. Do not interpret the latter as the original
run environment.

```bash
python -m venv .venv
```

Activate `.venv` using your operating system's command, then:

```bash
python -m pip install -r code/requirements.txt
cd code
python -m speechlink.run --mode analysis --data ../data --out ../recomputed/analysis
python -m speechlink.summarize ../recomputed/analysis
```

The main simulation reads only the 20 main inputs. `--mode pilot` selects the
four pilot inputs. Synthetic `demo` runs are technical checks, not publication
evidence. Use a new output directory; do not overwrite the supplied records.
Floating-point differences can depend on numerical library versions.

To run the supplied implementation tests, from `code/`:

```bash
python -m pip install -r requirements-validation.txt
python -m pytest tests
```

## Reproduce analyses and current figures

See [analysis/README.md](analysis/README.md) for commands and interpretation.
The additional diagnostics replay existing seeded realizations or analyze the
existing inputs; they introduce no new channel realizations. Confidence
intervals resample speaker means after repetitions are averaged. They are
pointwise intervals without multiplicity adjustment.

Figures 2–5 use the original condition means, thin lines and distinct markers.
No confidence shading is plotted. Their STOI intervals remain in Table A2 and
all metric intervals remain in the full-precision CSV. The timing values use
the declared 32 kbit/s source and 62 kbit/s coded line rates and represent
modeled block waiting, not measured end-to-end latency.

## Verification scope

All 24 prepared WAV hashes match the original manifest. The original-release
numerical replay covered 368 trial rows and all 20 noiseless source references;
it was a declared partial replay, not a rerun of every trial. Additional
diagnostic replay scopes and numerical tolerances are recorded in their
analysis summaries. No claim is made that all 25,600 trials were rerun for
packaging. `verification/` retains the detailed evidence and reconstruction
script for the original OpenSLR archive.

## Citation and reuse

Use `CITATION.cff` to cite these research materials. Cite the LibriSpeech source
publication when reusing its speech derivatives. Article metadata can be added
after publication. Speech-data licensing is stated in DATA_LICENSE.md; no new
open-source license is assigned to the authors' original code by this packaging
step. Third-party dependencies retain their respective licenses.
