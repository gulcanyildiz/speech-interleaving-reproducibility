# Verification scope and outcome

Verification date: 24 November 2026.

1. The 346,663,984-byte original `test-clean.tar.gz` was downloaded from OpenSLR.
   Its MD5 matches the official OpenSLR checksum list. Its SHA-256 matches the
   archive SHA-256 retained in the original experiment's `dataset_info.json`.
2. The original preparation code repeated the deterministic selection of four
   pilot and twenty main speakers and their utterances. All 24 original FLAC
   hashes match the original manifest.
3. All 24 prepared FLOAT WAV files match their originally recorded complete-file
   SHA-256 hashes. Their format is mono, 8 kHz, 40,000 samples each. The libsndfile
   PEAK timestamp was restored against the original hash; the audio sample bytes
   were not edited during that metadata restoration. Per-file details are in
   `input_hash_comparison.csv` and `input_verification.json`.
4. The scientific `core.py` and `run.py` combined hash matches the original main
   run. A declared subset of 368 trial rows and all 20 source-only references was
   recalculated from the verified inputs. Every checked value matches within
   absolute and relative tolerances of 1e-10. The largest observed absolute
   difference was 3.552713678800501e-15. BER and MSE values matched exactly in
   these checks. See `numerical_replay.json` and `replayed_rows.csv`.
5. The original archive still contains all 25,600 main trial rows. The other
   25,232 rows were not replayed in this audit. No original numerical results
   were replaced, revised, or regenerated for publication by this release.

`SHA256SUMS.txt` at the package root lists the distributed files. Run
`python verification/verify_package.py` from the package root to verify them.

This repository distributes the verified scientific materials and current figure/table exports.
