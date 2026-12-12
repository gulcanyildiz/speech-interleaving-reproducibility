# Speech transmission simulation code

This is the original scientific simulation used for the supplied pilot and main
results. The core.py and run.py files retain the original recorded combined
SHA-256. Exact prepared speech inputs are supplied in ../data/wav/.

Read the package-root README.md for installation, full simulation, source-input
reconstruction, data licensing, and the scope of the numerical replay audit.
From this directory, the main simulation command is:

    python -m speechlink.run --mode analysis --data ../data --out ../recomputed/analysis

The synthetic demo mode is for technical checks only and is not paper evidence.
