"""Exploratory data analysis helpers for notebooks/01_eda_data_and_shift.ipynb.

Training-side only (numpy, scipy, pandas, scikit-learn, matplotlib): never imported by
``model.py`` or ``tsclf.inference``.

Modules
-------
data     load the splits as in-memory arrays (optionally a class-stratified subsample)
clean    NaN interpolation, despiking, level removal: the "prepared" view of a split
stats    per-sample statistics (scale, noise, spectra, correlations, higher-order moments)
compare  distribution comparisons: AUC with bootstrap CI, adversarial validation, pairs
plots    the plotting helpers and the validated colour palette
"""
