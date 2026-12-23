# Continuous-variable quantum optics — numerical illustrations

Python scripts accompanying thesis concepts. Install NumPy, SciPy, Matplotlib and, for the QuTiP examples, QuTiP. Use Python 3.12 and run individual scripts. `python -m unittest discover -s tests -v` checks the pure Gaussian-information formulas and the discrete 2D noise convolution.

**Scope corrections:** The previous CV-QKD script used the same expression for mutual information and the Holevo quantity, so its secret-key-rate and secure-distance claims were invalid. It is replaced by a classical Gaussian mutual-information sensitivity illustration, with input- and output-referred noise explicitly separated. No Eve model or security proof is provided. The lower-noise curve is a stipulated counterfactual, not evidence that local-oscillator calibration physically removes that noise.

The non-Gaussian Wigner example uses an actual two-dimensional Gaussian smoothing of the sampled Wigner distribution, a forward displacement-noise model, not an inverse or recovery procedure. Prior plots showing recovered Wigner functions or secure distance are superseded. Wigner negativity is sufficient but not necessary for nonclassicality; a nonzero field mean is a different condition.
