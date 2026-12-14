# Open Quantum Systems VI — When Is TCL2 Exact?

Extract reproduction.zip and run the commands in the extracted directory with Python 3.10 or newer, NumPy, SciPy and Matplotlib.

    python eight.py --output-dir rerun
    python matched.py --output-dir rerun

The first command uses traces.csv from [Part V](../nz2-exactness/reproduction.zip), included unchanged. To supply a fresh Part V result, use --input path/to/traces.csv. The Part V archive contains compare_nz.py and nz_volterra.py for recalculating this input. The second command needs no files from Part V. Both scripts write PNGs and comma-separated tables. packets.js drives the phase-space slider on the article page.

## Tables

- eight.csv contains the Part V cases (rt, mix, spin, gauss, poisson, jc_coh, jc_pop, osc) in A–H order. The columns are time then triples of reference NZ, NZ2 and TCL2. Cases A and B are z-basis populations from the positive z state, G is excited population from the excited state, and all other cases are signed normalized coherences.
- matched.csv contains normalized real coherences in model time with the same method order for each triple. References use exact overlaps or independent joint or conditional evolution. The electron starts in an equal superposition with an independent stationary environment. The kernel convention is f' = -k*f for NZ2 and f' = -f integral(k) for TCL2.
- scan.csv lists maximum absolute coherence errors against the product of N conditional spin overlaps on the grid t = 0, 0.01, ..., 14. At N = 1 NZ2 is exact analytically. Its numerical residual is retained in the table and omitted on the logarithmic axis.

## Controls

All times and energies use model units with hbar = 1. For the spin and oscillator comparisons g = 0.60 and omega = 1. Symmetric telegraph flips have rate 0.40 each way. The Gaussian process in the matched pair has the same covariance 0.36 exp(-0.80 |t|). The paired mode frequencies are 0.8 and 1.7 with couplings 0.50 and 0.33. For exchange these frequencies become positive and negative detunings from a gap of 3, each coupled at sqrt(2) times the corresponding strength.

The scripts use DOP853 tolerances 2e-12 and 2e-14. A numerical tolerance is distinct from the physical error of the second-order approximation. Part V oscillator traces include Volterra quadrature error. For the six new models the checks in matched.py require agreement within 1e-9 for the predicted identities and independent spin propagation.
