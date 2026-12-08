# HEOM and exact Nakajima-Zwanzig dephasing benchmarks

The four cases use \(H_S=0\), \(H_{SB}=\sigma_z\otimes B\), and \(\hbar=1\). The initial system state is \(|+x\rangle\), and the independently prepared bath is in its own ground state. The observable is normalized coherence \(f(t)=\rho_{01}(t)/\rho_{01}(0)\) on \(0\leq t\leq14\) in model units.

| Case | Physical bath | Gaussian HEOM input |
| --- | --- | --- |
| A | Linear oscillator, \((\omega,g)=(1,0.60)\), \(B=g(a+a^\dagger)\) | Complete one-mode correlation |
| B | Spin bath, \(H_B=\sigma_z/2\), \(B=0.60\sigma_x\) | Same two-point correlation as A |
| C | Quadratic oscillator, \((\omega,g)=(0.50,0.30)\), \(B=g(a^2+a^{\dagger 2})/\sqrt{2}\) | Linear oscillator at \((2\omega,g)=(1,0.30)\) |
| D | Two linear modes \((1,0.60)\) and \((0.62,0.24)\) | First mode only, with a separate complete-input control |

The reference comes from the two conditional bath Hamiltonians \(H_B\pm B\). The linear, spin and quadratic coherences follow from coherent-state overlaps, two-state precession and squeezed-vacuum overlaps, respectively. A Fock-basis refinement independently checks the quadratic result. The numerical Nakajima-Zwanzig (NZ) curves recover the exact model kernel from derivatives of the analytic coherence, then propagate its scalar Volterra equation on four time steps. This known-reference check does not measure the cost of obtaining an unknown kernel.

The HEOM implementation propagates the scaled \(01\) component with a hard tier cutoff \(L\). For the spin bath in B, the truncated kernel at \(L=1\) happens to equal the spin model's exact kernel. Deeper tiers converge to the Gaussian input model. In D the restored-input run includes both physical modes. The plots show the numerical NZ curve, while convergence errors are measured against the analytic coherence to resolve small HEOM truncation errors.

## Run

Use Python 3.10 or newer with NumPy, SciPy and Matplotlib. From the extracted archive, render both figures from the retained data without recomputing propagation:

    python compare_heom_nz.py --from-results . --output-dir figures

Recompute the four comparisons and checks, and write curves, metrics and figures:

    python compare_heom_nz.py --output-dir rerun

Use a new output directory to preserve the retained data. The CSVs contain the \(0.02\)-spaced time grid, analytic coherence (strict_nz_continuum), numerically propagated NZ coherence, reconstructed kernel, exact coherence for the HEOM input model and HEOM curves by tier. Case D also contains restored-input curves. The metrics file records the maximum absolute error on this grid, the NZ time-step checks on their finer grids, and the quadratic Fock-basis check. Last-digit errors can vary with the numerical libraries.

See [Tanimura's hierarchy formulation](https://doi.org/10.1103/PhysRevA.41.6676) and [Kidon et al. on obtaining a memory kernel from the reduced propagator](https://arxiv.org/abs/1807.07206).
