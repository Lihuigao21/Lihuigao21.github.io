# Strict NZ and second-order NZ2 in eight channels

The time window is \(0\le t\le14\) with \(\hbar=1\), in the model units of each case. The coherence is normalized as \(f(t)=\rho_{01}(t)/\rho_{01}(0)\). The population \(p_0(t)=\langle0|\rho_S(t)|0\rangle\) in A and B is a \(\sigma_z\) basis population while the system Hamiltonian is proportional to \(\sigma_x\). In G, \(p_e(t)\) is the Jaynes-Cummings excited-state population. All quantum preparations are factorized. Telegraph noise starts independently of the system in its equal-weight stationary distribution.

| Panel | Model and parameters | Observable |
| --- | --- | --- |
| A | Symmetric random telegraph noise. \(H_S=0.55\sigma_x\), fluctuating Hamiltonian \(\pm0.60\sigma_z\) and flip rate \(0.40\) in each direction. | \(p_0\) |
| B | Commuting bath spin in the maximally mixed state. \(H_S=0.55\sigma_x\), \(H_B=0.50\tau_z\), \(H_{SB}=0.60\sigma_z\otimes\tau_z\). | \(p_0\) |
| C | Precessing bath spin initialized in the ground state. \(H_S=0\), \(H_B=0.50\tau_z\), \(H_{SB}=0.60\sigma_z\otimes\tau_x\). | \(f\) |
| D, E | Gaussian and symmetric Poisson white noise with \(H(t)=\xi(t)\sigma_z\). The Poisson kick rate is \(r=0.40\) with angles \(\pm\theta=\pm1.20\). Both covariances are \(0.576\delta(t-s)\). | \(f\) |
| F, G | Resonant one-mode Jaynes-Cummings model in the interaction picture. The mode starts in vacuum, \(g=0.60\), with at most one excitation. | \(f\), \(p_e\) |
| H | Vacuum harmonic bath. \(H_S=0\), \(H_B=a^\dagger a\), \(H_{SB}=0.60\sigma_z\otimes(a+a^\dagger)\). | \(f\) |

In A, B, C, F and G, the same retained and complementary projections are used in both calculations. Strict NZ propagates the full complementary generator. NZ2 retains its free part in the kernel. Both are integrated as coupled ODEs with DOP853 (relative tolerance \(2\times10^{-12}\), absolute tolerance \(2\times10^{-14}\)). The strict reduced maps were checked element by element against unprojected joint propagation, with a largest discrepancy of \(8.12\times10^{-12}\). The complete NZ/NZ2 maps and kernels were also compared for A, B and C. The analytic Jaynes-Cummings checks give \(\cos(gt)\) for both coherences, \(\cos^2(gt)\) for strict population and \(\cos(\sqrt{2}gt)\) for NZ2 population.

D and E use analytic time-local white-noise solutions. With full-axis covariance \(\kappa\delta(t-s)\), the strict Gaussian result and both second-order results are \(e^{-2\kappa t}\). The strict symmetric Poisson result is \(\exp[r(\cos 2\theta-1)t]\), with \(\kappa=r\theta^2\).

In H, the strict kernel is recovered from the time derivatives of the analytic coherence using a Volterra equation, then used to propagate the convolution. The NZ2 convolution is independently propagated with \(4g^2\cos(\omega t)\). Both use trapezoidal quadrature and are checked against their respective analytic solutions. Halving the time step from \(0.01\) through \(0.000625\) reduces the error by a factor of approximately four per step. The finest-grid errors are \(1.73\times10^{-7}\) for strict NZ and \(5.05\times10^{-7}\) for NZ2, below the \(2\times10^{-6}\) threshold. The coarser \(0.00125\) NZ2 result narrowly exceeds it. Figure traces and reported maximum NZ/NZ2 differences use the common \(0.01\) output grid.

C and H have the same two-point function \(g^2e^{-i\omega t}\). Their NZ2 curves represent the same analytic solution up to numerical integration error, while their strict curves differ.

## Reproduce

Use Python 3.10 or newer with NumPy, SciPy and Matplotlib. The retained computations used Python 3.10.9, NumPy 2.2.6, SciPy 1.15.3 and Matplotlib 3.10.9. To redraw both PNGs from the supplied time series after extracting the archive:

    python render.py --input-dir . --output-dir figures

To recalculate and redraw in a separate directory:

    python compare_nz.py --output-dir rerun
    python render.py --input-dir rerun --output-dir rerun

The traces CSV contains all plotted samples. The kernels CSV has the scalar kernels for the Jaynes-Cummings and oscillator cases, with the convention \(\dot u=-K*u\). The metrics JSON records the model parameters, independent checks and maximum absolute differences on the output grid. The archive preserves the accepted numerical text with LF line endings.

## References

- [Quantum Dynamics in a Fluctuating Environment](https://www.mdpi.com/1099-4300/21/11/1040) discusses the exact equation for symmetric telegraph noise.
- [Vacchini and Breuer, Phys. Rev. A 81, 042103](https://arxiv.org/html/1002.2172) derive exact coherence and population kernels for the Jaynes-Cummings model.
- [Funo and Ishizaki, Phys. Rev. Lett. 132, 170402](https://arxiv.org/abs/2312.00376) discuss the Poisson white-noise bath.
- [Doll et al., Chem. Phys. 347, 243-249](https://arxiv.org/abs/0707.3938) discuss harmonic pure dephasing.
