"""Two unconstrained beads and the auxiliary frequencies of AQCMD."""

import numpy as np
import matplotlib.pyplot as plt


def speed_ratio(angle, acceleration):
    return np.hypot(np.cos(angle), acceleration * np.sin(angle))


def check_beads(angle, acceleration):
    beads = np.array([[np.cos(angle), np.sin(angle)],
                      [np.cos(angle), -np.sin(angle)]])
    transform = np.kron(np.array([[1, 1], [1, -1]]) / np.sqrt(2), np.eye(2))
    covariance = transform.T @ np.diag([1, 1, acceleration**2, acceleration**2]) @ transform
    gradient = np.zeros(4)
    for index, direction in enumerate(np.eye(4).reshape(4, 2, 2)):
        def radius(step):
            return np.linalg.norm(beads + step * direction, axis=1).mean()
        gradient[index] = (radius(1.e-5) - radius(-1.e-5)) / 2.e-5
    numerical = np.sqrt(2 * (gradient @ covariance @ gradient))
    np.testing.assert_allclose(numerical, speed_ratio(angle, acceleration), rtol=1.e-8)
    return numerical


def geometry_plot():
    figure, (diagram, chart) = plt.subplots(2, 1, figsize=(8, 8.4), layout='constrained',
                                            gridspec_kw={'height_ratios': [1, 1.15]})
    angle = np.pi / 6
    center = np.cos(angle)
    spread = np.sin(angle)
    diagram.set_aspect('equal')
    diagram.set(xlim=(-.25, 1.68), ylim=(-.63, .63))
    diagram.axis('off')
    arc = np.linspace(-.63, .63, 150)
    diagram.plot(np.cos(arc), np.sin(arc), '--', color='#a6b3bf')
    diagram.plot([0, center], [0, 0], color='#b45022', lw=2.3)
    diagram.plot([center, center], [-spread, spread], ':', color='#596578')
    for sign in (-1, 1):
        diagram.plot([0, center], [0, sign*spread], color='#166a72', lw=2.3)
        diagram.scatter(center, sign*spread, color='#166a72', s=65, zorder=4)
        diagram.text(center+.07, sign*spread, 'bead 1' if sign>0 else 'bead 2', va='center')
    diagram.scatter(0, 0, color='#213444', s=75, zorder=4)
    diagram.scatter(center, 0, color='#b45022', marker='s', s=57, zorder=4)
    diagram.text(-.06, 0, 'O', ha='right', va='center')
    diagram.text(.34, .084, '30°', ha='center', va='center')
    diagram.text(.37, .31, '1.000 Å', rotation=30, ha='center', color='#166a72')
    diagram.annotate('centroid\n0.866 Å', (center, 0), (1.13, 0), va='center', color='#b45022',
                     arrowprops={'arrowstyle': '-', 'color': '#b45022'})
    degrees = np.linspace(0, 60, 241)
    for factor, color, style in [(16, '#166a72', '-'), (4, '#b45022', '--'), (1, '#536177', ':')]:
        values = speed_ratio(np.deg2rad(degrees), factor)
        chart.plot(degrees, values, style, color=color, lw=2.5, label=f'a = {factor}')
        for sample in [0, 15, 30, 45, 60]:
            checked = check_beads(np.deg2rad(sample), factor)
            if sample == 30:
                print(f'a={factor:2d}  RMS ratio at 30 degrees: {checked:.6f}')
                chart.scatter(sample, checked, color=color, s=43, zorder=4)
    chart.set(xlim=(0, 60), ylim=(0, 15), xlabel='Half-angle θ (degrees)',
              ylabel='RMS speed ratio', xticks=np.arange(0, 61, 10))
    chart.legend(frameon=False, loc='upper left')
    chart.grid(axis='y', alpha=.23)
    figure.savefig('aqcmd-beads.png', dpi=180)
    plt.close(figure)


def auxiliary_plot():
    beads, temperature, gamma, reference = 32, 300., 32., 2500.
    thermal = beads * 1.380649e-23 * temperature / (6.62607015e-34 * 2.99792458e10)
    modes = np.arange(beads // 2 + 1)
    springs = 2 * thermal * np.sin(np.pi * modes / beads)
    old = np.full_like(springs, gamma)
    old[1:] *= thermal / springs[1:]
    revised = gamma * thermal / np.hypot(springs, reference)
    np.testing.assert_allclose(revised * np.hypot(springs, reference), gamma * thermal)
    np.testing.assert_allclose(old[1:] * springs[1:], gamma * thermal)
    figure, axes = plt.subplots(2, 1, figsize=(8, 7.6), layout='constrained', sharex=True, sharey=True)
    for chart, physical in zip(axes, (500., 3500.)):
        for scale, label, color, style in [(old, 'Original', '#b45022', 'o--'),
                                            (revised, 'Revised', '#166a72', 's-')]:
            frequency = scale * np.hypot(springs, physical)
            chart.plot(modes, frequency / 1.e5, style, color=color, label=label, lw=1.65, ms=5)
            print(f'{physical:.0f} {label}: n=0 {frequency[0]:.1f}, n=1 {frequency[1]:.1f}, max {frequency.max():.1f} cm^-1')
        chart.set(ylabel='Scaled frequency\n($10^5$ cm$^{-1}$)', ylim=(0, 6.65), xticks=modes[::2])
        chart.set_title(f'Physical vibration: {physical:.0f} cm$^{{-1}}$', loc='left', fontsize=14)
        chart.grid(axis='y', alpha=.23)
    axes[0].legend(frameon=False, ncol=2, loc='upper right')
    axes[1].set_xlabel('Mode index |n|')
    figure.savefig('aqcmd-frequencies.png', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
    geometry_plot()
    auxiliary_plot()
