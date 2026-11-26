"""Task 0 - probabilistic velocity-based motion model.

Run:
    python3 task0_motion_model.py

Dependencies: numpy, matplotlib, sympy
Creates: task0_plots/motion_samples.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp


def normalize_angle(angle):
    """Wrap an angle in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _sinc_and_derivative(a):
    """Return sin(a)/a and its derivative, including the limit a -> 0."""
    if abs(a) < 1e-4:
        a2 = a * a
        return (
            1.0 - a2 / 6.0 + a2 * a2 / 120.0,
            -a / 3.0 + a * a2 / 30.0 - a * a2 * a2 / 840.0,
        )
    return np.sin(a) / a, (a * np.cos(a) - np.sin(a)) / (a * a)


def velocity_motion_model(x, u, dt):
    """Deterministic constant-(v, omega) motion, returning [x', y', theta'].

    Uses the exact circular-arc motion formula, written with sinc so that
    omega = 0 is handled without a discontinuity or division by zero.
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    if x.shape != (3,) or u.shape != (2,):
        raise ValueError("Expected x=[x,y,theta] and u=[v,omega].")

    position_x, position_y, theta = x
    v, omega = u
    half_turn = omega * dt / 2.0
    sinc, _ = _sinc_and_derivative(half_turn)
    heading_mid = theta + half_turn

    delta_x = v * dt * sinc * np.cos(heading_mid)
    delta_y = v * dt * sinc * np.sin(heading_mid)
    return np.array([
        position_x + delta_x,
        position_y + delta_y,
        normalize_angle(theta + omega * dt),
    ])


def sample_velocity_motion_model(x, u, a, dt, rng=None):
    """Draw ONE pose sample from the probabilistic velocity motion model.

    x   = [x, y, theta]                  (meters, meters, radians)
    u   = [v, omega]                     (m/s, rad/s)
    a   = [a1, a2, a3, a4, a5, a6]     (nonnegative noise coefficients)
    dt  = time interval in seconds
    rng = optional numpy.random.Generator

    Noisy velocities and extra heading drift follow the standard six-alpha
    probabilistic velocity model:
        var(v_hat)     = a1*v^2 + a2*omega^2
        var(omega_hat) = a3*v^2 + a4*omega^2
        var(gamma_hat) = a5*v^2 + a6*omega^2
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    a = np.asarray(a, dtype=float)
    if x.shape != (3,) or u.shape != (2,) or a.shape != (6,):
        raise ValueError("Expected x (3,), u (2,), a (6,).")
    if np.any(a < 0):
        raise ValueError("Noise coefficients must be nonnegative.")

    rng = np.random.default_rng() if rng is None else rng
    v, omega = u
    std_v = np.sqrt(a[0] * v**2 + a[1] * omega**2)
    std_omega = np.sqrt(a[2] * v**2 + a[3] * omega**2)
    std_gamma = np.sqrt(a[4] * v**2 + a[5] * omega**2)

    v_hat = v + rng.normal(0.0, std_v)
    omega_hat = omega + rng.normal(0.0, std_omega)
    gamma_hat = rng.normal(0.0, std_gamma)

    # The angular drift is added EVEN if omega_hat is nearly zero.
    pose = velocity_motion_model(x, [v_hat, omega_hat], dt)
    pose[2] = normalize_angle(pose[2] + gamma_hat * dt)
    return pose


def motion_jacobians(x, u, dt):
    """Numerical analytic Jacobians G=dg/dx (3x3), V=dg/du (3x2).

    Derivatives are for the deterministic mean motion g(x, u), not a
    particular draw of random noise. They are also valid for omega = 0.
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    if x.shape != (3,) or u.shape != (2,):
        raise ValueError("Expected x (3,) and u (2,).")
    theta = x[2]
    v, omega = u
    half_turn = omega * dt / 2.0
    sinc, dsinc = _sinc_and_derivative(half_turn)
    heading_mid = theta + half_turn
    cos_mid, sin_mid = np.cos(heading_mid), np.sin(heading_mid)
    dx = v * dt * sinc * cos_mid
    dy = v * dt * sinc * sin_mid

    G = np.array([
        [1.0, 0.0, -dy],
        [0.0, 1.0, dx],
        [0.0, 0.0, 1.0],
    ])
    V = np.array([
        [dt * sinc * cos_mid,
         v * dt**2 / 2.0 * (dsinc * cos_mid - sinc * sin_mid)],
        [dt * sinc * sin_mid,
         v * dt**2 / 2.0 * (dsinc * sin_mid + sinc * cos_mid)],
        [0.0, dt],
    ])
    return G, V


def compute_motion_jacobians():
    """Derive and print the full symbolic G and V matrices using SymPy.

    G = dg/d[x,y,theta], V = dg/d[v,omega]. The derivatives are evaluated
    symbolically (not hand-written); together() combines fractions to make
    the matrix display easier to read in an ordinary terminal.
    """
    x, y, theta, v, w, dt = sp.symbols("x y theta v w dt", real=True)
    state = sp.Matrix([x, y, theta])
    command = sp.Matrix([v, w])
    g = sp.Matrix([
        x + (v / w) * (sp.sin(theta + w * dt) - sp.sin(theta)),
        y - (v / w) * (sp.cos(theta + w * dt) - sp.cos(theta)),
        theta + w * dt,
    ])

    G = g.jacobian(state).applyfunc(sp.simplify)
    V = g.jacobian(command).applyfunc(sp.simplify)

    print("\n--- Symbolic motion model Jacobians (SymPy) ---")
    print("G = dg/d[x, y, theta] (3 x 3):")
    sp.pprint(G, use_unicode=True, wrap_line=False)
    print("\nV = dg/d[v, w] (3 x 2):")
    sp.pprint(V, use_unicode=True, wrap_line=False)
    print("\nThese are the exact symbolic derivatives for w != 0.")
    print("Use motion_jacobians(x, u, dt) for the numerically stable w = 0 limit.")
    return G, V


def print_numeric_matrix(name, matrix):
    """Print rows with matching outer/inner brackets on every terminal."""
    print(f"\n{name} ({matrix.shape[0]} x {matrix.shape[1]}):")
    rows = ["[" + ", ".join(f"{value: .6f}" for value in row) + "]"
            for row in np.asarray(matrix)]
    print("[" + ",\n ".join(rows) + "]")


def plot_motion_samples(x0, u, dt, samples_linear, samples_angular, output_path):
    """Compare 500 possible NEXT poses under linear vs angular noise.

    Keep physical X and Y scales equal and use a longer dt so the curved
    motion and both types of uncertainty are easy to distinguish.
    """
    mean_pose = velocity_motion_model(x0, u, dt)
    times = np.linspace(0.0, dt, 100)
    nominal_path = np.array([velocity_motion_model(x0, u, t) for t in times])

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), sharex=True,
                             sharey=True, constrained_layout=True)
    configurations = [
        (samples_linear, "High linear-velocity noise", "tab:red"),
        (samples_angular, "High angular-velocity noise", "tab:green"),
    ]

    # Same visible coordinate window for a fair comparison between plots.
    all_positions = np.vstack((samples_linear[:, :2], samples_angular[:, :2],
                               nominal_path[:, :2]))
    low = all_positions.min(axis=0)
    high = all_positions.max(axis=0)
    pad = max(0.18, 0.08 * np.max(high - low))

    for ax, (samples, title, color) in zip(axes, configurations):
        ax.plot(nominal_path[:, 0], nominal_path[:, 1], "k--", lw=1.5,
                label="Noise-free trajectory")
        ax.scatter(samples[:, 0], samples[:, 1], s=13, alpha=0.38,
                   color=color, label=f"{len(samples)} sampled end positions")
        # Fixed-length arrows depict the *final orientation* of 20 samples.
        orientations = samples[::25]
        arrow_length = 0.14
        ax.quiver(orientations[:, 0], orientations[:, 1],
                  arrow_length * np.cos(orientations[:, 2]),
                  arrow_length * np.sin(orientations[:, 2]),
                  angles="xy", scale_units="xy", scale=1,
                  color="0.2", alpha=0.7, width=0.003,
                  label="Sampled headings (every 25th)")
        ax.plot(x0[0], x0[1], "bo", markersize=8, label="Initial pose")
        ax.plot(mean_pose[0], mean_pose[1], "k*", markersize=14,
                label="Noise-free final pose")
        ax.set(title=title, xlabel="X [m]", ylabel="Y [m]")
        ax.set_xlim(low[0] - pad, high[0] + pad)
        ax.set_ylim(low[1] - pad, high[1] + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="best")

    fig.suptitle(f"Velocity motion model: 500 samples per setting  |  "
                 f"v={u[0]:g} m/s, omega={u[1]:g} rad/s, dt={dt:g} s",
                 fontsize=14)
    fig.savefig(output_path, dpi=180)
    return fig


def main():
    rng = np.random.default_rng(42)
    n_samples = 500
    dt = 2.5  # Longer prediction interval makes the pose spread visible.
    x0 = np.array([2.0, 4.0, 0.0])       # [x, y, theta]
    u = np.array([0.8, 0.4])             # [v, omega]

    # Higher a1/a2: uncertainty in travelled distance.
    a_linear_high = [0.1, 0.05, 0.001, 0.001, 0.001, 0.001]
    # Higher a3/a4/a5/a6: uncertainty in turning and final heading.
    a_angular_high = [0.001, 0.001, 0.2, 0.2, 0.05, 0.05]

    samples_linear = np.array([
        sample_velocity_motion_model(x0, u, a_linear_high, dt, rng)
        for _ in range(n_samples)
    ])
    samples_angular = np.array([
        sample_velocity_motion_model(x0, u, a_angular_high, dt, rng)
        for _ in range(n_samples)
    ])

    output_dir = Path(__file__).resolve().parent / "task0_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "motion_samples.png"
    plot_motion_samples(x0, u, dt, samples_linear, samples_angular, path)
    print(f"Saved {path} ({n_samples} samples per noise configuration)")

    compute_motion_jacobians()
    G, V = motion_jacobians(x0, u, dt)
    print_numeric_matrix("Numerical G", G)
    print_numeric_matrix("Numerical V", V)
    plt.show()


if __name__ == "__main__":
    main()
