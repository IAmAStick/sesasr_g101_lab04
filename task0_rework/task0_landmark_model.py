"""Task 0 - probabilistic landmark measurement and inverse models.

Run:
    python3 task0_landmark_model.py

Dependencies: numpy, matplotlib, sympy
Creates:
    task0_plots/landmark_measurement_samples.png
    task0_plots/landmark_inverse_known_heading.png
    task0_plots/landmark_inverse_unknown_heading.png
"""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import sympy as sp


def normalize_angle(angle):
    """Wrap an angle in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def landmark_measurement(x, landmark):
    """Noise-free forward model h(x,m) -> [range, relative bearing].

    x        = [x, y, theta]  (m, m, rad)
    landmark = [mx, my]      (m, m)
    """
    x = np.asarray(x, dtype=float)
    landmark = np.asarray(landmark, dtype=float)
    if x.shape != (3,) or landmark.shape != (2,):
        raise ValueError("Expected x (3,) and landmark (2,).")
    dx, dy = landmark - x[:2]
    r = np.hypot(dx, dy)
    if r < 1e-12:
        raise ValueError("Bearing is undefined at the landmark position.")
    phi = normalize_angle(np.arctan2(dy, dx) - x[2])
    return np.array([r, phi])


def sample_landmark_model(x, landmark, sigma, rng=None):
    """Sample ONE noisy observation z=[r,phi] from p(z | x,m).

    sigma=[sigma_r (m), sigma_phi (rad)] are standard deviations.
    The real r and phi are computed from the given robot pose and landmark.
    """
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape != (2,) or np.any(sigma < 0):
        raise ValueError("sigma must contain two nonnegative std deviations.")
    rng = np.random.default_rng() if rng is None else rng
    true_z = landmark_measurement(x, landmark)
    z = true_z + rng.normal(loc=0.0, scale=sigma, size=2)
    # Gaussian errors can exceptionally produce negative ranges. Such a
    # measurement is invalid physically; return the nonnegative boundary.
    z[0] = max(0.0, z[0])
    z[1] = normalize_angle(z[1])
    return z


def landmark_jacobian(x, landmark):
    """Analytical measurement Jacobian H=dh/d[x,y,theta] (shape 2x3)."""
    x = np.asarray(x, dtype=float)
    landmark = np.asarray(landmark, dtype=float)
    if x.shape != (3,) or landmark.shape != (2,):
        raise ValueError("Expected x (3,) and landmark (2,).")
    dx, dy = landmark - x[:2]
    q = dx * dx + dy * dy
    if q < 1e-24:
        raise ValueError("Landmark Jacobian is undefined at zero range.")
    r = np.sqrt(q)
    return np.array([
        [-dx / r, -dy / r, 0.0],
        [dy / q, -dx / q, -1.0],
    ])


def compute_landmark_jacobian():
    """Differentiate the forward measurement model using SymPy.

    H = dh/d[x,y,theta] is printed as a real SymPy Matrix, with symbolic
    entries rather than manually rendered text.
    """
    x, y, theta, mx, my = sp.symbols("x y theta mx my", real=True)
    state = sp.Matrix([x, y, theta])
    h = sp.Matrix([
        sp.sqrt((mx - x)**2 + (my - y)**2),
        sp.atan2(my - y, mx - x) - theta,
    ])
    H = h.jacobian(state).applyfunc(sp.simplify)

    print("\n--- Symbolic landmark Jacobian (SymPy) ---")
    print("H = dh/d[x, y, theta] (2 x 3):")
    sp.pprint(H, use_unicode=True, wrap_line=False)
    return H


def print_numeric_matrix(name, matrix):
    """Print rows with matching outer/inner brackets on every terminal."""
    print(f"\n{name} ({matrix.shape[0]} x {matrix.shape[1]}):")
    rows = ["[" + ", ".join(f"{value: .6f}" for value in row) + "]"
            for row in np.asarray(matrix)]
    print("[" + ",\n ".join(rows) + "]")


def inverse_landmark_model(z, landmark, theta):
    """Inverse geometry: z=[range,bearing], landmark, ASSUMED theta -> pose.

    A single landmark does NOT determine (x,y,theta) uniquely.  Given an
    assumed heading theta, the candidate position is uniquely determined:
      x = mx - r*cos(theta + phi), y = my - r*sin(theta + phi).
    """
    z = np.asarray(z, dtype=float)
    landmark = np.asarray(landmark, dtype=float)
    if z.shape != (2,) or landmark.shape != (2,):
        raise ValueError("Expected z (2,) and landmark (2,).")
    r, phi = z
    if r < 0:
        raise ValueError("Range cannot be negative.")
    direction = theta + phi  # direction from robot TO landmark
    px = landmark[0] - r * np.cos(direction)
    py = landmark[1] - r * np.sin(direction)
    return np.array([px, py, normalize_angle(theta)])


def landmark_model_sample_pose(z, landmark, sigma, heading=None, rng=None):
    """Draw ONE noisy measurement then invert it into a candidate pose.

    z: noise-free/reference measurement [range, bearing].
    heading: known robot orientation in rad, or None for a uniform prior.

    With unknown heading, sample theta uniformly from [-pi,pi) BEFORE
    inverting z. This illustrates the family of possible robot poses; it is
    not a unique robot localization solution without an orientation prior.
    """
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape != (2,) or np.any(sigma < 0):
        raise ValueError("sigma must contain two nonnegative std deviations.")
    rng = np.random.default_rng() if rng is None else rng
    z_hat = np.asarray(z, dtype=float) + rng.normal(0.0, sigma, size=2)
    z_hat[0] = max(0.0, z_hat[0])
    z_hat[1] = normalize_angle(z_hat[1])
    theta = rng.uniform(-np.pi, np.pi) if heading is None else float(heading)
    return inverse_landmark_model(z_hat, landmark, theta)


def _plot_position_cloud(ax, poses, landmark, true_pose, true_z, title, color):
    ax.scatter(poses[:, 0], poses[:, 1], s=9, alpha=0.4,
               color=color, label=f"{len(poses)} candidates")
    ax.plot(*landmark, "r*", markersize=14, label="Landmark")
    ax.plot(*true_pose[:2], "ko", markersize=6, label="Actual robot pose")
    ax.add_patch(Circle(landmark, true_z[0], fill=False, ls="--",
                        lw=1.2, color="gray", label="True-range circle"))
    ax.set(title=title, xlabel="X [m]", ylabel="Y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def _save_and_display(fig, filename, output_dir, show):
    """Save a figure, then show it alone (close window to see the next)."""
    path = output_dir / filename
    fig.savefig(path, dpi=180)
    print(f"Saved: {path.resolve()}", flush=True)

    # A single plt.show() after creating all figures may put several windows
    # on top of each other in desktop backends. Showing and closing each
    # figure individually makes the three plots unambiguous.
    if show:
        backend = plt.get_backend().lower()
        if backend in {"agg", "pdf", "ps", "svg", "cairo", "template"}:
            print("  No interactive GUI backend; view the saved PNG instead.", flush=True)
        else:
            print("  Close this plot window to display the next plot.", flush=True)
            plt.show(block=True)
    plt.close(fig)


def plot_landmark_results(landmark, true_pose, true_z,
                          samples_range, samples_bearing, unknown_heading,
                          output_dir, show=True):
    """Save three plots and display them sequentially in desktop Python."""
    # First visualize the 1000 simulated raw sensor measurements per setting.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (measurements, title, color) in zip(axes, [
        (samples_range, "High range noise", "tab:blue"),
        (samples_bearing, "High bearing noise", "tab:purple"),
    ]):
        ax.scatter(np.rad2deg(measurements[:, 1]), measurements[:, 0],
                   s=9, alpha=0.4, color=color, label="Sampled measurements")
        ax.plot(np.rad2deg(true_z[1]), true_z[0], "k*", markersize=12,
                label="Noise-free measurement")
        ax.set(title=title, xlabel="Bearing [degrees]", ylabel="Range [m]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Forward landmark model: 1000 noisy sensor outputs per setting")
    fig.tight_layout()
    _save_and_display(fig, "landmark_measurement_samples.png", output_dir, show)

    # With a KNOWN heading, varying bearing changes candidate x,y positions.
    candidates_range = np.array([
        inverse_landmark_model(z, landmark, true_pose[2])
        for z in samples_range
    ])
    candidates_bearing = np.array([
        inverse_landmark_model(z, landmark, true_pose[2])
        for z in samples_bearing
    ])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    _plot_position_cloud(axes[0], candidates_range, landmark, true_pose,
                         true_z, "Known heading: high range noise", "tab:blue")
    _plot_position_cloud(axes[1], candidates_bearing, landmark, true_pose,
                         true_z, "Known heading: high bearing noise", "tab:purple")
    fig.suptitle("Inverse landmark model: candidate robot poses, heading fixed")
    fig.tight_layout()
    _save_and_display(fig, "landmark_inverse_known_heading.png", output_dir, show)

    # With UNKNOWN heading, one landmark cannot uniquely constrain position.
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    _plot_position_cloud(ax, unknown_heading, landmark, true_pose, true_z,
                         "Unknown heading: many possible robot positions",
                         "tab:green")
    fig.tight_layout()
    _save_and_display(fig, "landmark_inverse_unknown_heading.png", output_dir, show)
    return candidates_range, candidates_bearing


def main():
    parser = argparse.ArgumentParser(description="Task 0 landmark sampling and inverse model")
    parser.add_argument("--no-show", action="store_true",
                        help="Save the 3 PNG files without opening plot windows")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    n_samples = 1000
    landmark = np.array([5.0, 5.0])

    # This pose is used ONLY to simulate what a sensor would actually read.
    # The inverse functions receive measurements, NOT the true x,y position.
    true_pose = np.array([2.0, 3.0, np.deg2rad(20)])
    true_z = landmark_measurement(true_pose, landmark)

    # Same landmark, same real measurement, DIFFERENT sensor uncertainties.
    sigma_range_high = np.array([0.8, np.deg2rad(2)])
    sigma_bearing_high = np.array([0.05, np.deg2rad(30)])

    # 1000 independent noisy measurements for each uncertainty configuration.
    samples_range = np.array([
        sample_landmark_model(true_pose, landmark, sigma_range_high, rng)
        for _ in range(n_samples)
    ])
    samples_bearing = np.array([
        sample_landmark_model(true_pose, landmark, sigma_bearing_high, rng)
        for _ in range(n_samples)
    ])

    # Unknown orientation: sample a heading prior and invert each noisy z.
    unknown_heading = np.array([
        inverse_landmark_model(z, landmark, rng.uniform(-np.pi, np.pi))
        for z in samples_bearing
    ])

    # Always save beside this script, even if you run it from another folder.
    output_dir = Path(__file__).resolve().parent / "task0_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Creating 3 separate landmark plots...", flush=True)
    plot_landmark_results(landmark, true_pose, true_z, samples_range,
                          samples_bearing, unknown_heading, output_dir,
                          show=not args.no_show)
    print(f"All 3 landmark plots saved in: {output_dir}", flush=True)
    print("True landmark measurement [range m, bearing rad]:", true_z)
    compute_landmark_jacobian()
    print_numeric_matrix("Numerical H", landmark_jacobian(true_pose, landmark))
    print("\nNote: inverse model requires a heading assumption or prior;")
    print("a single range/bearing landmark does not fix the full 3D pose.")


if __name__ == "__main__":
    main()
