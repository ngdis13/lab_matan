from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, NullLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from integrals import (
    cylinder, hemisphere, midpoint, rectangle, rotated_box, trapezoid_2d, triangle,
)

OUTPUT = Path(__file__).resolve().parent / "figures" / "integrals"
TABLES = Path(__file__).resolve().parent / "sections" / "integrals_tables"
SIZES_2D = (4, 8, 16, 32, 64)
SIZES_3D = (8, 16, 32, 64)
A, B, C = 2, 3, 1
R, H, ALPHA = 1, 3, np.pi / 3


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_rows(name, rows):
    row_end = " " + chr(92) * 2 + "\n"
    report = "".join(" & ".join(map(str, row)) + row_end for row in rows)
    (TABLES / f"{name}.tex").write_text(report, encoding="utf-8")


def numbers(value, exact):
    error = abs(value - exact)
    return f"{value:.8f}", f"{error:.3e}", f"{error / abs(exact):.3e}"


def error_plot(name, steps, series):
    fig, ax = plt.subplots(figsize=(4.3, 3.1), layout="constrained")
    reference = None
    h = np.asarray(steps)
    for label, errors in series.items():
        errors = np.asarray(errors)
        visible = errors > 0
        if np.any(visible):
            ax.loglog(h[visible], errors[visible], "o-", label=label)
            if reference is None:
                reference = errors[visible][0] / h[visible][0]**2
    if reference is not None:
        ax.loglog(h, 0.65 * reference * h**2, "--", color="0.5", label=r"$Ch^2$")
    ax.set(xlabel=r"Шаг $h$", ylabel=r"Абсолютная ошибка $\Delta_n$")
    ax.set_xticks(h)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(which="both", alpha=0.25)
    ax.legend()
    save(fig, name)


def double_integrals():
    cases = (
        ("rectangle", rectangle, ((0, A), (0, B)), 35, B),
        ("triangle", lambda x, y: triangle(x, y, A, B), ((0, 1), (0, 1)), 5, 1),
    )
    for name, function, bounds, exact, width in cases:
        rows = []
        errors = {"Средние прямоугольники": [], "Трапеции": []}
        for n in SIZES_2D:
            m = midpoint(function, bounds, n)
            t = trapezoid_2d(function, bounds, n)
            rows.append((n, f"{width / n:.6g}", *numbers(m, exact), *numbers(t, exact)))
            errors["Средние прямоугольники"].append(abs(m - exact))
            errors["Трапеции"].append(abs(t - exact))
        write_rows(name, rows)
        error_plot(name + "_error", [width / n for n in SIZES_2D], errors)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), layout="constrained")
    for ax, title, vertices in zip(
        axes, ("Прямоугольник", "Треугольник"),
        ([(0, 0), (A, 0), (A, B), (0, B)], [(0, 0), (A, 0), (0, B)]),
    ):
        x, y = zip(*vertices)
        ax.fill(x, y, facecolor="#bcdce9", edgecolor="#206480", linewidth=1.6)
        ax.set(xlim=(-0.2, 2.25), ylim=(-0.2, 3.25), xlabel="$x$", ylabel="$y$", title=title)
        ax.set_aspect("equal")
        ax.set_xticks(range(A + 1))
        ax.set_yticks(range(B + 1))
        ax.grid(alpha=0.25)
    save(fig, "double_domains")


def triple_integrals():
    cases = (
        ("rotation", rotated_box, lambda u, v, w: 1,
         ((0, A), (0, B), (0, C)), 28, 6),
        ("cylinder", cylinder, lambda r, theta, z: r,
         ((0, R), (0, np.pi), (0, H)), 9 * np.pi / 2, 3 * np.pi / 2),
        ("hemisphere", hemisphere, lambda r, theta, phi: r**2 * np.sin(phi),
         ((0, R), (0, 2 * np.pi), (0, np.pi / 2)), 2 * np.pi / 15, 2 * np.pi / 3),
    )
    for name, function, jacobian, bounds, exact, volume in cases:
        rows, errors = [], []
        for n in SIZES_3D:
            estimate = midpoint(function, bounds, n)
            estimated_volume = midpoint(jacobian, bounds, n)
            steps = ", ".join(f"{(right - left) / n:.6g}" for left, right in bounds)
            rows.append((n, f"({steps})", *numbers(estimate, exact),
                         *numbers(estimated_volume, volume)))
            errors.append(abs(estimate - exact))
        write_rows(name, rows)
        error_plot(name + "_error", [1 / n for n in SIZES_3D], {"Средние прямоугольники": errors})


def spatial_scale(ax, limits):
    for axis, (low, high) in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), limits):
        axis(low, high)
    ax.set_box_aspect([high - low for low, high in limits])
    ax.view_init(elev=25, azim=-55)


def rotation_domain():
    vertices = np.array([
        (0, 0, 0), (A, 0, 0), (A, B, 0), (0, B, 0),
        (0, 0, C), (A, 0, C), (A, B, C), (0, B, C),
    ])
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
             [2, 3, 7, 6], [3, 0, 4, 7]]
    co, si = np.cos(ALPHA), np.sin(ALPHA)
    rotation = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]])
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), subplot_kw={"projection": "3d"})
    for ax, points, labels, title in zip(
        axes, (vertices @ rotation.T, vertices), (("x", "y", "z"), ("u", "v", "w")),
        ("Исходная область", "После поворота осей"),
    ):
        ax.add_collection3d(Poly3DCollection(points[faces], facecolor="#80b8ce",
                                             edgecolor="#216684", alpha=0.36))
        limits = [(points[:, i].min() - 0.25, points[:, i].max() + 0.25) for i in range(3)]
        ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2], title=title)
        spatial_scale(ax, limits)
        ax.set_zticks([0, C])
    save(fig, "rotation_domain")


def curved_domains():
    fig, ax = plt.subplots(figsize=(5, 4), subplot_kw={"projection": "3d"})
    theta, z = np.meshgrid(np.linspace(0, np.pi, 61), np.linspace(0, H, 16))
    ax.plot_surface(R * np.cos(theta), R * np.sin(theta), z, color="#5babc9", alpha=0.42)
    angle = theta[0]
    for level in (0, H):
        ax.plot(R * np.cos(angle), R * np.sin(angle), np.full_like(angle, level), color="#245872")
        ax.plot([-R, R], [0, 0], [level, level], color="#245872")
    for x in (-R, R):
        ax.plot([x, x], [0, 0], [0, H], color="#245872")
    ax.plot([0, 0], [0, R], [H, H], color="#ae4b22")
    ax.text(0, 0.52, H, "$R=1$")
    ax.text(R, 0, H / 2, "$H=3$")
    ax.text(0, 0, 0.25, "$y=0$")
    ax.set(xlabel="$x$", ylabel="$y$", zlabel="$z$")
    spatial_scale(ax, [(-1.3, 1.3), (-0.3, 1.3), (0, 3.25)])
    ax.set_xticks([-R, 0, R])
    ax.set_yticks([0, R])
    ax.set_zticks([0, 1, 2, H])
    save(fig, "cylinder_domain")

    fig, ax = plt.subplots(figsize=(5, 4), subplot_kw={"projection": "3d"})
    theta, phi = np.meshgrid(np.linspace(0, 2 * np.pi, 81), np.linspace(0, np.pi / 2, 35))
    ax.plot_surface(R * np.sin(phi) * np.cos(theta), R * np.sin(phi) * np.sin(theta),
                    R * np.cos(phi), color="#5babc9", alpha=0.4)
    angle = theta[0]
    ax.plot(R * np.cos(angle), R * np.sin(angle), np.zeros_like(angle), color="#245872")
    ax.plot([0, R], [0, 0], [0, 0], color="#ae4b22")
    ax.text(0.5, 0, 0.04, "$R=1$")
    ax.text(-0.75, -0.75, 0, "$z=0$")
    ax.set(xlabel="$x$", ylabel="$y$", zlabel="$z$")
    spatial_scale(ax, [(-1.2, 1.2), (-1.2, 1.2), (0, 1.15)])
    ax.set_xticks([-R, 0, R])
    ax.set_yticks([-R, 0, R])
    ax.set_zticks([0, 0.5, R])
    save(fig, "hemisphere_domain")


def delay_contours():
    traffic = np.linspace(550, 650, 200)
    fig, ax = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
    for delay_ms in (10, 20, 25, 50):
        ax.plot(traffic, (traffic + 1000 / delay_ms) / 80, label=f"{delay_ms} мс")
    ax.scatter(600, 8, color="black", zorder=5, label="Рабочая точка")
    ax.set(xlabel=r"$\lambda$, запросов/с", ylabel="$c$, реплик")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    save(fig, "delay_levels")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    double_integrals()
    triple_integrals()
    rotation_domain()
    curved_domains()
    delay_contours()
    print("Таблицы:", TABLES)
    print("Графики:", OUTPUT)
