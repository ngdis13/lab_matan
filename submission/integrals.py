import numpy as np


def midpoint(function, bounds, n):
    steps = [(right - left) / n for left, right in bounds]
    axes = [
        left + (np.arange(n) + 0.5) * step
        for (left, _), step in zip(bounds, steps)
    ]
    grid = np.meshgrid(*axes, indexing="ij", sparse=True)
    values = np.broadcast_to(function(*grid), (n,) * len(bounds))
    return float(np.sum(values) * np.prod(steps))


def trapezoid_2d(function, bounds, n):
    (left_x, right_x), (left_y, right_y) = bounds
    x = np.linspace(left_x, right_x, n + 1)
    y = np.linspace(left_y, right_y, n + 1)
    weights = np.ones(n + 1)
    weights[[0, -1]] = 0.5
    values = function(x[:, None], y[None, :])
    area = (right_x - left_x) * (right_y - left_y) / n**2
    return float(area * np.sum(values * weights[:, None] * weights[None, :]))


def rectangle(x, y):
    return x**2 + x * y + y**2


def triangle(xi, eta, a, b):
    x = a * xi
    y = b * (1 - xi) * eta
    return (x + y) * a * b * (1 - xi)


def rotated_box(u, v, w):
    return u**2 + v**2 + w**2


def cylinder(r, theta, z):
    return (1 + r**2 + z) * r


def hemisphere(r, theta, phi):
    return r**4 * np.cos(phi)**2 * np.sin(phi)
