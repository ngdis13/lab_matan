"""Численные эксперименты для разделов 3.5 и 3.6 (вариант 3).

Запуск:
    python solution.py
    python experiments.py

Нужны NumPy и Matplotlib.
"""

import numpy as np


# Параметры варианта 3
MU = 80.0
LAMBDA = 600.0
C = 8.0
A_COST = 1.0
B_COST = 1.0
MU2 = 120.0
N = 16.0
DELTA_LAMBDA = 20.0
DELTA_C = 0.1


def delay(lam, c, mu=MU):
    """Равновесная задержка."""
    reserve = mu * c - lam
    if reserve <= 0:
        raise ValueError("Нужен положительный запас мощности")
    return 1.0 / reserve


def cost(c1, c2):
    """Затраты двух последовательных звеньев."""
    s1 = MU * c1 - LAMBDA
    s2 = MU2 * c2 - LAMBDA
    if s1 <= 0 or s2 <= 0:
        return np.inf
    return A_COST * (c1 + c2) + B_COST * LAMBDA * (1 / s1 + 1 / s2)


def cost_gradient(c1, c2):
    """Аналитический градиент затрат."""
    s1 = MU * c1 - LAMBDA
    s2 = MU2 * c2 - LAMBDA
    return np.array([
        A_COST - B_COST * LAMBDA * MU / s1**2,
        A_COST - B_COST * LAMBDA * MU2 / s2**2
    ])


def partial(f, x, i, h, central=True):
    """Частная производная численной разностью."""
    e = np.zeros_like(x, dtype=float)
    e[i] = h
    if central:
        return (f(x + e) - f(x - e)) / (2 * h)
    return (f(x + e) - f(x)) / h


def numerical_gradient(f, x, h=1e-5):
    """Градиент из центральных разностей."""
    return np.array([partial(f, x, i, h) for i in range(len(x))])


def equilibrium(u0):
    """Равновесные очередь и ресурс регулятора."""
    q_star = u0 / (1 - u0)
    c_star = LAMBDA / (MU * u0)
    return q_star, c_star


def regulator_rhs(q, c, u0, k, lam=LAMBDA):
    """Правая часть динамической системы."""
    u = q / (1 + q)
    dq = lam - MU * c * u
    dc = k * c * (u / u0 - 1)
    return dq, dc


def simulate_regulator(u0, k, dt, duration, q_start=None, c_start=None,
                       traffic=None, tau=0.0):
    """Решение методом Эйлера; tau задаёт задержку в сигнале регулятора."""
    q_star, c_star = equilibrium(u0)
    if q_start is None:
        q_start = q_star + 0.02
    if c_start is None:
        c_start = c_star + 0.02

    steps = int(round(duration / dt))
    times = np.arange(steps + 1) * dt
    q = np.zeros(steps + 1)
    c = np.zeros(steps + 1)
    q[0], c[0] = q_start, c_start
    delay_steps = int(round(tau / dt))

    for n in range(steps):
        lam = LAMBDA if traffic is None else traffic(times[n])
        u = q[n] / (1 + q[n])
        old_index = max(0, n - delay_steps)
        old_u = q[old_index] / (1 + q[old_index])

        dq = lam - MU * c[n] * u
        dc = k * c[n] * (old_u / u0 - 1)
        q[n + 1] = max(0.0, q[n] + dt * dq)
        c[n + 1] = max(1e-8, c[n] + dt * dc)

    return times, q, c


def euler_step_limit(eigenvalues):
    """Теоретическая граница шага Эйлера."""
    limits = []
    for value in eigenvalues:
        if abs(value.imag) < 1e-12:
            if value.real < 0:
                limits.append(2 / abs(value.real))
        else:
            limits.append(-2 * value.real / abs(value)**2)
    return min(limits)


def has_flapping(values, equilibrium_value, initial_tolerance=1e-4):
    """Проверяет несколько пересечений равновесного уровня после возмущения."""
    deviation = np.asarray(values, dtype=float) - equilibrium_value
    if len(deviation) < 4:
        return False

    # Игнорируем только хвост, в котором отклонение стало сравнимо
    # с численной погрешностью; начальные колебания сохраняем.
    tolerance = max(1e-7, initial_tolerance * abs(deviation[0]))
    significant = deviation[np.abs(deviation) > tolerance]
    if len(significant) < 4:
        return False

    crossings = np.count_nonzero(
        np.sign(significant[1:]) != np.sign(significant[:-1])
    )
    return crossings >= 3


def find_flapping_threshold(u0, dt=0.001, duration=30.0):
    """Ищет порог колебаний бисекцией по результатам моделирования Эйлером."""
    q_star, c_star = equilibrium(u0)
    a_value = LAMBDA * (1 - u0)**2 / u0
    low, high = 0.0, 10.0 * a_value / 4.0

    def oscillatory(k):
        _, _, c_values = simulate_regulator(
            u0, k, dt, duration, q_star + 0.02, c_star + 0.02
        )
        return has_flapping(c_values, c_star)

    # Верхняя граница должна соответствовать отчётливо колебательному режиму.
    if not oscillatory(high):
        raise RuntimeError("Не удалось обнаружить колебания на верхней границе поиска")

    for _ in range(25):
        middle = (low + high) / 2
        if oscillatory(middle):
            high = middle
        else:
            low = middle
    return high


def unconstrained_optimum():
    """Аналитический минимум затрат без ограничения общего ресурса."""
    r1 = LAMBDA / MU
    r2 = LAMBDA / MU2
    c1 = r1 + np.sqrt(B_COST * LAMBDA / (A_COST * MU))
    c2 = r2 + np.sqrt(B_COST * LAMBDA / (A_COST * MU2))
    return c1, c2


def constrained_optimum():
    """Минимум при условии c1 + c2 = N."""
    r1, r2 = LAMBDA / MU, LAMBDA / MU2
    extra = N - r1 - r2
    if extra <= 0:
        raise ValueError("Недостаточно общего ресурса")
    c1 = r1 + extra * np.sqrt(r1) / (np.sqrt(r1) + np.sqrt(r2))
    return c1, N - c1


def gradient_descent(start, step, decreasing=False, max_iter=20000):
    """Градиентный спуск с уменьшением шага при неудачном переходе."""
    point = np.array(start, dtype=float)
    path = [point.copy()]
    for number in range(max_iter):
        f = lambda x: cost(x[0], x[1])
        grad = numerical_gradient(f, point)
        eta = step * (0.97**number if decreasing else 1.0)
        old_value = f(point)

        while eta > 1e-12:
            new_point = point - eta * grad
            new_value = f(new_point)
            if np.isfinite(new_value) and new_value < old_value:
                break
            eta *= 0.5
        else:
            break

        point = new_point
        path.append(point.copy())
        if np.linalg.norm(eta * grad) < 1e-8:
            break

    return point, cost(*point), len(path) - 1, np.array(path)


def daily_traffic(t):
    """Суточная синусоида и всплеск длительностью 600 секунд."""
    factor = 1 + 0.2 * np.sin(2 * np.pi * t / 86400)
    if 43200 <= t <= 43800:
        factor += 0.5
    return LAMBDA * factor


def average_daily_cost(u0, k, dt=5.0, tau=60.0):
    """Средние затраты за сутки при переменном трафике."""
    q0, c0 = equilibrium(u0)
    times, q, c = simulate_regulator(
        u0, k, dt, 86400, q0, c0, daily_traffic, tau
    )
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(c)):
        return np.inf
    if max(np.max(q), np.max(c)) > 1e4:
        return np.inf
    values = A_COST * c + B_COST * q
    return float(np.trapezoid(values, times) / times[-1])


def optimize_realistic(start, dt=5.0, tau=60.0, max_iter=20):
    """Масштабированный градиентный спуск по средним затратам с задержкой."""
    point = np.array(start, dtype=float)
    path = [point.copy()]
    scales = np.array([0.02, 0.005])

    def objective(x):
        if not (0.05 < x[0] < 0.99 and x[1] > 0):
            return np.inf
        return average_daily_cost(x[0], x[1], dt, tau)

    for _ in range(max_iter):
        hu = 0.001
        hk = max(1e-5, point[1] * 0.1)
        grad = np.array([
            (objective([point[0] + hu, point[1]]) -
             objective([point[0] - hu, point[1]])) / (2 * hu),
            (objective([point[0], point[1] + hk]) -
             objective([point[0], point[1] - hk])) / (2 * hk)
        ])
        scaled_grad = grad * scales
        norm = np.linalg.norm(scaled_grad)
        if not np.isfinite(norm) or norm < 1e-8:
            break

        direction = scaled_grad / norm
        old_value = objective(point)
        eta = 0.05
        accepted = False
        for _ in range(20):
            new_point = point - eta * direction * scales
            new_value = objective(new_point)
            if np.isfinite(new_value) and new_value < old_value - 1e-6:
                accepted = True
                break
            eta *= 0.5

        if not accepted:
            break

        point = new_point
        path.append(point.copy())
        if np.linalg.norm(eta * direction * scales) < 1e-5:
            break

    return point, objective(point), np.array(path)
