"""Запуск численных экспериментов для варианта 3."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from solution import (
    MU, LAMBDA, C, A_COST, B_COST, MU2, N, DELTA_LAMBDA, DELTA_C,
    delay, cost, cost_gradient, partial, numerical_gradient,
    equilibrium, simulate_regulator, euler_step_limit,
    find_flapping_threshold, unconstrained_optimum,
    constrained_optimum, gradient_descent, average_daily_cost,
    optimize_realistic
)

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)


def main():
    print("Вариант 3: mu=80, lambda=600, c=8, mu2=120, N=16")
    s = MU * C - LAMBDA
    t0 = delay(LAMBDA, C)
    print(f"Запас мощности s = {s:.3f}")
    print(f"Равновесная задержка T = {t0:.6f} с")

    # 1. Ошибка численного дифференцирования.
    point = np.array([LAMBDA, C])
    f = lambda x: delay(x[0], x[1])
    exact = 1 / s**2
    h_values = np.logspace(-7, 0, 100)
    errors_forward, errors_central = [], []
    for h in h_values:
        errors_forward.append(abs(partial(f, point, 0, h, False) - exact))
        errors_central.append(abs(partial(f, point, 0, h, True) - exact))

    best_forward = h_values[np.argmin(errors_forward)]
    best_central = h_values[np.argmin(errors_central)]
    print("\nЧисленное дифференцирование:")
    print(f"Точная производная dT/dlambda = {exact:.10e}")
    print(f"Лучший шаг односторонней разности: {best_forward:.3e}")
    print(f"Лучший шаг центральной разности: {best_central:.3e}")

    plt.figure()
    plt.loglog(h_values, errors_forward, label="Односторонняя разность")
    plt.loglog(h_values, errors_central, label="Центральная разность")
    plt.xlabel("Шаг h")
    plt.ylabel("Абсолютная ошибка")
    plt.title("Ошибка численного дифференцирования")
    plt.grid(True, which="both")
    plt.legend()
    plt.savefig(FIGURES / "derivative_error.pdf")
    plt.close()

    # 2. Прогнозы Тейлора для изменения только трафика.
    h = np.linspace(0, 0.98 * s, 100)
    exact_values = 1 / (s - h)
    p1 = 1 / s + h / s**2
    p2 = p1 + h**2 / s**3
    p3 = p2 + h**3 / s**4

    plt.figure()
    plt.plot(h, abs(p1 - exact_values), label="Первый порядок")
    plt.plot(h, abs(p2 - exact_values), label="Второй порядок")
    plt.plot(h, abs(p3 - exact_values), label="Третий порядок")
    plt.xlabel("Приращение трафика h, запросов/с")
    plt.ylabel("Абсолютная ошибка, с")
    plt.title("Ошибки прогнозов Тейлора")
    plt.grid(True)
    plt.legend()
    plt.savefig(FIGURES / "taylor_error.pdf")
    plt.close()

    h0 = s / 2
    exact_h = 1 / (s - h0)
    predictions = [1/s + h0/s**2,
                   1/s + h0/s**2 + h0**2/s**3,
                   1/s + h0/s**2 + h0**2/s**3 + h0**3/s**4]
    print("\nПрогноз Тейлора при h=s/2:")
    for order, value in enumerate(predictions, 1):
        print(f"Порядок {order}: {value:.8f} с; "
              f"ошибка {abs(value-exact_h):.3e} с")
    print(f"Точное значение: {exact_h:.8f} с")

    # Прогноз второго порядка для одновременного изменения lambda и c.
    dl, dc = DELTA_LAMBDA, DELTA_C
    t_lambda = 1 / s**2
    t_c = -MU / s**2
    t_ll = 2 / s**3
    t_lc = -2 * MU / s**3
    t_cc = 2 * MU**2 / s**3
    t2 = (t0 + t_lambda*dl + t_c*dc
          + 0.5*(t_ll*dl**2 + 2*t_lc*dl*dc + t_cc*dc**2))
    exact2 = delay(LAMBDA + dl, C + dc)
    print("\nИзменение lambda и c:")
    print(f"Прогноз второго порядка: {t2:.8f} с")
    print(f"Точное значение: {exact2:.8f} с")
    print(f"Абсолютная ошибка: {abs(t2-exact2):.3e} с")

    # 3. Устойчивость метода Эйлера вблизи равновесия.
    u0 = 0.75
    A = LAMBDA * (1-u0)**2 / u0
    k = 10.0
    jacobian = np.array([[-A, -MU*u0],
                         [k*A/(MU*u0), 0.0]])
    eigenvalues = np.linalg.eigvals(jacobian)
    dt_limit = euler_step_limit(eigenvalues)
    q_star, c_star = equilibrium(u0)
    times, q, c = simulate_regulator(
        u0, k, 0.001, 2.0, q_star+0.02, c_star+0.02
    )
    print("\nМетод Эйлера:")
    print("Собственные числа:", eigenvalues)
    print(f"Теоретически dt < {dt_limit:.6f} с")

    # Эмпирическая проверка устойчивости метода Эйлера.
    for test_dt in (0.9 * dt_limit, 1.1 * dt_limit):
        _, q_test, c_test = simulate_regulator(
            u0, k, test_dt, 2.0, q_star + 0.02, c_star + 0.02
        )
        deviation = np.sqrt((q_test - q_star)**2 + (c_test - c_star)**2)
        print(f"dt={test_dt:.6f} с: начальное отклонение={deviation[0]:.6e}, "
              f"максимальное={np.max(deviation):.6e}, "
              f"конечное={deviation[-1]:.6e}")


    plt.figure()
    plt.plot(times, q, label="q(t)")
    plt.plot(times, c, label="c(t)")
    plt.xlabel("Время, с")
    plt.ylabel("Значение")
    plt.title("Переходный процесс регулятора")
    plt.grid(True)
    plt.legend()
    plt.savefig(FIGURES / "regulator.pdf")
    plt.close()

    # 4. Численный порог появления колебаний.
    print("\nПорог флаппинга:")
    for u in [0.6, 0.75, 0.9]:
        a_value = LAMBDA * (1-u)**2 / u
        k_theory = a_value / 4
        k_number = find_flapping_threshold(u)
        print(f"u0={u:.2f}: A={a_value:.4f}, "
              f"k* аналитически={k_theory:.4f}, "
              f"численно={k_number:.4f}")

    # 5. Оптимизация двух звеньев.
    analytical = unconstrained_optimum()
    fixed = constrained_optimum()
    start = (10.0, 10.0)
    constant = gradient_descent(start, 0.1, False)
    decreasing = gradient_descent(start, 0.2, True)
    print("\nОптимизация затрат:")
    print(f"Аналитический минимум: {analytical}")
    print(f"Постоянный шаг: точка={constant[0]}, "
          f"затраты={constant[1]:.6f}, итераций={constant[2]}")
    print(f"Убывающий шаг: точка={decreasing[0]}, "
          f"затраты={decreasing[1]:.6f}, итераций={decreasing[2]}")
    print(f"При c1+c2=N: c1={fixed[0]:.6f}, c2={fixed[1]:.6f}")
    print(f"Проверка суммы: {fixed[0]+fixed[1]:.6f}")

    x_values = np.linspace(LAMBDA/MU+0.05, 14, 100)
    y_values = np.linspace(LAMBDA/MU2+0.05, 11, 100)
    xx, yy = np.meshgrid(x_values, y_values)
    zz = np.empty_like(xx)
    for i in range(len(y_values)):
        for j in range(len(x_values)):
            zz[i, j] = cost(xx[i, j], yy[i, j])

    plt.figure()
    plt.contour(xx, yy, zz, levels=20)
    plt.plot(constant[3][:, 0], constant[3][:, 1],
             "o-", label="Постоянный шаг", markersize=2)
    plt.plot(decreasing[3][:, 0], decreasing[3][:, 1],
             "o-", label="Убывающий шаг", markersize=2)
    plt.xlabel("Ресурс первого звена c1")
    plt.ylabel("Ресурс второго звена c2")
    plt.title("Линии уровня и траектории градиентного спуска")
    plt.grid(True)
    plt.legend()
    plt.savefig(FIGURES / "gradient_descent.pdf")
    plt.close()

    # 6. Переменный трафик и задержка реакции.
    # Стартовые настройки берём из оптимума первого звена.
    c1_opt = analytical[0]
    u_start = LAMBDA / (MU*c1_opt)
    A_start = LAMBDA * (1-u_start)**2 / u_start
    k_star = A_start / 4.0
    k_start = k_star
    tau, dt = 60.0, 1.0
    analytic_start_cost = average_daily_cost(u_start, k_start, dt, tau)
    # k* найден для системы без задержки. Проверяем его в модели с задержкой
    # и уменьшаем вдвое до получения конечной численной траектории.
    while not np.isfinite(analytic_start_cost) and k_start > 1e-5:
        k_start *= 0.5
        analytic_start_cost = average_daily_cost(u_start, k_start, dt, tau)
    before = analytic_start_cost
    best, after, path = optimize_realistic(
        (u_start, k_start), dt, tau
    )
    print("\nМодель с переменным трафиком:")
    print(f"Задержка tau={tau:.1f} с, шаг dt={dt:.1f} с")
    print(f"Аналитическая стартовая настройка: u0={u_start:.6f}, k*={k_star:.6f}")
    print(f"После проверки устойчивости с задержкой: u0={u_start:.6f}, k={k_start:.6f}")
    print(f"Средние затраты до настройки: {before:.6f}")
    print(f"Найденные настройки: u0={best[0]:.6f}, k={best[1]:.6f}")
    print(f"Средние затраты после настройки: {after:.6f}")

    # Небольшая сетка значений для линий уровня.
    u_values = np.linspace(max(0.5, best[0]-0.08),
                           min(0.95, best[0]+0.08), 9)
    k_values = np.linspace(0.5 * np.min(path[:, 1]), 1.5 * np.max(path[:, 1]), 9)
    z = np.zeros((len(k_values), len(u_values)))
    for i, kval in enumerate(k_values):
        for j, uval in enumerate(u_values):
            z[i, j] = average_daily_cost(uval, kval, dt, tau)

    plt.figure()
    contour = plt.contour(u_values, k_values, z, levels=12)
    plt.clabel(contour)
    label = "Траектория спуска" if len(path) > 1 else "Стартовая настройка"
    plt.plot(path[:, 0], path[:, 1], "o-", label=label)
    plt.xlabel("Целевая загрузка u0")
    plt.ylabel("Коэффициент регулятора k, 1/с")
    plt.title("Линии уровня средних суточных затрат")
    plt.grid(True)
    plt.legend()
    plt.savefig(FIGURES / "realistic_optimization.pdf")
    plt.close()

    print(f"\nГрафики сохранены в {FIGURES}")


if __name__ == "__main__":
    main()
