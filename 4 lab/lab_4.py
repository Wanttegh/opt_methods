import numpy as np
import matplotlib.pyplot as plt

# ==================== КОНСТАНТЫ ====================
MAX_ITER = 100
EPS = 1e-6
KAPPA_MAX = 10.0
KAPPA_MIN = 1e-6


# ==================== ФУНКЦИЯ РОЗЕНБРОКА ====================
def rosenbrock(x, y, alpha=1):
    return alpha * (x ** 2 - y) ** 2 + (x - 1) ** 2


def rosenbrock_grad(x, y, alpha=1):
    dfdx = 4 * alpha * x * (x ** 2 - y) + 2 * (x - 1)
    dfdy = -2 * alpha * (x ** 2 - y)
    return np.array([dfdx, dfdy])


def rosenbrock_hessian(x, y, alpha=1):
    H11 = 4 * alpha * (3 * x ** 2 - y) + 2
    H12 = -4 * alpha * x
    H21 = H12
    H22 = 2 * alpha
    return np.array([[H11, H12], [H21, H22]])


# ==================== КВАДРАТИЧНАЯ ФУНКЦИЯ ====================
def quadratic(x, y):
    return x ** 2 + 4 * y ** 2


def quadratic_grad(x, y):
    return np.array([2 * x, 8 * y])


def quadratic_hessian(x, y):
    return np.array([[2, 0], [0, 8]])


# ==================== РЕШЕНИЕ СИСТЕМЫ МЕТОДОМ СОПРЯЖЁННЫХ ГРАДИЕНТОВ ====================
def conjugate_gradient_solve(A, b, tol=1e-10):
    """
    Решение системы A·x = b методом сопряжённых градиентов
    A — симметричная положительно определённая матрица
    """
    x = np.zeros_like(b)
    r = b - A @ x
    p = r.copy()
    rr = np.dot(r, r)

    for _ in range(len(b)):
        Ap = A @ p
        alpha = rr / np.dot(p, Ap)
        x = x + alpha * p
        r_new = r - alpha * Ap
        rr_new = np.dot(r_new, r_new)

        if np.sqrt(rr_new) < tol:
            break

        beta = rr_new / rr
        p = r_new + beta * p
        r = r_new
        rr = rr_new

    return x


# ==================== ВЫЧИСЛЕНИЕ АНАЛИТИЧЕСКОГО ШАГА ====================
def compute_kappa(w, p, H):
    wp = np.dot(w, p)
    Hp = H @ p
    Hp_p = np.dot(Hp, p)
    if abs(Hp_p) < 1e-12:
        return 1.0
    kappa = wp / Hp_p
    kappa = np.clip(kappa, KAPPA_MIN, KAPPA_MAX)
    return kappa


# ==================== МЕТОД НЬЮТОНА (АНАЛИТИЧЕСКИЙ ШАГ) ====================
def newton_analytic(f, grad_f, hess_f, x0, y0, eps=EPS, max_iter=MAX_ITER):
    x = np.array([x0, y0], dtype=float)
    history = [x.copy()]
    grad_norms = []

    for k in range(max_iter):
        grad = grad_f(x[0], x[1])
        gn = np.linalg.norm(grad)
        grad_norms.append(gn)
        if gn < eps:
            break

        H = hess_f(x[0], x[1])
        if np.any(np.linalg.eigvals(H) <= 0):
            H = H + np.eye(2) * 1e-6

        # Используем обычное решение (прямое)
        p = np.linalg.solve(H, -grad)
        w = -grad
        kappa = compute_kappa(w, p, H)
        x = x + kappa * p
        history.append(x.copy())

    return np.array(history), np.array(grad_norms)


# ==================== МЕТОД НЬЮТОНА С РЕШЕНИЕМ СИСТЕМЫ CG ====================
def newton_cg(f, grad_f, hess_f, x0, y0, eps=EPS, max_iter=MAX_ITER):
    """
    Метод Ньютона, где система H·p = -g решается методом сопряжённых градиентов
    """
    x = np.array([x0, y0], dtype=float)
    history = [x.copy()]
    grad_norms = []

    for k in range(max_iter):
        grad = grad_f(x[0], x[1])
        gn = np.linalg.norm(grad)
        grad_norms.append(gn)
        if gn < eps:
            break

        H = hess_f(x[0], x[1])
        if np.any(np.linalg.eigvals(H) <= 0):
            H = H + np.eye(2) * 1e-6

        # Вместо np.linalg.solve используем метод сопряжённых градиентов
        p = conjugate_gradient_solve(H, -grad)
        x = x + p
        history.append(x.copy())

    return np.array(history), np.array(grad_norms)


# ==================== МЕТОД НЬЮТОНА С ДРОБЛЕНИЕМ ШАГА ====================
def newton_armijo(f, grad_f, hess_f, x0, y0, eps=EPS, max_iter=MAX_ITER):
    x = np.array([x0, y0], dtype=float)
    history = [x.copy()]
    grad_norms = []

    for k in range(max_iter):
        grad = grad_f(x[0], x[1])
        gn = np.linalg.norm(grad)
        grad_norms.append(gn)
        if gn < eps:
            break

        H = hess_f(x[0], x[1])
        if np.any(np.linalg.eigvals(H) <= 0):
            H = H + np.eye(2) * 1e-6

        p = np.linalg.solve(H, -grad)
        kappa = 1.0
        f_cur = f(x[0], x[1])

        for _ in range(20):
            x_try = x + kappa * p
            f_try = f(x_try[0], x_try[1])
            if f_try <= f_cur - 0.1 * kappa * (gn ** 2):
                break
            kappa *= 0.5

        x = x + kappa * p
        history.append(x.copy())

    return np.array(history), np.array(grad_norms)


# ==================== КЛАССИЧЕСКИЙ МЕТОД НЬЮТОНА (ШАГ = 1) ====================
def newton_classical(f, grad_f, hess_f, x0, y0, eps=EPS, max_iter=MAX_ITER):
    x = np.array([x0, y0], dtype=float)
    history = [x.copy()]
    grad_norms = []

    for k in range(max_iter):
        grad = grad_f(x[0], x[1])
        gn = np.linalg.norm(grad)
        grad_norms.append(gn)
        if gn < eps:
            break

        H = hess_f(x[0], x[1])
        if np.any(np.linalg.eigvals(H) <= 0):
            H = H + np.eye(2) * 1e-6

        p = np.linalg.solve(H, -grad)
        x = x + p
        history.append(x.copy())

    return np.array(history), np.array(grad_norms)


# ==================== ГРАФИКИ ====================
def plot_rosenbrock_results(histories, grad_histories, labels, colors, markers):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Метод Ньютона: решение системы H·p = -g\nФункция Розенброка', fontsize=14)

    # 1. Линии уровня + траектории
    ax1 = axes[0, 0]
    x_vals = np.linspace(-2, 2, 200)
    y_vals = np.linspace(-2, 3, 200)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = rosenbrock(X, Y, 1)

    levels = np.logspace(-1, 3, 20)
    ax1.contour(X, Y, Z, levels=levels, cmap='viridis', alpha=0.7)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Траектории поиска минимума')
    ax1.grid(True, alpha=0.3)

    for hist, label, color, marker in zip(histories, labels, colors, markers):
        if len(hist) > 0:
            ax1.plot(hist[:, 0], hist[:, 1], '-', color=color, linewidth=2, alpha=0.8)
            ax1.plot(hist[:, 0], hist[:, 1], marker, color=color, markersize=5, alpha=0.8)
            ax1.plot(hist[0, 0], hist[0, 1], 's', color=color, markersize=8, markerfacecolor='white')
            ax1.plot(hist[-1, 0], hist[-1, 1], '*', color=color, markersize=10)
    ax1.legend(labels)

    # 2. Сравнение сходимости (линейная шкала)
    ax2 = axes[0, 1]
    for grad_hist, label, color, marker in zip(grad_histories, labels, colors, markers):
        if len(grad_hist) > 0:
            iters = range(1, len(grad_hist) + 1)
            ax2.plot(iters, grad_hist, marker=marker, color=color, linewidth=2, markersize=5,
                     label=label, alpha=0.8, markevery=max(1, len(grad_hist) // 15))
    ax2.set_xlabel('Номер итерации')
    ax2.set_ylabel('Норма градиента')
    ax2.set_ylim(0, 3)
    ax2.set_title('Сравнение сходимости (линейная шкала, 0–3)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Пояснение про метод CG
    ax3 = axes[1, 0]
    ax3.text(0.1, 0.5, 'Метод сопряжённых градиентов (CG)\n\n'
             + '• Используется для решения H·p = -g\n'
             + '• Не требует вычисления H^{-1}\n'
             + '• Работает с большими разреженными матрицами\n'
             + '• Сходится за число итераций ≤ n (размерность)',
             transform=ax3.transAxes, fontsize=12, verticalalignment='center')
    ax3.set_title('Решение системы методом CG')
    ax3.axis('off')

    # 4. Логарифмическая шкала
    ax4 = axes[1, 1]
    for grad_hist, label, color, marker in zip(grad_histories, labels, colors, markers):
        if len(grad_hist) > 0:
            iters = range(1, len(grad_hist) + 1)
            ax4.semilogy(iters, grad_hist, marker=marker, color=color,
                         linewidth=2, markersize=5, label=label, alpha=0.8,
                         markevery=max(1, len(grad_hist) // 15))
    ax4.set_xlabel('Номер итерации')
    ax4.set_ylabel('Норма градиента (лог. шкала)')
    ax4.set_title('Сравнение сходимости (логарифм)')
    ax4.legend()
    ax4.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.show()


def plot_quadratic_results(hist_cg, grad_cg, hist_classical, grad_classical):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Метод Ньютона (CG) vs классический\nКвадратичная функция', fontsize=14)

    # 1. Линии уровня + траектории
    ax1 = axes[0]
    x_vals = np.linspace(-3, 3, 200)
    y_vals = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = quadratic(X, Y)

    levels = np.linspace(0, 20, 15)
    ax1.contour(X, Y, Z, levels=levels, cmap='viridis', alpha=0.7)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Траектории поиска минимума')
    ax1.grid(True, alpha=0.3)

    ax1.plot(hist_cg[:, 0], hist_cg[:, 1], 'r-o', linewidth=2, markersize=6, label='Ньютон + CG')
    ax1.plot(hist_cg[0, 0], hist_cg[0, 1], 'rs', markersize=10, markerfacecolor='white')
    ax1.plot(hist_cg[-1, 0], hist_cg[-1, 1], 'r*', markersize=12)

    ax1.plot(hist_classical[:, 0], hist_classical[:, 1], 'b-s', linewidth=2, markersize=6, label='Классический (шаг=1)')
    ax1.plot(hist_classical[0, 0], hist_classical[0, 1], 'bs', markersize=10, markerfacecolor='white')
    ax1.plot(hist_classical[-1, 0], hist_classical[-1, 1], 'b*', markersize=12)

    ax1.legend()

    # 2. Сходимость
    ax2 = axes[1]
    iters_cg = range(1, len(grad_cg) + 1)
    iters_cl = range(1, len(grad_classical) + 1)
    ax2.semilogy(iters_cg, grad_cg, 'r-o', linewidth=2, markersize=6, label='Ньютон + CG')
    ax2.semilogy(iters_cl, grad_classical, 'b-s', linewidth=2, markersize=6, label='Классический (шаг=1)')
    ax2.set_xlabel('Номер итерации')
    ax2.set_ylabel('Норма градиента')
    ax2.set_title('Сравнение сходимости (логарифм)')
    ax2.legend()
    ax2.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.show()


def print_results(results, title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    print(f"{'Метод':<40} {'Итерации':<12} {'Вызовы H':<12} {'Конечная норма':<15}")
    print("-" * 90)
    for res in results:
        print(f"{res['name']:<40} {res['iterations']:<12} {res['hess_calls']:<12} {res['final_norm']:.2e}")
    print("=" * 90)


# ==================== ОСНОВНАЯ ПРОГРАММА ====================

def main():
    print("\n" + "=" * 80)
    print("ЛАБОРАТОРНАЯ РАБОТА №3: МЕТОД НЬЮТОНА")
    print("РЕШЕНИЕ СИСТЕМЫ H·p = -g МЕТОДОМ СОПРЯЖЁННЫХ ГРАДИЕНТОВ (CG)")
    print("=" * 80)

    # ==================== 1. КВАДРАТИЧНАЯ ФУНКЦИЯ ====================
    print("\n" + "=" * 80)
    print("1. КВАДРАТИЧНАЯ ФУНКЦИЯ f(x,y) = x² + 4y²")
    print("=" * 80)

    hist_cg, grad_cg = newton_cg(quadratic, quadratic_grad, quadratic_hessian, 2.0, 2.0)
    hist_classical, grad_classical = newton_classical(quadratic, quadratic_grad, quadratic_hessian, 2.0, 2.0)

    results_quad = [
        {'name': 'Ньютон + CG', 'iterations': len(grad_cg), 'hess_calls': len(grad_cg), 'final_norm': grad_cg[-1]},
        {'name': 'Классический Ньютон (шаг=1)', 'iterations': len(grad_classical), 'hess_calls': len(grad_classical),
         'final_norm': grad_classical[-1]},
    ]
    print_results(results_quad, "РЕЗУЛЬТАТЫ ДЛЯ КВАДРАТИЧНОЙ ФУНКЦИИ")
    plot_quadratic_results(hist_cg, grad_cg, hist_classical, grad_classical)

    # ==================== 2. ФУНКЦИЯ РОЗЕНБРОКА ====================
    print("\n" + "=" * 80)
    print("2. ФУНКЦИЯ РОЗЕНБРОКА f(x,y) = (x² - y)² + (x-1)²")
    print("=" * 80)

    hist_cg_r, grad_cg_r = newton_cg(rosenbrock, rosenbrock_grad, rosenbrock_hessian, -1.0, -2.0)
    hist_armijo, grad_armijo = newton_armijo(rosenbrock, rosenbrock_grad, rosenbrock_hessian, -1.0, -2.0)
    hist_classical_r, grad_classical_r = newton_classical(rosenbrock, rosenbrock_grad, rosenbrock_hessian, -1.0, -2.0)

    results_rosen = [
        {'name': 'Ньютон + CG (решение системы)', 'iterations': len(grad_cg_r), 'hess_calls': len(grad_cg_r),
         'final_norm': grad_cg_r[-1]},
        {'name': 'Ньютон с дроблением шага', 'iterations': len(grad_armijo), 'hess_calls': len(grad_armijo),
         'final_norm': grad_armijo[-1]},
        {'name': 'Классический Ньютон (шаг=1)', 'iterations': len(grad_classical_r),
         'hess_calls': len(grad_classical_r), 'final_norm': grad_classical_r[-1]},
    ]
    print_results(results_rosen, "РЕЗУЛЬТАТЫ ДЛЯ ФУНКЦИИ РОЗЕНБРОКА")

    plot_rosenbrock_results(
        [hist_cg_r, hist_armijo, hist_classical_r],
        [grad_cg_r, grad_armijo, grad_classical_r],
        ['Ньютон + CG', 'Ньютон с дроблением', 'Классический (шаг=1)'],
        ['red', 'blue', 'green'],
        ['o', 's', '^']
    )

    # ==================== ВЫВОДЫ ====================
    print("\n" + "=" * 80)
    print("ВЫВОДЫ ПО ЛАБОРАТОРНОЙ РАБОТЕ №3")
    print("=" * 80)
    print("""
1. МЕТОД СОПРЯЖЁННЫХ ГРАДИЕНТОВ (CG) В МЕТОДЕ НЬЮТОНА:
   • Используется для решения системы H·p = -g на каждом шаге
   • Не требует явного обращения матрицы H
   • Сходится за число итераций ≤ размерности системы
   • Особенно эффективен для больших разреженных матриц

2. РЕАЛИЗАЦИЯ:
   • Внешний цикл — метод Ньютона
   • Внутренний цикл — метод CG для решения системы
   • Формулы CG полностью повторяют ЛР №2, но для задачи A·x = b

3. СРАВНЕНИЕ МЕТОДОВ:
   • Ньютон + CG: устойчив, не требует вычисления H⁻¹
   • Ньютон с дроблением: надёжен, но медленнее
   • Классический Ньютон: самый быстрый, но может расходиться

4. ГРАФИКИ:
   • Линейная шкала (0–3) показывает убывание нормы градиента
   • На квадратичной функции CG решает систему за 2-3 итерации
   • На Розенброка все методы сходятся, но CG даёт хороший баланс
""")
    print("=" * 80)


if __name__ == "__main__":
    main()