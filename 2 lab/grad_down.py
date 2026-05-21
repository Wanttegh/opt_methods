import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import seaborn as sns
from typing import Callable, Tuple, List
import warnings

warnings.filterwarnings('ignore')

# Установка стиля для графиков
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# ==================== Целевые функции и их градиенты ====================

def quadratic(x: np.ndarray) -> float:
    """Квадратичная функция f(x,y) = x^2 + 2y^2"""
    return x[0] ** 2 + 2 * x[1] ** 2


def grad_quadratic(x: np.ndarray) -> np.ndarray:
    """Градиент квадратичной функции"""
    return np.array([2 * x[0], 4 * x[1]])


def rosenbrock(x: np.ndarray) -> float:
    """Функция Розенброка f(x,y) = (1-x)^2 + 100(y-x^2)^2"""
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


def grad_rosenbrock(x: np.ndarray) -> np.ndarray:
    """Градиент функции Розенброка"""
    dx = -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2)
    dy = 200 * (x[1] - x[0] ** 2)
    return np.array([dx, dy])


def himmelblau(x: np.ndarray) -> float:
    """Функция Химмельблау f(x,y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2"""
    return (x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2


def grad_himmelblau(x: np.ndarray) -> np.ndarray:
    """Градиент функции Химмельблау"""
    dx = 4 * x[0] * (x[0] ** 2 + x[1] - 11) + 2 * (x[0] + x[1] ** 2 - 7)
    dy = 2 * (x[0] ** 2 + x[1] - 11) + 4 * x[1] * (x[0] + x[1] ** 2 - 7)
    return np.array([dx, dy])


# ==================== Методы оптимизации ====================

def steepest_descent(f: Callable, grad: Callable, x0: np.ndarray,
                     tol: float = 1e-6, max_iter: int = 1000) -> Tuple[np.ndarray, List[np.ndarray], int, int]:
    """
    Метод наискорейшего спуска
    """
    x = x0.copy()
    trajectory = [x.copy()]
    f_calls = 1  # начальное вычисление функции
    grad_calls = 1  # начальное вычисление градиента

    for k in range(max_iter):
        grad_x = grad(x)
        grad_calls += 1

        if np.linalg.norm(grad_x) < tol:
            break

        # Адаптивный шаг
        alpha = min(0.1, 1.0 / (k + 1))

        x_new = x - alpha * grad_x
        f_calls += 1

        trajectory.append(x_new.copy())

        if np.linalg.norm(x_new - x) < tol:
            break

        x = x_new

    return x, trajectory, f_calls, grad_calls


def gradient_descent_backtracking(f: Callable, grad: Callable, x0: np.ndarray,
                                  tol: float = 1e-6, max_iter: int = 1000,
                                  alpha_init: float = 1.0, rho: float = 0.5,
                                  c: float = 0.1) -> Tuple[np.ndarray, List[np.ndarray], int, int]:
    """
    Градиентный спуск с дроблением шага (backtracking line search)
    """
    x = x0.copy()
    trajectory = [x.copy()]
    f_calls = 1
    grad_calls = 1

    for k in range(max_iter):
        grad_x = grad(x)
        grad_calls += 1

        if np.linalg.norm(grad_x) < tol:
            break

        # Backtracking line search
        alpha = alpha_init
        f_x = f(x)
        f_calls += 1

        while True:
            x_new = x - alpha * grad_x
            f_new = f(x_new)
            f_calls += 1

            # Условие Армихо
            if f_new <= f_x - c * alpha * np.dot(grad_x, grad_x):
                break

            alpha *= rho

            if alpha < 1e-10:
                break

        trajectory.append(x_new.copy())

        if np.linalg.norm(x_new - x) < tol:
            break

        x = x_new

    return x, trajectory, f_calls, grad_calls


# ==================== Визуализация ====================

def plot_3d_surface(f: Callable, bounds: Tuple[float, float, float, float],
                    title: str, ax=None):
    """Построение 3D поверхности функции"""
    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

    x = np.linspace(bounds[0], bounds[1], 100)
    y = np.linspace(bounds[2], bounds[3], 100)
    X, Y = np.meshgrid(x, y)
    Z = np.array([[f([X[i, j], Y[i, j]]) for j in range(X.shape[1])] for i in range(X.shape[0])])

    surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.8, linewidth=0, antialiased=True)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('f(X,Y)')
    ax.set_title(title)
    plt.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

    return ax


def plot_contour_with_trajectory(f: Callable, bounds: Tuple[float, float, float, float],
                                 trajectory: List[np.ndarray], title: str, ax=None):
    """Построение линий уровня с траекторией оптимизации"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    x = np.linspace(bounds[0], bounds[1], 100)
    y = np.linspace(bounds[2], bounds[3], 100)
    X, Y = np.meshgrid(x, y)
    Z = np.array([[f([X[i, j], Y[i, j]]) for j in range(X.shape[1])] for i in range(X.shape[0])])

    contour = ax.contour(X, Y, Z, levels=20, cmap=cm.viridis, alpha=0.7)
    ax.clabel(contour, inline=True, fontsize=8)

    trajectory = np.array(trajectory)

    # Отображаем все точки траектории
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'ro-', markersize=4, linewidth=1, alpha=0.7)

    # Добавляем стрелки
    n = len(trajectory)
    if n > 10:
        # Первые 5 итераций
        for i in range(min(5, n - 1)):
            ax.arrow(trajectory[i, 0], trajectory[i, 1],
                     trajectory[i + 1, 0] - trajectory[i, 0],
                     trajectory[i + 1, 1] - trajectory[i, 1],
                     head_width=0.1, head_length=0.1, fc='blue', ec='blue', alpha=0.8)

        # Последние 5 итераций
        for i in range(max(5, n - 6), n - 1):
            ax.arrow(trajectory[i, 0], trajectory[i, 1],
                     trajectory[i + 1, 0] - trajectory[i, 0],
                     trajectory[i + 1, 1] - trajectory[i, 1],
                     head_width=0.1, head_length=0.1, fc='red', ec='red', alpha=0.8)
    else:
        for i in range(n - 1):
            ax.arrow(trajectory[i, 0], trajectory[i, 1],
                     trajectory[i + 1, 0] - trajectory[i, 0],
                     trajectory[i + 1, 1] - trajectory[i, 1],
                     head_width=0.1, head_length=0.1, fc='blue', ec='blue', alpha=0.8)

    # Отмечаем начальную и конечную точки
    ax.plot(trajectory[0, 0], trajectory[0, 1], 'gs', markersize=8, label='Старт')
    ax.plot(trajectory[-1, 0], trajectory[-1, 1], 'r*', markersize=12, label='Финиш')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    return ax


def plot_convergence(trajectory: List[np.ndarray], title: str,
                     ax_linear=None, ax_log=None):
    """
    Построение графиков сходимости: отдельно в обычной и логарифмической шкалах
    """
    trajectory = np.array(trajectory)

    # Вычисляем нормы изменений
    wk = []
    for i in range(1, len(trajectory)):
        wk.append(np.linalg.norm(trajectory[i] - trajectory[i - 1]))
    wk = np.array(wk)

    iterations = np.arange(1, len(wk) + 1)

    if len(wk) > 0:
        # График в обычной шкале
        if ax_linear is not None:
            ax_linear.plot(iterations, wk, 'b-o', markersize=4, linewidth=1.5, label='|w_k|')
            ax_linear.set_xlabel('Итерация k')
            ax_linear.set_ylabel('|w_k|')
            ax_linear.set_title(f'{title} - Обычная шкала')
            ax_linear.grid(True, alpha=0.3)
            ax_linear.legend()

        # График в логарифмической шкале
        if ax_log is not None:
            ax_log.semilogy(iterations, wk, 'r-o', markersize=4, linewidth=1.5, label='|w_k|')
            ax_log.set_xlabel('Итерация k')
            ax_log.set_ylabel('|w_k|')
            ax_log.set_title(f'{title} - Логарифмическая шкала')
            ax_log.grid(True, alpha=0.3)
            ax_log.legend()

            # Добавляем информацию о скорости сходимости
            if len(wk) > 2:
                log_wk = np.log(wk[wk > 0])
                if len(log_wk) > 2:
                    k_fit = np.arange(1, len(log_wk) + 1)
                    coeffs = np.polyfit(k_fit, log_wk, 1)
                    ax_log.text(0.05, 0.05, f'Скорость сходимости: {abs(coeffs[0]):.3f}',
                                transform=ax_log.transAxes,
                                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))


# ==================== Основной эксперимент ====================

def run_experiment():
    """Запуск всех экспериментов и сбор результатов"""

    # Параметры
    functions = [
        (quadratic, grad_quadratic, "Квадратичная функция", (-3, 3, -3, 3), np.array([2.0, 2.0])),
        (rosenbrock, grad_rosenbrock, "Функция Розенброка", (-2, 2, -1, 3), np.array([-1.5, 1.5])),
        (himmelblau, grad_himmelblau, "Функция Химмельблау", (-5, 5, -5, 5), np.array([-3, -3]))
    ]

    methods = [
        ("Наискорейший спуск", steepest_descent),
        ("Градиентный спуск с дроблением шага", gradient_descent_backtracking)
    ]

    tolerances = [1e-4, 1e-6]

    results = []

    for f, grad_f, f_name, bounds, x0 in functions:
        print(f"\n{'=' * 60}")
        print(f"Исследование функции: {f_name}")
        print(f"{'=' * 60}")

        # Фигура для 3D поверхности и 2D траекторий
        fig_main = plt.figure(figsize=(18, 6))
        fig_main.suptitle(f"{f_name}", fontsize=16)

        # 3D поверхность
        ax1 = fig_main.add_subplot(131, projection='3d')
        plot_3d_surface(f, bounds, "3D поверхность", ax1)

        # Места для 2D графиков двух методов
        ax2 = fig_main.add_subplot(132)
        ax3 = fig_main.add_subplot(133)

        # Запускаем методы для обоих точностей
        for method_name, method in methods:
            for tol in tolerances:
                print(f"\nМетод: {method_name}, точность: {tol:.0e}")

                x_opt, trajectory, f_calls, grad_calls = method(f, grad_f, x0, tol=tol)

                results.append({
                    'function': f_name,
                    'method': method_name,
                    'tolerance': tol,
                    'x_opt': x_opt,
                    'f_opt': f(x_opt),
                    'iterations': len(trajectory) - 1,
                    'f_calls': f_calls,
                    'grad_calls': grad_calls,
                    'trajectory': trajectory
                })

                print(f"  Найденный минимум: [{x_opt[0]:.6f}, {x_opt[1]:.6f}]")
                print(f"  Значение функции: {f(x_opt):.6e}")
                print(f"  Количество итераций: {len(trajectory) - 1}")
                print(f"  Вычислений функции: {f_calls}")
                print(f"  Вычислений градиента: {grad_calls}")

        # Отображаем траектории для средней точности на 2D графиках
        res_sd = next(r for r in results if r['function'] == f_name
                      and r['method'] == "Наискорейший спуск"
                      and r['tolerance'] == 1e-6)
        res_bt = next(r for r in results if r['function'] == f_name
                      and r['method'] == "Градиентный спуск с дроблением шага"
                      and r['tolerance'] == 1e-6)

        plot_contour_with_trajectory(f, bounds, res_sd['trajectory'],
                                     "Наискорейший спуск", ax2)
        plot_contour_with_trajectory(f, bounds, res_bt['trajectory'],
                                     "Градиентный спуск с дроблением шага", ax3)

        plt.tight_layout()

        # Фигура для графиков сходимости (2x2: 2 метода × (обычная + логарифмическая))
        fig_conv, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig_conv.suptitle(f"{f_name} - Сходимость методов", fontsize=16)

        # Для каждого метода создаем два графика: обычный и логарифмический
        for i, method_name in enumerate([m[0] for m in methods]):
            # Берем результаты для точности 1e-6
            res = next(r for r in results if r['function'] == f_name
                       and r['method'] == method_name
                       and r['tolerance'] == 1e-6)

            # Левый график - обычная шкала
            plot_convergence(res['trajectory'], method_name,
                             ax_linear=axes[i, 0], ax_log=None)

            # Правый график - логарифмическая шкала
            plot_convergence(res['trajectory'], method_name,
                             ax_linear=None, ax_log=axes[i, 1])

        plt.tight_layout()

    # Финальная таблица результатов
    print("\n" + "=" * 100)
    print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print("=" * 100)
    print(
        f"{'Функция':<20} {'Метод':<30} {'Точность':<10} {'Итерации':<10} {'f-вызовы':<12} {'grad-вызовы':<12} {'f(x*)':<15}")
    print("-" * 100)

    for res in results:
        print(f"{res['function']:<20} {res['method']:<30} {res['tolerance']:<10.0e} "
              f"{res['iterations']:<10} {res['f_calls']:<12} {res['grad_calls']:<12} "
              f"{res['f_opt']:<15.6e}")

    plt.show()

    return results


# ==================== Запуск ====================

if __name__ == "__main__":
    results = run_experiment()