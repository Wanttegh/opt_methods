import numpy as np
import matplotlib.pyplot as plt


# ВАШИ ФУНКЦИИ
def f1(x):
    """f₁(x) = cosh((3x³ + 2x² - 4x + 5) / 3)"""
    return np.cosh((3 * x ** 3 + 2 * x ** 2 - 4 * x + 5) / 3)


def f2(x):
    """f₂(x) = tanh((x³ - 3√x·x - 2) / (2x + √2))"""
    if isinstance(x, (int, float)):
        if x < 0:
            return np.inf
        return np.tanh((x ** 3 - 3 * np.sqrt(x) * x - 2) / (2 * x + np.sqrt(2)))
    else:
        x = np.array(x)
        result = np.zeros_like(x)
        for i, val in enumerate(x):
            if val < 0:
                result[i] = np.inf
            else:
                result[i] = np.tanh((val ** 3 - 3 * np.sqrt(val) * val - 2) / (2 * val + np.sqrt(2)))
        return result


# МЕТОД ДИХОТОМИИ
def dichotomic(f, a, b, eps):
    delta = eps / 2
    iters, calls = 0, 0
    intervals = []

    while b - a > eps:
        iters += 1
        x1 = (a + b - delta) / 2
        x2 = (a + b + delta) / 2
        f1, f2 = f(x1), f(x2)
        calls += 2
        intervals.append(b - a)

        if f1 <= f2:
            b = x2
        else:
            a = x1

    x_min = (a + b) / 2
    return x_min, f(x_min), iters, calls, intervals


# МЕТОД ЗОЛОТОГО СЕЧЕНИЯ
def golden(f, a, b, eps):
    phi = (1 + np.sqrt(5)) / 2
    x1 = b - (b - a) / phi
    x2 = a + (b - a) / phi
    f1, f2 = f(x1), f(x2)
    iters, calls = 0, 2
    intervals = [b - a]

    while b - a > eps:
        iters += 1
        intervals.append(b - a)

        if f1 <= f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = b - (b - a) / phi
            f1 = f(x1)
            calls += 1
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + (b - a) / phi
            f2 = f(x2)
            calls += 1

    x_min = (a + b) / 2
    return x_min, f(x_min), iters, calls, intervals


# ПОСТРОЕНИЕ ГРАФИКОВ
def plot_results():
    eps = float(input("Точность (например 1e-6): ") or "1e-6")

    # Интервал от 0 до 1 для обеих функций
    a, b = 0, 1

    print("\n" + "=" * 60)
    print(f"ПОИСК МИНИМУМА НА ОТРЕЗКЕ [0, 1] С ТОЧНОСТЬЮ {eps:.0e}")
    print("=" * 60)

    # Вычисления
    print("\nФункция 1: f₁(x) = cosh((3x³ + 2x² - 4x + 5) / 3)")
    print("-" * 50)
    print("Метод дихотомии...")
    res1_d = dichotomic(f1, a, b, eps)
    print("Метод золотого сечения...")
    res1_g = golden(f1, a, b, eps)

    print("\nФункция 2: f₂(x) = tanh((x³ - 3√x·x - 2) / (2x + √2))")
    print("-" * 50)
    print("Метод дихотомии...")
    res2_d = dichotomic(f2, a, b, eps)
    print("Метод золотого сечения...")
    res2_g = golden(f2, a, b, eps)

    # ГРАФИКИ
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # Функция 1 на [0,1]
    x = np.linspace(0, 1, 500)
    y1 = f1(x)

    # График 1: Функция 1 - Дихотомия
    axes[0, 0].plot(x, y1, 'b-', linewidth=2)
    axes[0, 0].plot(res1_d[0], res1_d[1], 'ro', markersize=10, label=f'min: x={res1_d[0]:.6f}')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('f₁(x)')
    axes[0, 0].set_title(f'f₁(x) - Дихотомия\nитер={res1_d[2]}, выч={res1_d[3]}')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    axes[0, 0].set_xlim([0, 1])

    # График 2: Функция 1 - Золотое сечение
    axes[0, 1].plot(x, y1, 'b-', linewidth=2)
    axes[0, 1].plot(res1_g[0], res1_g[1], 'ro', markersize=10, label=f'min: x={res1_g[0]:.6f}')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('f₁(x)')
    axes[0, 1].set_title(f'f₁(x) - Золотое сечение\nитер={res1_g[2]}, выч={res1_g[3]}')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    axes[0, 1].set_xlim([0, 1])

    # Функция 2 на [0,1]
    y2 = f2(x)

    # График 3: Функция 2 - Дихотомия
    axes[1, 0].plot(x, y2, 'g-', linewidth=2)
    axes[1, 0].plot(res2_d[0], res2_d[1], 'ro', markersize=10, label=f'min: x={res2_d[0]:.6f}')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('f₂(x)')
    axes[1, 0].set_title(f'f₂(x) - Дихотомия\nитер={res2_d[2]}, выч={res2_d[3]}')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    axes[1, 0].set_xlim([0, 1])

    # График 4: Функция 2 - Золотое сечение
    axes[1, 1].plot(x, y2, 'g-', linewidth=2)
    axes[1, 1].plot(res2_g[0], res2_g[1], 'ro', markersize=10, label=f'min: x={res2_g[0]:.6f}')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('f₂(x)')
    axes[1, 1].set_title(f'f₂(x) - Золотое сечение\nитер={res2_g[2]}, выч={res2_g[3]}')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    axes[1, 1].set_xlim([0, 1])

    # График сужения интервала
    ax = axes[0, 2]
    ax.plot(res1_d[4], 'r-', linewidth=2, label='f1 дихотомия')
    ax.plot(res1_g[4], 'r--', linewidth=2, label='f1 золотое')
    ax.plot(res2_d[4], 'g-', linewidth=2, label='f2 дихотомия')
    ax.plot(res2_g[4], 'g--', linewidth=2, label='f2 золотое')
    ax.axhline(y=eps, color='k', linestyle=':', linewidth=1, label=f'eps={eps:.0e}')
    ax.set_yscale('log')
    ax.set_xlabel('Итерация')
    ax.set_ylabel('Длина интервала')
    ax.set_title('Сужение интервала')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Пустой график
    axes[1, 2].axis('off')

    plt.suptitle(f'Поиск минимума на отрезке [0, 1] (точность: {eps:.0e})', fontsize=14)
    plt.tight_layout()
    plt.show()

    # ДОПОЛНИТЕЛЬНЫЕ ГРАФИКИ ГИПЕРБОЛИЧЕСКИХ ФУНКЦИЙ
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))

    x_hyp = np.linspace(-3, 3, 500)

    # Гиперболический косинус
    axes2[0].plot(x_hyp, np.cosh( ( 3 * (x ** 3) + 2 * (x ** 2) - 4 * x + 5) / 3), 'b-', linewidth=2)
    axes2[0].set_xlabel('x')
    axes2[0].set_ylabel('cosh(x)')
    axes2[0].set_title('Гиперболический косинус: cosh(x)')
    axes2[0].grid(True, alpha=0.3)

    # Гиперболический синус
    axes2[1].plot(x_hyp, np.tanh( ( (x ** 3) - 3 * np.sqrt(x) * x - 2) / (2 * x + np.sqrt(2)) ), 'r-', linewidth=2)
    axes2[1].set_xlabel('x')
    axes2[1].set_ylabel('sinh(x)')
    axes2[1].set_title('Гиперболический тангенс: tanh(x)')
    axes2[1].grid(True, alpha=0.3)

    plt.suptitle('Гиперболические функции', fontsize=14)
    plt.tight_layout()
    plt.show()

    # РЕЗУЛЬТАТЫ
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ ПОИСКА МИНИМУМА НА [0, 1]")
    print("=" * 60)
    print(f"\n{'Функция':<40} {'Метод':<15} {'x*':<12} {'f(x*)':<12} {'Итер':<6} {'Выч':<6}")
    print("-" * 91)
    print(
        f"{'f₁(x) = cosh((3x³+2x²-4x+5)/3)':<40} {'Дихотомия':<15} {res1_d[0]:<12.8f} {res1_d[1]:<12.8f} {res1_d[2]:<6} {res1_d[3]:<6}")
    print(f"{'':<40} {'Золотое':<15} {res1_g[0]:<12.8f} {res1_g[1]:<12.8f} {res1_g[2]:<6} {res1_g[3]:<6}")
    print(
        f"{'f₂(x) = tanh((x³-3√x·x-2)/(2x+√2))':<40} {'Дихотомия':<15} {res2_d[0]:<12.8f} {res2_d[1]:<12.8f} {res2_d[2]:<6} {res2_d[3]:<6}")
    print(f"{'':<40} {'Золотое':<15} {res2_g[0]:<12.8f} {res2_g[1]:<12.8f} {res2_g[2]:<6} {res2_g[3]:<6}")
    print("=" * 91)


# ЗАПУСК
if __name__ == "__main__":
    plot_results()