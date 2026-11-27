from sympy import Symbol, sympify, diff, lambdify
import numpy as np
import matplotlib.pyplot as plt

def get_derivative(expr_str, var_str):
    var_str = var_str.strip() 
    return str(diff(sympify(expr_str), Symbol(var_str)))

def plot_function(expr_str, var_str, x_min=-10, x_max=10):
    var_str = var_str.strip().split()[0] 
    var = Symbol(var_str)
    expr = sympify(expr_str)
    other_vars = expr.free_symbols - {var}
    if other_vars:
        substitutions = {v: 0 for v in other_vars}
        expr_for_plot = expr.subs(substitutions)
        print(f"   [Внимание] Переменные {', '.join(map(str, other_vars))} заменены на 0 для графика.")
    else:
        expr_for_plot = expr
    deriv_expr = diff(expr, var)
    deriv_for_plot = deriv_expr.subs(substitutions) if other_vars else deriv_expr
    f = lambdify(var, expr_for_plot, modules=['numpy'])
    df = lambdify(var, deriv_for_plot, modules=['numpy'])
    
    x_vals = np.linspace(x_min, x_max, 400)

    with np.errstate(divide='ignore', invalid='ignore'):
        y_vals = f(x_vals)
        dy_vals = df(x_vals)
        
    y_vals = np.asarray(y_vals, dtype=float)
    y_vals = np.broadcast_to(y_vals, x_vals.shape).copy()
    y_vals = np.where(np.isfinite(y_vals), y_vals, np.nan)

    dy_vals = np.asarray(dy_vals, dtype=float)
    dy_vals = np.broadcast_to(dy_vals, x_vals.shape).copy()
    dy_vals = np.where(np.isfinite(dy_vals), dy_vals, np.nan)

    plt.figure(figsize=(10, 6))
    plt.plot(x_vals, y_vals, 'b-', lw=2, label=f'f({var_str}) = {expr_str}')
    plt.plot(x_vals, dy_vals, 'r--', lw=2, label=f"f'({var_str}) = {deriv_expr}")
    
    plt.axhline(0, c='k', lw=0.8); plt.axvline(0, c='k', lw=0.8)
    plt.ylim(-10, 10); plt.grid(ls='--', alpha=0.7)
    plt.title('График функции и её производной')
    plt.xlabel(var_str); plt.ylabel('Значение')
    
    plt.legend(); plt.show()

if __name__ == "__main__":
    print("Введите функцию (например: x**3 + 2*x**2 - 5*x + 7 или x**2 * y + exp(y)):")
    func = input("> ")
    print("\nВведите переменную для дифференцирования и графика (только одну, например 'x'):")
    var = input("> ")
    clean_var = var.strip().split()[0]
    all_vars = sympify(func).free_symbols

    print(f"1) Функция: {func}")
    print(f"   Производная по {clean_var}: {get_derivative(func, clean_var)}\n")
    print(f"2) Частные производные:")
    if not all_vars:
        print("   (В уравнении нет переменных, только константы)")
    else:
        for v in all_vars:
            print(f"   ∂/∂{v}: {get_derivative(func, str(v))}")
    print()
    
    print(f"3) Построение графиков (зависимость от {clean_var}):")
    plot_function(func, clean_var, -15, 15)