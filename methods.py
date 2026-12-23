import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline

def parse_expr(expr_str, variables):
    local_dict = {v: sp.Symbol(v) for v in variables}
    return sp.sympify(expr_str, locals=local_dict)

def make_func(expr, variables):
    syms = [sp.Symbol(v) for v in variables]
    return sp.lambdify(syms if len(syms) > 1 else syms[0], expr, modules=["numpy"])

#проверяет непрерывность двумя способами
def check_continuity(expr, var, a, b, n=1000):
    sym = sp.Symbol(var)
    singularities = []
    try:
        sing = sp.calculus.util.singularities(expr, sym)
        for s in sing:
            try:
                val = complex(s.evalf())
                if abs(val.imag) < 1e-9 and a <= val.real <= b:
                    singularities.append(val.real)
            except Exception:
                pass
    except Exception:
        pass
    x = np.linspace(a, b, n)
    f = make_func(expr, [var])
    y = f(x)
    finite = np.all(np.isfinite(y))
    jumps = []
    for i in range(len(y) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]):
            if abs(y[i + 1] - y[i]) > 1e4 or (y[i] * y[i + 1] < 0 and min(abs(y[i]), abs(y[i + 1])) > 100):
                jumps.append(round((x[i] + x[i + 1]) / 2, 6))
    is_cont = finite and len(singularities) == 0 and len(jumps) == 0
    msg = []
    msg.append(f"Область: [{a}, {b}]")
    msg.append(f"Точки разрыва (аналитически): {singularities if singularities else 'не найдены'}")
    msg.append(f"Скачки/разрывы на сетке: {jumps if jumps else 'не найдены'}")
    msg.append(f"Функция непрерывна на отрезке: {'ДА' if is_cont else 'НЕТ'}")
    return is_cont, "\n".join(msg), singularities

#разбивает отрезок сеткой и ищет интервалы
def localize_roots(expr, var, a, b, n=1000):
    f = make_func(expr, [var])
    x = np.linspace(a, b, n)
    y = f(x)
    singularities = []
    try:
        sym = sp.Symbol(var)
        sing = sp.calculus.util.singularities(expr, sym)
        for s in sing:
            try:
                val = complex(s.evalf())
                if abs(val.imag) < 1e-9 and a <= val.real <= b:
                    singularities.append(val.real)
            except Exception:
                pass
    except Exception:
        pass
    intervals = []
    for i in range(len(x) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]):
            if y[i] == 0:
                intervals.append((x[i], x[i]))
            elif y[i] * y[i + 1] < 0:
                if any(x[i] <= s <= x[i + 1] for s in singularities):
                    continue
                intervals.append((x[i], x[i + 1]))
    if len(x) > 1 and y[-1] == 0:
        intervals.append((x[-1], x[-1]))
    return intervals

#метод половинного деления
def bisection_method(f, a, b, tol=1e-6, step=1.0, max_iter=1000):
    if f(a) * f(b) > 0:
        raise ValueError("На концах отрезка функция имеет одинаковые знаки")
    log = []
    log.append(f"Метод половинного деления | отрезок=[{a}, {b}], точность={tol}, шаг={step}")
    log.append(f"{'Итер':<5}{'a':<14}{'b':<14}{'c':<14}{'f(c)':<14}{'|b-a|/2':<14}")
    c = (a + b) / 2
    for i in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        err = abs(b - a) / 2
        log.append(f"{i:<5}{a:<14.8f}{b:<14.8f}{c:<14.8f}{fc:<14.8f}{err:<14.8f}")
        if abs(fc) < tol or err < tol:
            log.append(f"Корень найден: x = {c:.8f}, f(x) = {fc:.8f}, итераций = {i}")
            return c, "\n".join(log), [(a, b, c)]
        if i == 1 and step and step > 0:
            pass
        if f(a) * fc < 0:
            b = c
        else:
            a = c
    log.append(f"Достигнут лимит итераций: x = {c:.8f}")
    return c, "\n".join(log), [(a, b, c)]

#проводит прямую через концы отрезка
def chord_method(f, a, b, tol=1e-6, max_iter=1000):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("На концах отрезка функция имеет одинаковые знаки")
    log = []
    log.append(f"Метод хорд | отрезок=[{a}, {b}], точность={tol}")
    log.append(f"{'Итер':<5}{'a':<14}{'b':<14}{'c':<14}{'f(c)':<14}{'|f(c)|':<14}")
    segments = []
    c = a
    for i in range(1, max_iter + 1):
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        segments.append(((a, fa), (b, fb)))
        log.append(f"{i:<5}{a:<14.8f}{b:<14.8f}{c:<14.8f}{fc:<14.8f}{abs(fc):<14.8f}")
        if abs(fc) < tol:
            log.append(f"Корень найден: x = {c:.8f}, f(x) = {fc:.8f}, итераций = {i}")
            return c, "\n".join(log), segments
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    log.append(f"Достигнут лимит итераций: x = {c:.8f}")
    return c, "\n".join(log), segments

#метод касательных
def newton_method(f, df, x0, tol=1e-6, max_iter=1000):
    x = x0
    log = []
    log.append(f"Метод касательных (Ньютона) | x0={x0}, точность={tol}")
    hder = "f'(x)"
    log.append(f"{'Итер':<5}{'x':<16}{'f(x)':<16}{hder:<16}{'x_next':<16}")
    tangents = []
    for i in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < 1e-14:
            raise ValueError("Производная близка к нулю")
        x_next = x - fx / dfx
        tangents.append((x, fx, dfx, x_next))
        log.append(f"{i:<5}{x:<16.8f}{fx:<16.8f}{dfx:<16.8f}{x_next:<16.8f}")
        if abs(x_next - x) < tol or abs(fx) < tol:
            log.append(f"Корень найден: x = {x_next:.8f}, f(x) = {f(x_next):.8f}, итераций = {i}")
            return x_next, "\n".join(log), tangents
        x = x_next
    log.append(f"Достигнут лимит итераций: x = {x:.8f}")
    return x, "\n".join(log), tangents

#три способа интерполяции по заданным точкам
def lagrange_interpolation(x, y, x_new):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    res = np.zeros_like(x_new, dtype=float)
    for i in range(n):
        term = np.ones_like(x_new, dtype=float)
        for j in range(n):
            if i != j:
                term *= (x_new - x[j]) / (x[i] - x[j])
        res += y[i] * term
    return res

def newton_interpolation(x, y, x_new):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    coef = np.zeros((n, n))
    coef[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            coef[i, j] = (coef[i + 1, j - 1] - coef[i, j - 1]) / (x[i + j] - x[i])
    res = np.zeros_like(x_new, dtype=float)
    for k, xv in enumerate(x_new):
        p = coef[0, 0]
        prod = 1.0
        for i in range(1, n):
            prod *= (xv - x[i - 1])
            p += coef[0, i] * prod
        res[k] = p
    return res

def spline_interpolation(x, y, x_new):
    cs = CubicSpline(x, y)
    return cs(x_new)

#три вида экстраполяции за пределами исходных точек
def linear_extrapolation(x, y, x_new):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    res = np.zeros_like(x_new, dtype=float)
    for idx, xv in enumerate(x_new):
        if xv < x[0]:
            res[idx] = y[0] + (xv - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
        elif xv > x[-1]:
            res[idx] = y[-1] + (xv - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
        else:
            res[idx] = np.interp(xv, x, y)
    return res

def polynomial_extrapolation(x, y, x_new, degree=2):
    deg = min(degree, len(x) - 1)
    coeffs = np.polyfit(x, y, deg)
    return np.polyval(coeffs, x_new)

def exponential_extrapolation(x, y, x_new):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.any(y <= 0):
        raise ValueError("Для экспоненциальной экстраполяции все y должны быть > 0")
    coeffs = np.polyfit(x, np.log(y), 1)
    return np.exp(np.polyval(coeffs, x_new))

#символьное дифференцирование через sympy.diff
def derivative_symbolic(expr, var):
    sym = sp.Symbol(var)
    return sp.diff(expr, sym)

def partial_derivative_symbolic(expr, var):
    sym = sp.Symbol(var)
    return sp.diff(expr, sym)