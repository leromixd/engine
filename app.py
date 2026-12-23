import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from methods import (
    parse_expr, make_func, check_continuity, localize_roots,
    bisection_method, chord_method, newton_method,
    lagrange_interpolation, newton_interpolation, spline_interpolation,
    linear_extrapolation, polynomial_extrapolation, exponential_extrapolation,
    derivative_symbolic, partial_derivative_symbolic
)

class NumericalApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Численные методы: Практические 2, 3, 5")
        self.geometry("1250x800")
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)
        self.tab_p2 = ttk.Frame(self.notebook)
        self.tab_p3 = ttk.Frame(self.notebook)
        self.tab_p5 = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_p2, text="Практическая 2")
        self.notebook.add(self.tab_p3, text="Практическая 3")
        self.notebook.add(self.tab_p5, text="Практическая 5")
        self.build_p2()
        self.build_p3()
        self.build_p5()

    def make_canvas(self, parent):
        fig = Figure(figsize=(6, 4), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, ax, canvas

    def build_p2(self):
        frame_ctrl = ttk.Frame(self.tab_p2)
        frame_ctrl.pack(side="left", fill="y", padx=10, pady=10)
        ttk.Label(frame_ctrl, text="Функция f(x):").pack(anchor="w")
        self.p2_f = ttk.Entry(frame_ctrl, width=30)
        self.p2_f.insert(0, "x**3 - 2*x - 5")
        self.p2_f.pack()
        ttk.Label(frame_ctrl, text="Диапазон x (a, b):").pack(anchor="w")
        self.p2_range = ttk.Entry(frame_ctrl, width=30)
        self.p2_range.insert(0, "-3, 5")
        self.p2_range.pack()
        ttk.Label(frame_ctrl, text="Многомерная f(x, y):").pack(anchor="w")
        self.p2_multi = ttk.Entry(frame_ctrl, width=30)
        self.p2_multi.insert(0, "x**2 + y**2 + sin(x*y)")
        self.p2_multi.pack()
        ttk.Label(frame_ctrl, text="Переменная частной производной:").pack(anchor="w")
        self.p2_var = ttk.Entry(frame_ctrl, width=30)
        self.p2_var.insert(0, "x")
        self.p2_var.pack()
        ttk.Button(frame_ctrl, text="Производная и график", command=self.run_p2_deriv).pack(pady=5)
        ttk.Button(frame_ctrl, text="Частная производная", command=self.run_p2_partial).pack(pady=5)
        self.p2_out = tk.Text(frame_ctrl, width=38, height=25)
        self.p2_out.pack(pady=5)
        frame_plot = ttk.Frame(self.tab_p2)
        frame_plot.pack(side="right", fill="both", expand=True)
        self.p2_fig, self.p2_ax, self.p2_canvas = self.make_canvas(frame_plot)

    def run_p2_deriv(self):
        try:
            expr = parse_expr(self.p2_f.get(), ["x"])
            dexpr = derivative_symbolic(expr, "x")
            a, b = [float(v.strip()) for v in self.p2_range.get().split(",")]
            f = make_func(expr, ["x"])
            df = make_func(dexpr, ["x"])
            x = np.linspace(a, b, 400)
            self.p2_ax.clear()
            self.p2_ax.plot(x, f(x), label=f"f(x) = {expr}")
            self.p2_ax.plot(x, df(x), label=f"f'(x) = {dexpr}", linestyle="--")
            self.p2_ax.axhline(0, color="black", linewidth=0.7)
            self.p2_ax.legend()
            self.p2_ax.grid(True)
            self.p2_canvas.draw()
            self.p2_out.delete("1.0", "end")
            self.p2_out.insert("end", f"f(x) = {expr}\nf'(x) = {dexpr}\n")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def run_p2_partial(self):
        try:
            expr = parse_expr(self.p2_multi.get(), ["x", "y"])
            var = self.p2_var.get().strip()
            dexpr = partial_derivative_symbolic(expr, var)
            self.p2_out.delete("1.0", "end")
            self.p2_out.insert("end", f"f(x,y) = {expr}\ndf/d{var} = {dexpr}\n")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def build_p3(self):
        frame_ctrl = ttk.Frame(self.tab_p3)
        frame_ctrl.pack(side="left", fill="y", padx=10, pady=10)
        ttk.Label(frame_ctrl, text="Функция f(x):").pack(anchor="w")
        self.p3_f = ttk.Entry(frame_ctrl, width=30)
        self.p3_f.insert(0, "x**3 - 2*x - 5")
        self.p3_f.pack()
        ttk.Label(frame_ctrl, text="Отрезок (a, b):").pack(anchor="w")
        self.p3_range = ttk.Entry(frame_ctrl, width=30)
        self.p3_range.insert(0, "1, 3")
        self.p3_range.pack()
        ttk.Label(frame_ctrl, text="Точность:").pack(anchor="w")
        self.p3_tol = ttk.Entry(frame_ctrl, width=30)
        self.p3_tol.insert(0, "1e-6")
        self.p3_tol.pack()
        ttk.Label(frame_ctrl, text="Шаг / x0:").pack(anchor="w")
        self.p3_step = ttk.Entry(frame_ctrl, width=30)
        self.p3_step.insert(0, "2.5")
        self.p3_step.pack()
        ttk.Button(frame_ctrl, text="Непрерывность + локализация", command=self.run_p3_check).pack(pady=3)
        ttk.Button(frame_ctrl, text="Половинное деление", command=self.run_p3_bisect).pack(pady=3)
        ttk.Button(frame_ctrl, text="Метод хорд", command=self.run_p3_chord).pack(pady=3)
        ttk.Button(frame_ctrl, text="Метод Ньютона", command=self.run_p3_newton).pack(pady=3)
        self.p3_out = tk.Text(frame_ctrl, width=45, height=30)
        self.p3_out.pack(pady=5)
        frame_plot = ttk.Frame(self.tab_p3)
        frame_plot.pack(side="right", fill="both", expand=True)
        self.p3_fig, self.p3_ax, self.p3_canvas = self.make_canvas(frame_plot)

    def get_p3_inputs(self):
        expr = parse_expr(self.p3_f.get(), ["x"])
        a, b = [float(v.strip()) for v in self.p3_range.get().split(",")]
        tol = float(self.p3_tol.get().strip())
        return expr, a, b, tol

    def plot_p3_base(self, expr, a, b):
        f = make_func(expr, ["x"])
        x = np.linspace(a - 0.5*(b-a), b + 0.5*(b-a), 500)
        self.p3_ax.clear()
        self.p3_ax.plot(x, f(x), label="f(x)")
        self.p3_ax.axhline(0, color="black", linewidth=0.7)
        self.p3_ax.grid(True)
        return f

    def run_p3_check(self):
        try:
            expr, a, b, tol = self.get_p3_inputs()
            cont, msg, sings = check_continuity(expr, "x", a, b)
            roots = localize_roots(expr, "x", a, b)
            f = self.plot_p3_base(expr, a, b)
            for r1, r2 in roots:
                self.p3_ax.axvspan(r1, r2, color="orange", alpha=0.3)
                mid = (r1 + r2) / 2
                self.p3_ax.axvline(mid, color="red", linestyle="--")
            self.p3_ax.legend()
            self.p3_canvas.draw()
            self.p3_out.delete("1.0", "end")
            self.p3_out.insert("end", msg + "\nИнтервалы локализации корней:\n")
            for r in roots:
                self.p3_out.insert("end", f"  [{r[0]:.6f}, {r[1]:.6f}]\n")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def run_p3_bisect(self):
        try:
            expr, a, b, tol = self.get_p3_inputs()
            step = float(self.p3_step.get().strip())
            f = self.plot_p3_base(expr, a, b)
            root, log, steps = bisection_method(f, a, b, tol=tol, step=step)
            self.p3_ax.axvline(root, color="red", linestyle="--", label=f"root={root:.6f}")
            self.p3_ax.scatter([root], [0], color="red")
            self.p3_ax.legend()
            self.p3_canvas.draw()
            self.p3_out.delete("1.0", "end")
            self.p3_out.insert("end", log)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def run_p3_chord(self):
        try:
            expr, a, b, tol = self.get_p3_inputs()
            f = self.plot_p3_base(expr, a, b)
            root, log, segments = chord_method(f, a, b, tol=tol)
            for idx, (p1, p2) in enumerate(segments[:15]):
                self.p3_ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="green", alpha=0.6)
            self.p3_ax.axvline(root, color="red", linestyle="--", label=f"root={root:.6f}")
            self.p3_ax.scatter([root], [0], color="red")
            self.p3_ax.legend()
            self.p3_canvas.draw()
            self.p3_out.delete("1.0", "end")
            self.p3_out.insert("end", log)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def run_p3_newton(self):
        try:
            expr, a, b, tol = self.get_p3_inputs()
            x0 = float(self.p3_step.get().strip())
            dexpr = derivative_symbolic(expr, "x")
            f = self.plot_p3_base(expr, a, b)
            df = make_func(dexpr, ["x"])
            root, log, tangents = newton_method(f, df, x0, tol=tol)
            xmin, xmax = self.p3_ax.get_xlim()
            for x_i, fx_i, dfx_i, x_next in tangents[:10]:
                xs = np.linspace(max(xmin, min(x_i, x_next) - 0.5), min(xmax, max(x_i, x_next) + 0.5), 50)
                ys = fx_i + dfx_i * (xs - x_i)
                self.p3_ax.plot(xs, ys, color="purple", alpha=0.5)
            self.p3_ax.axvline(root, color="red", linestyle="--", label=f"root={root:.6f}")
            self.p3_ax.scatter([root], [0], color="red")
            self.p3_ax.legend()
            self.p3_canvas.draw()
            self.p3_out.delete("1.0", "end")
            self.p3_out.insert("end", log)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def build_p5(self):
        frame_ctrl = ttk.Frame(self.tab_p5)
        frame_ctrl.pack(side="left", fill="y", padx=10, pady=10)
        ttk.Label(frame_ctrl, text="X (через запятую):").pack(anchor="w")
        self.p5_x = ttk.Entry(frame_ctrl, width=30)
        self.p5_x.insert(0, "0, 1, 2, 3, 4")
        self.p5_x.pack()
        ttk.Label(frame_ctrl, text="Y (через запятую):").pack(anchor="w")
        self.p5_y = ttk.Entry(frame_ctrl, width=30)
        self.p5_y.insert(0, "1, 3, 7, 13, 21")
        self.p5_y.pack()
        ttk.Label(frame_ctrl, text="Диапазон построения (a, b):").pack(anchor="w")
        self.p5_range = ttk.Entry(frame_ctrl, width=30)
        self.p5_range.insert(0, "-1, 6")
        self.p5_range.pack()
        ttk.Label(frame_ctrl, text="Степень полинома:").pack(anchor="w")
        self.p5_deg = ttk.Entry(frame_ctrl, width=30)
        self.p5_deg.insert(0, "2")
        self.p5_deg.pack()
        ttk.Button(frame_ctrl, text="Интерполяция", command=self.run_p5_interp).pack(pady=5)
        ttk.Button(frame_ctrl, text="Экстраполяция", command=self.run_p5_extrap).pack(pady=5)
        self.p5_out = tk.Text(frame_ctrl, width=38, height=25)
        self.p5_out.pack(pady=5)
        frame_plot = ttk.Frame(self.tab_p5)
        frame_plot.pack(side="right", fill="both", expand=True)
        self.p5_fig, self.p5_ax, self.p5_canvas = self.make_canvas(frame_plot)

    def get_p5_points(self):
        x = np.array([float(v.strip()) for v in self.p5_x.get().split(",")])
        y = np.array([float(v.strip()) for v in self.p5_y.get().split(",")])
        if len(x) != len(y):
            raise ValueError("Количество X и Y должно совпадать")
        a, b = [float(v.strip()) for v in self.p5_range.get().split(",")]
        return x, y, a, b

    def run_p5_interp(self):
        try:
            x, y, a, b = self.get_p5_points()
            x_new = np.linspace(a, b, 500)
            y_lag = lagrange_interpolation(x, y, x_new)
            y_new = newton_interpolation(x, y, x_new)
            y_spl = spline_interpolation(x, y, x_new)
            self.p5_ax.clear()
            self.p5_ax.scatter(x, y, color="red", zorder=5, label="Исходные точки")
            self.p5_ax.plot(x_new, y_lag, label="Лагранж")
            self.p5_ax.plot(x_new, y_new, label="Ньютон", linestyle="--")
            self.p5_ax.plot(x_new, y_spl, label="Сплайн")
            self.p5_ax.axvspan(a, x[0], color="gray", alpha=0.1)
            self.p5_ax.axvspan(x[-1], b, color="gray", alpha=0.1)
            self.p5_ax.legend()
            self.p5_ax.grid(True)
            self.p5_canvas.draw()
            self.p5_out.delete("1.0", "end")
            self.p5_out.insert("end", "Интерполяция выполнена для:\nЛагранж, Ньютон, Сплайн\n")
            self.p5_out.insert("end", f"Значения в x=({a}..{b}) построены.\n")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def run_p5_extrap(self):
        try:
            x, y, a, b = self.get_p5_points()
            deg = int(self.p5_deg.get().strip())
            x_new = np.linspace(a, b, 500)
            y_lin = linear_extrapolation(x, y, x_new)
            y_poly = polynomial_extrapolation(x, y, x_new, degree=deg)
            y_exp = exponential_extrapolation(x, y, x_new) if np.all(y > 0) else None
            self.p5_ax.clear()
            self.p5_ax.scatter(x, y, color="red", zorder=5, label="Исходные точки")
            self.p5_ax.plot(x_new, y_lin, label="Линейная")
            self.p5_ax.plot(x_new, y_poly, label=f"Полиномиальная (deg={deg})", linestyle="--")
            if y_exp is not None:
                self.p5_ax.plot(x_new, y_exp, label="Экспоненциальная", linestyle=":")
            else:
                self.p5_out.insert("end", "Экспоненциальная недоступна: есть y <= 0\n")
            self.p5_ax.axvline(x[0], color="gray", linestyle="--", alpha=0.5)
            self.p5_ax.axvline(x[-1], color="gray", linestyle="--", alpha=0.5)
            self.p5_ax.legend()
            self.p5_ax.grid(True)
            self.p5_canvas.draw()
            self.p5_out.delete("1.0", "end")
            self.p5_out.insert("end", "Экстраполяция выполнена:\nЛинейная, Полиномиальная, Экспоненциальная\n")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
