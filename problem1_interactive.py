"""
================================================================================
  实验4.3.1 — 二维导热温度场数值模拟 (交互式版本)
  2D Unsteady Heat Conduction — Interactive Version

  支持:
  - 交互式输入所有参数
  - 热扩散率 a(x,y) 为位置的函数 (常数/连续/分段)
  - 初始温度 T0(x,y) 为位置的函数
  - 四边独立边界条件 (Dirichlet / 绝热 / 对流)
  - 自定义网格点数, 显示最大稳定时间步长
  - Fourier数 (Fo) 表示
================================================================================

控制方程:   dT/dt = a(x,y)·(d^2T/dx^2 + d^2T/dy^2)

离散 (FTCS): T(i,j)^(n+1) = T(i,j)^n
              + Fo_x(i,j)·[T(i+1,j)^n - 2T(i,j)^n + T(i-1,j)^n]
              + Fo_y(i,j)·[T(i,j+1)^n - 2T(i,j)^n + T(i,j-1)^n]

其中:  Fo_x(i,j) = a(i,j)·Deltat/Deltax^2
       Fo_y(i,j) = a(i,j)·Deltat/Deltay^2

稳定性: max(Fo_x + Fo_y) <= 0.5
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import re
import sys
import os

# =============================================================================
# 安全表达式解析器
# =============================================================================

# 允许的 numpy 函数 (安全命名空间)
_SAFE_FUNCTIONS = {
    'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
    'arcsin': np.arcsin, 'arccos': np.arccos, 'arctan': np.arctan,
    'sinh': np.sinh, 'cosh': np.cosh, 'tanh': np.tanh,
    'exp': np.exp, 'log': np.log, 'log10': np.log10, 'sqrt': np.sqrt,
    'abs': np.abs, 'sign': np.sign,
    'pi': np.pi, 'e': np.e,
    'where': np.where,
    'minimum': np.minimum, 'maximum': np.maximum,
    'clip': np.clip,
    'floor': np.floor, 'ceil': np.ceil,
    'heaviside': lambda x: np.where(x >= 0, 1.0, 0.0),
    'deg2rad': np.deg2rad, 'rad2deg': np.rad2deg,
}


def make_function(expr_str, var_names=('x', 'y')):
    """
    将用户输入的表达式字符串转换为可调用的 numpy 函数。

    参数:
      expr_str: 表达式字符串，如 "500 + 100*sin(pi*x/8)"
      var_names: 变量名元组，如 ('x', 'y') 或 ('s', 't')

    返回:
      func: callable(*arrays) -> array
      is_constant: bool
      const_value: float (仅当 is_constant=True)
    """
    expr_str = expr_str.strip()

    # 尝试解析为纯数字
    try:
        val = float(expr_str)
        return (lambda *args: np.full_like(args[0], val) if len(args) > 0
                else val), True, val
    except (ValueError, TypeError):
        pass

    # 编译为函数
    # 构建参数列表
    var_list = ', '.join(var_names)

    # 构建函数体: 对输入数组的每个元素执行表达式
    # 直接用 numpy 向量化 — 表达式应使用 numpy 函数
    code = f"def _user_func({var_list}):\n    return ({expr_str})\n"

    # 安全的全局/局部命名空间
    local_ns = {}
    exec(code, _SAFE_FUNCTIONS, local_ns)
    func = local_ns['_user_func']

    return func, False, None


def evaluate_on_grid(func, X, Y, t=0.0):
    """
    在网格上计算函数值。

    参数:
      func: callable(x, y) 或 callable(x, y, t)
      X, Y: numpy meshgrid 数组
      t: 时间 (可选)
    返回:
      values: numpy array, 与 X 同形状
    """
    import inspect
    try:
        sig = inspect.signature(func)
        n_params = len(sig.parameters)
    except (ValueError, TypeError):
        n_params = 2

    if n_params <= 2:
        return np.asarray(func(X, Y), dtype=np.float64)
    else:
        return np.asarray(func(X, Y, t), dtype=np.float64)


def evaluate_boundary(func, coord, t=0.0):
    """
    在边界坐标上计算函数值 (1D 数组)。

    参数:
      func: callable(s) 或 callable(s, t)
      coord: 1D numpy array, 沿边界的坐标
      t: 时间
    返回:
      values: 1D numpy array
    """
    import inspect
    try:
        sig = inspect.signature(func)
        n_params = len(sig.parameters)
    except (ValueError, TypeError):
        n_params = 1

    coord = np.asarray(coord)
    if n_params <= 1:
        return np.full_like(coord, func(coord)) if not isinstance(func(coord), np.ndarray) else np.asarray(func(coord))
    else:
        return np.asarray(func(coord, t))


def evaluate_on_grid_3d(func, X, Y, t):
    """
    在网格上计算三参数函数值 (x, y, t)。
    用于内热源 Q(x,y,t)。
    """
    return np.asarray(func(X, Y, t), dtype=np.float64)


# =============================================================================
# 交互式二维导热求解器
# =============================================================================

class InteractiveHeatConduction:
    """交互式二维非稳态导热求解器"""

    def __init__(self):
        # 几何
        self.Lx = 8.0
        self.Ly = 8.0

        # 网格
        self.nx = 41
        self.ny = 41
        self.dx = None
        self.dy = None
        self.X = None
        self.Y = None

        # 材料物性 (默认: 纯铁)
        self.rho = 7.87     # 密度 [g/cm³]
        self.Cp_mat = 0.45  # 比热 [J/(g·K)]
        self.k_mat = 0.80   # 导热系数 [W/(cm·K)]
        self.use_material = False  # True=从物性算a, False=直接输入a

        # 热扩散率
        self.a_func = None       # callable(x,y)
        self.a_is_const = True
        self.a_const = 0.05
        self.a_field = None      # 2D array, 在 run() 中计算

        # 初始温度
        self.T0_func = None
        self.T0_is_const = True
        self.T0_const = 500.0

        # 内热源 Q(x,y,t) [W/cm³]
        self.Q_func = None
        self.Q_is_const = True
        self.Q_const = 0.0

        # 边界条件: {'left': (type, value), ...}
        self.bc = {
            'left':  ('dirichlet', 100.0),
            'right': ('dirichlet', 100.0),
            'bottom': ('dirichlet', 100.0),
            'top': ('dirichlet', 100.0),
        }

        # 时间
        self.dt = None
        self.safety = 0.8
        self.t_targets = [60, 300, 600]
        self.t_total = None
        self.n_steps = None

        # 结果
        self.T = None
        self.saved_fields = {}
        self.history = {}
        self.t_history = []

        # 输出
        self.output_prefix = 'problem1'

    # =========================================================================
    # 交互式输入
    # =========================================================================

    def interactive_input(self):
        """主交互输入流程"""
        print("\n" + "=" * 60)
        print("  二维非稳态导热 — 交互式数值模拟")
        print("  控制方程: dT/dt = a(x,y) * (d^2T/dx^2 + d^2T/dy^2)")
        print("=" * 60)

        self._input_domain()
        self._input_grid()
        self._input_diffusivity()
        self._input_initial_temp()
        self._input_boundary_conditions()
        self._input_heat_source()
        self._input_time()
        self._input_output()
        self._summary()

    def _input_domain(self):
        print("\n--- 1. 计算区域 ---")
        while True:
            try:
                s = input(f"  x方向长度 Lx [cm] (默认 {self.Lx}): ").strip()
                if s:
                    self.Lx = float(s)
                s = input(f"  y方向长度 Ly [cm] (默认 {self.Ly}): ").strip()
                if s:
                    self.Ly = float(s)
                if self.Lx > 0 and self.Ly > 0:
                    break
                print("  [!] 长度必须为正数")
            except ValueError:
                print("  [!] 请输入有效数字")

    def _input_grid(self):
        print("\n--- 2. 网格划分 ---")
        while True:
            try:
                s = input(f"  x方向节点数 nx (默认 {self.nx}): ").strip()
                if s:
                    self.nx = int(s)
                s = input(f"  y方向节点数 ny (默认 {self.ny}): ").strip()
                if s:
                    self.ny = int(s)
                if self.nx >= 3 and self.ny >= 3:
                    break
                print("  [!] 节点数至少为 3")
            except ValueError:
                print("  [!] 请输入有效整数")

        self.dx = self.Lx / (self.nx - 1)
        self.dy = self.Ly / (self.ny - 1)
        print(f"  -> 空间步长: dx = {self.dx:.4f} cm, dy = {self.dy:.4f} cm")

        # 创建网格
        x = np.linspace(0, self.Lx, self.nx)
        y = np.linspace(0, self.Ly, self.ny)
        self.X, self.Y = np.meshgrid(x, y)

    def _input_diffusivity(self):
        print("\n--- 3. 热扩散率 / 材料物性 ---")
        print("  选择输入方式:")
        print("    [1] 直接输入热扩散率 a [cm²/s]")
        print("    [2] 输入材料物性 (密度 rho, 比热 Cp, 导热系数 k), 自动计算 a = k/(rho*Cp)")
        print(f"        默认纯铁: rho={self.rho} g/cm³, Cp={self.Cp_mat} J/(g·K), k={self.k_mat} W/(cm·K)")
        print(f"        对应 a = {self.k_mat/(self.rho*self.Cp_mat):.4f} cm²/s")

        choice = input("  选择 [1/2] (默认 1): ").strip()

        if choice == '2':
            self.use_material = True
            s = input(f"    密度 rho [g/cm³] (默认 {self.rho}): ").strip()
            if s: self.rho = float(s)
            s = input(f"    比热 Cp [J/(g·K)] (默认 {self.Cp_mat}): ").strip()
            if s: self.Cp_mat = float(s)
            s = input(f"    导热系数 k [W/(cm·K)] (默认 {self.k_mat}): ").strip()
            if s: self.k_mat = float(s)
            self.a_const = self.k_mat / (self.rho * self.Cp_mat)
            self.a_func, self.a_is_const, self.a_const = make_function(str(self.a_const))
            self.a_max = self.a_const
            print(f"    -> a = k/(rho*Cp) = {self.k_mat}/({self.rho}*{self.Cp_mat}) = {self.a_const:.6f} cm²/s")
        else:
            self.use_material = False
            print("  可以输入常数或表达式。表达式中可用变量: x, y")
            print("  例: 0.05")
            print("  例: 0.05 + 0.01*sin(pi*x/8)")
            print("  例: where(x < 4, 0.05, 0.03)   (分段)")

            expr = input("  a(x,y) = ").strip()
            if not expr:
                expr = "0.05"

            self.a_func, self.a_is_const, self.a_const = make_function(expr, ('x', 'y'))

            if self.a_is_const:
                print(f"  -> 常数热扩散率: a = {self.a_const} cm²/s")
            else:
                print("  -> 非均匀热扩散率 a(x,y) 已注册")
                if self.X is not None:
                    a_preview = evaluate_on_grid(self.a_func, self.X, self.Y)
                    print(f"     a 范围: [{a_preview.min():.4f}, {a_preview.max():.4f}] cm²/s")
                    self.a_max = a_preview.max()
                else:
                    self.a_max = self.a_const
            if self.a_is_const:
                self.a_max = self.a_const

    def _input_initial_temp(self):
        print("\n--- 4. 初始温度 T0(x,y) [ deg C] ---")
        print("  可以输入常数或表达式。")
        print("  例: 500")
        print("  例: 500 - 100*(x/8)")
        print("  例: where((x-4)**2+(y-4)**2 < 9, 500, 300)")

        expr = input("  T0(x,y) = ").strip()
        if not expr:
            expr = "500"

        self.T0_func, self.T0_is_const, self.T0_const = make_function(expr, ('x', 'y'))

        if self.T0_is_const:
            print(f"  -> 均匀初始温度: T0 = {self.T0_const}  deg C")
        else:
            print("  -> 非均匀初始温度 T0(x,y) 已注册")
            if self.X is not None:
                T0_preview = evaluate_on_grid(self.T0_func, self.X, self.Y)
                print(f"     T0 范围: [{T0_preview.min():.1f}, {T0_preview.max():.1f}]  deg C")

    def _input_boundary_conditions(self):
        print("\n--- 5. 边界条件 ---")
        print("  对每条边界选择类型:")
        print("    [D] Dirichlet: 固定温度 T = const 或 T = f(坐标, t)")
        print("    [N] Neumann:   绝热 dT/dn = 0")
        print("    [C] Convective: 对流换热 -k*dT/dn = h*(T - T_inf) [暂简化]")

        sides = [
            ('left', f'x=0 (左边界), 0 <= y <= {self.Ly}'),
            ('right', f'x={self.Lx} (右边界), 0 <= y <= {self.Ly}'),
            ('bottom', f'y=0 (下边界), 0 <= x <= {self.Lx}'),
            ('top', f'y={self.Ly} (上边界), 0 <= x <= {self.Lx}'),
        ]

        for side_key, side_desc in sides:
            print(f"\n  [{side_key}] {side_desc}")
            while True:
                choice = input("  类型 [D]irichlet / [N]eumann / 跳过=同左: ").strip().lower()

                if choice == '' and side_key != 'left':
                    # 使用前一边界的设置
                    prev_key = sides[sides.index((side_key, side_desc)) - 1][0]
                    self.bc[side_key] = self.bc[prev_key]
                    bc_type, bc_val = self.bc[prev_key]
                    print(f"    -> 同 {prev_key}: {bc_type}, {bc_val}")
                    break

                if choice in ('n', 'neumann'):
                    self.bc[side_key] = ('neumann', 0.0)
                    print("    -> 绝热边界 dT/dn = 0")
                    break

                elif choice in ('d', 'dirichlet', ''):
                    print("    输入温度 (常数 或 沿边界坐标的表达式):")
                    print("    变量: s=沿边界坐标[cm], t=时间[s]")
                    print("    例: 100,  500*exp(-0.001*t),  100 + 50*sin(pi*s/L)")

                    val = input("    T = ").strip()
                    if not val:
                        val = "100"

                    try:
                        fval = float(val)
                        self.bc[side_key] = ('dirichlet', fval)
                        print(f"    -> Dirichlet: T = {fval}  deg C")
                    except ValueError:
                        # 表达式
                        if side_key in ('left', 'right'):
                            coord_var = 'y'
                        else:
                            coord_var = 'x'
                        func, is_c, c_val = make_function(val, (coord_var, 't'))
                        self.bc[side_key] = ('dirichlet', func)
                        print(f"    -> Dirichlet: T = f({coord_var}, t) 已注册")
                    break

                elif choice in ('c', 'convective'):
                    print("    [!] 对流边界暂简化为固定温度")
                    val = input("    等效温度 T = ").strip()
                    if not val:
                        val = "100"
                    try:
                        fval = float(val)
                        self.bc[side_key] = ('dirichlet', fval)
                    except ValueError:
                        if side_key in ('left', 'right'):
                            coord_var = 'y'
                        else:
                            coord_var = 'x'
                        func, is_c, c_val = make_function(val, (coord_var, 't'))
                        self.bc[side_key] = ('dirichlet', func)
                    break

                else:
                    print("  [!] 请输入 D/d/N/n (或留空继承)")

    def _input_heat_source(self):
        print("\n--- 5.5. 内热源 Q(x,y,t) [W/cm³] ---")
        print("  体积热源密度。0 = 无热源。表达式可用变量: x, y, t")
        print("  支持 numpy 函数和移动热源。")
        print("  例: 0")
        print("  例: 5000*exp(-((x-0.2*t)**2 + (y-4)**2)/(2*0.3**2))  (高斯移动热源)")
        print("  例: 100*where(x < 0.5*t, 0.5, 0)  (均匀移动热源)")

        expr = input("  Q(x,y,t) = ").strip()
        if not expr:
            expr = "0"

        self.Q_func, self.Q_is_const, self.Q_const = make_function(expr, ('x', 'y', 't'))

        if self.Q_is_const and self.Q_const == 0:
            print("  -> 无内热源")
        elif self.Q_is_const:
            print(f"  -> 均匀内热源: Q = {self.Q_const} W/cm³")
        else:
            print("  -> 非均匀/时变内热源 Q(x,y,t) 已注册")

    def _input_time(self):
        print("\n--- 6. 时间参数 ---")

        # 计算最大稳定时间步长
        if self.a_is_const and self.X is not None:
            a_max = self.a_const
        elif hasattr(self, 'a_max'):
            a_max = self.a_max
        else:
            a_max = 0.05  # fallback

        inv_dx2 = 1.0 / self.dx**2
        inv_dy2 = 1.0 / self.dy**2
        dt_max = 0.5 / (a_max * (inv_dx2 + inv_dy2))

        print(f"  基于均匀网格的稳定性分析:")
        print(f"    Fo_x_max = a_max * dt / dx^2 = {a_max} * dt / {self.dx**2:.4f}")
        print(f"    Fo_y_max = a_max * dt / dy^2 = {a_max} * dt / {self.dy**2:.4f}")
        print(f"    稳定性条件: Fo_x + Fo_y <= 0.5")
        print(f"    -> dt_max = 0.5 / ({a_max} * ({inv_dx2:.4f} + {inv_dy2:.4f}))")
        print(f"    -> dt_max = {dt_max:.6f} s")

        while True:
            choice = input(f"\n  选择方式: [1] 安全系数 (默认0.8)  [2] 直接输入dt [s]: ").strip()
            if not choice or choice == '1':
                s = input(f"  安全系数 (0~1, 默认 {self.safety}): ").strip()
                if s:
                    try:
                        self.safety = float(s)
                    except ValueError:
                        print("  [!] 使用默认值 0.8")
                        self.safety = 0.8
                if not 0 < self.safety <= 1:
                    self.safety = 0.8
                self.dt = self.safety * dt_max
                break
            elif choice == '2':
                try:
                    s = input("  dt [s] = ").strip()
                    self.dt = float(s)
                    if self.dt > dt_max:
                        print(f"  [!] 警告: dt = {self.dt:.6f} > dt_max = {dt_max:.6f}")
                        print(f"       稳定性条件可能不满足!")
                        yn = input("  是否继续? [y/N]: ").strip().lower()
                        if yn != 'y':
                            continue
                    break
                except ValueError:
                    print("  [!] 请输入有效数字")
            else:
                print("  [!] 请输入 1 或 2")

        # 显示实际 Fo
        Fo_x_vals = evaluate_on_grid(self.a_func, self.X, self.Y) * self.dt / self.dx**2 if not self.a_is_const else self.a_const * self.dt / self.dx**2
        Fo_y_vals = evaluate_on_grid(self.a_func, self.X, self.Y) * self.dt / self.dy**2 if not self.a_is_const else self.a_const * self.dt / self.dy**2

        if isinstance(Fo_x_vals, np.ndarray):
            print(f"\n  实际 Fourier 数:")
            print(f"    Fo_x 范围: [{Fo_x_vals.min():.6f}, {Fo_x_vals.max():.6f}]")
            print(f"    Fo_y 范围: [{Fo_y_vals.min():.6f}, {Fo_y_vals.max():.6f}]")
            print(f"    Fo_x + Fo_y 最大值: {(Fo_x_vals + Fo_y_vals).max():.6f}")
            if (Fo_x_vals + Fo_y_vals).max() > 0.5:
                print(f"    [!] 警告: Fo_x + Fo_y = {(Fo_x_vals+Fo_y_vals).max():.6f} > 0.5, 可能不稳定!")
        else:
            print(f"\n  实际 Fourier 数:")
            print(f"    Fo_x = {Fo_x_vals:.6f}")
            print(f"    Fo_y = {Fo_y_vals:.6f}")
            print(f"    Fo_x + Fo_y = {Fo_x_vals + Fo_y_vals:.6f}")

    def _input_output(self):
        print("\n--- 7. 输出设置 ---")
        s = input("  输出时刻 [s] (逗号分隔, 默认 60,300,600): ").strip()
        if s:
            try:
                self.t_targets = [float(x.strip()) for x in s.split(',')]
            except ValueError:
                print("  [!] 格式错误, 使用默认值")
        self.t_total = max(self.t_targets)
        self.n_steps = int(self.t_total / self.dt)
        print(f"  总模拟时间: {self.t_total} s, 时间步数: {self.n_steps:,}")

        s = input("  输出文件前缀 (默认 problem1): ").strip()
        if s:
            self.output_prefix = s

    def _summary(self):
        """打印参数汇总"""
        print("\n" + "=" * 60)
        print("  参数汇总")
        print("=" * 60)
        print(f"  区域: {self.Lx} x {self.Ly} cm")
        print(f"  网格: {self.nx} x {self.ny} (dx={self.dx:.4f}, dy={self.dy:.4f})")
        print(f"  时间步长: dt = {self.dt:.6f} s")
        print(f"  总步数: {self.n_steps:,}")
        print(f"  输出时刻: {self.t_targets} s")
        if self.use_material:
            print(f"  材料物性: rho={self.rho} g/cm^3, Cp={self.Cp_mat} J/(g.K), k={self.k_mat} W/(cm.K)")
            print(f"  热扩散率: a = k/(rho*Cp) = {self.a_const:.6f} cm^2/s (由物性计算)")
        elif self.a_is_const:
            print(f"  热扩散率: a = {self.a_const} cm^2/s (常数)")
        else:
            print(f"  热扩散率: a(x,y) (非均匀)")
        if self.T0_is_const:
            print(f"  初始温度: T0 = {self.T0_const}  deg C")
        else:
            print(f"  初始温度: T0(x,y) (非均匀)")
        if self.Q_is_const and self.Q_const == 0:
            print(f"  内热源: 无")
        elif self.Q_is_const:
            print(f"  内热源: Q = {self.Q_const} W/cm^3 (均匀)")
        else:
            print(f"  内热源: Q(x,y,t) (非均匀/时变)")
        print(f"  边界条件:")
        for side, (btype, bval) in self.bc.items():
            if btype == 'dirichlet':
                if isinstance(bval, (int, float)):
                    print(f"    {side}: Dirichlet, T = {bval}  deg C")
                else:
                    print(f"    {side}: Dirichlet, T = f(coord, t)")
            elif btype == 'neumann':
                print(f"    {side}: Neumann, dT/dn = 0 (绝热)")
        print("=" * 60)

    # =========================================================================
    # 数值求解
    # =========================================================================

    def run(self):
        """执行 FTCS 时间推进"""
        print("\n" + "=" * 60)
        print("  开始数值求解...")
        print("=" * 60)

        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        dt = self.dt

        # 网格坐标
        x = np.linspace(0, self.Lx, nx)
        y = np.linspace(0, self.Ly, ny)
        X, Y = np.meshgrid(x, y)
        self.X, self.Y = X, Y

        # 热扩散率场
        if self.a_is_const:
            a_field = np.full((ny, nx), self.a_const)
        else:
            a_field = evaluate_on_grid(self.a_func, X, Y)

        # 初始温度场
        if self.T0_is_const:
            T = np.full((ny, nx), self.T0_const)
        else:
            T = evaluate_on_grid(self.T0_func, X, Y)

        # 应用初始边界条件
        T = self._apply_bc(T, t=0.0)

        # Fo 场 (仅内部节点实际使用)
        Fo_x = a_field * dt / dx**2
        Fo_y = a_field * dt / dy**2

        print(f"  Fo_x 范围: [{Fo_x.min():.6f}, {Fo_x.max():.6f}]")
        print(f"  Fo_y 范围: [{Fo_y.min():.6f}, {Fo_y.max():.6f}]")
        print(f"  max(Fo_x + Fo_y) = {(Fo_x + Fo_y).max():.6f}")

        # 监测点
        probe_coords = [
            (nx//2, ny//2, "中心"),
            (nx//4, ny//2, "左中"),
            (3*nx//4, ny//2, "右中"),
            (nx//2, ny//4, "中下"),
            (2, 2, "角部"),
        ]
        probe_indices = [(j, i) for i, j, _ in probe_coords]  # (row, col)
        probe_names = [name for _, _, name in probe_coords]
        history = {name: [] for name in probe_names}
        t_history = []

        # 输出步数
        save_steps = {}
        for tt in self.t_targets:
            step_n = int(tt / dt)
            save_steps[step_n] = tt
        saved_fields = {}

        # FTCS 系数 (仅内部节点)
        # T[i,j] 在数组中为 T[j,i] (行=j=y, 列=i=x)

        # 预计算通量系数以加速
        # d^2T/dx^2 在内部节点: (T[j,i+1] - 2T[j,i] + T[j,i-1]) / dx^2
        # d^2T/dy^2 在内部节点: (T[j+1,i] - 2T[j,i] + T[j-1,i]) / dy^2

        print(f"  开始时间推进 ({self.n_steps:,} 步)...")
        import time as time_module
        t_start = time_module.time()
        report_interval = max(1, self.n_steps // 20)

        for step in range(self.n_steps + 1):
            t = step * dt

            # 记录
            record_interval = max(1, self.n_steps // 500)
            if step % record_interval == 0:
                t_history.append(t)
                for (j, i), name in zip(probe_indices, probe_names):
                    history[name].append(T[j, i])

            # 保存
            if step in save_steps:
                tt = save_steps[step]
                saved_fields[tt] = T.copy()
                print(f"  [OK] t = {tt:.0f} s ({tt/60:.1f} min): "
                      f"T_center = {T[ny//2, nx//2]:.2f}  deg C", flush=True)

            # 进度
            if step % report_interval == 0 and step > 0:
                elapsed = time_module.time() - t_start
                progress = step / self.n_steps * 100
                eta = elapsed / step * (self.n_steps - step) if step > 0 else 0
                print(f"  Progress: {progress:.0f}% | "
                      f"Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s | "
                      f"T_center = {T[ny//2, nx//2]:.1f}  deg C", flush=True)

            if step == self.n_steps:
                break

            # ---- FTCS 向量化更新 (含内热源) ----
            T_new = T.copy()

            # 内部节点: 向量化
            # d^2T/dx^2 (interior j,i):
            d2T_dx2 = (T[1:-1, 2:] - 2.0 * T[1:-1, 1:-1] + T[1:-1, :-2]) / dx**2
            # d^2T/dy^2 (interior j,i):
            d2T_dy2 = (T[2:, 1:-1] - 2.0 * T[1:-1, 1:-1] + T[:-2, 1:-1]) / dy**2

            # 扩散项
            T_new[1:-1, 1:-1] = (T[1:-1, 1:-1]
                                  + a_field[1:-1, 1:-1] * dt * d2T_dx2
                                  + a_field[1:-1, 1:-1] * dt * d2T_dy2)

            # 内热源项: + Q(x,y,t) * dt / (rho * Cp)
            if not (self.Q_is_const and self.Q_const == 0):
                if self.Q_is_const:
                    Q_field = self.Q_const
                    rho_cp = self.rho * self.Cp_mat if self.use_material else 1.0
                    # 如果用户没设材料物性但加了热源，用默认纯铁
                    if not self.use_material:
                        rho_cp = 7.87 * 0.45
                    T_new[1:-1, 1:-1] += Q_field * dt / rho_cp
                else:
                    Q_field = evaluate_on_grid_3d(self.Q_func, self.X, self.Y, t + dt)
                    rho_cp = self.rho * self.Cp_mat if self.use_material else 7.87 * 0.45
                    T_new[1:-1, 1:-1] += Q_field[1:-1, 1:-1] * dt / rho_cp

            # 边界条件
            T_new = self._apply_bc(T_new, t=t + dt)

            T = T_new

        elapsed = time_module.time() - t_start
        print(f"\n  求解完成! 耗时: {elapsed:.1f} s")

        # 保存结果
        self.T = T
        self.saved_fields = saved_fields
        self.history = history
        self.t_history = t_history
        self.a_field = a_field
        self.Fo_x = Fo_x
        self.Fo_y = Fo_y
        self.x = x
        self.y = y

    def _apply_bc(self, T, t=0.0):
        """应用边界条件 (角点取相邻两边 Dirichlet 值的平均)"""
        nx, ny = self.nx, self.ny
        x = np.linspace(0, self.Lx, nx)
        y = np.linspace(0, self.Ly, ny)

        # 先收集各边 Dirichlet 值 (整条边)
        bc_values = {}  # side -> 1D array of boundary values
        for side, (btype, bval) in self.bc.items():
            if btype == 'dirichlet':
                if isinstance(bval, (int, float)):
                    bc_values[side] = np.full(
                        ny if side in ('left', 'right') else nx, float(bval))
                else:
                    coord = y if side in ('left', 'right') else x
                    bc_values[side] = np.asarray(
                        evaluate_boundary(bval, coord, t), dtype=np.float64)

        # 施加非角点
        if 'left' in bc_values:
            T[1:-1, 0] = bc_values['left'][1:-1]
        if 'right' in bc_values:
            T[1:-1, -1] = bc_values['right'][1:-1]
        if 'bottom' in bc_values:
            T[0, 1:-1] = bc_values['bottom'][1:-1]
        if 'top' in bc_values:
            T[-1, 1:-1] = bc_values['top'][1:-1]

        # 角点: 取相邻两边 Dirichlet 值的平均; 若一边为 Neumann 则取另一边值
        corners = {
            (0, 0):      ('left', 'bottom'),
            (0, ny-1):   ('left', 'top'),
            (nx-1, 0):   ('right', 'bottom'),
            (nx-1, ny-1): ('right', 'top'),
        }
        for (ci, cj), (s1, s2) in corners.items():
            v1 = bc_values.get(s1)
            v2 = bc_values.get(s2)
            if v1 is not None and v2 is not None:
                # 两边都是 Dirichlet → 取平均
                idx1 = cj if s1 in ('left', 'right') else ci
                idx2 = cj if s2 in ('left', 'right') else ci
                T[cj, ci] = 0.5 * (v1[idx1] + v2[idx2])
            elif v1 is not None:
                idx1 = cj if s1 in ('left', 'right') else ci
                T[cj, ci] = v1[idx1]
            elif v2 is not None:
                idx2 = cj if s2 in ('left', 'right') else ci
                T[cj, ci] = v2[idx2]
            # 两边都 Neumann → 用相邻内部点 (已在 Neumann 处理中)

        # Neumann 边界 (绝热): dT/dn = 0
        for side, (btype, _) in self.bc.items():
            if btype == 'neumann':
                if side == 'left':
                    T[:, 0] = T[:, 1]
                elif side == 'right':
                    T[:, -1] = T[:, -2]
                elif side == 'bottom':
                    T[0, :] = T[1, :]
                elif side == 'top':
                    T[-1, :] = T[-2, :]

        return T

    # =========================================================================
    # 可视化
    # =========================================================================

    def plot(self):
        """生成所有结果图表"""
        if self.saved_fields is None or len(self.saved_fields) == 0:
            print("  [!] 没有保存的温度场数据, 请先运行 run()")
            return

        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        X, Y = self.X, self.Y
        x, y = self.x, self.y
        nx, ny = self.nx, self.ny
        t_targets = sorted(self.saved_fields.keys())
        times_min = [tt / 60 for tt in t_targets]
        times_label = [f'{tm:.0f} min' if tm >= 1 else f'{tt:.0f} s'
                       for tt, tm in zip(t_targets, times_min)]

        # 获取温度范围 (处理恒温退化情况)
        all_T = np.concatenate([f.ravel() for f in self.saved_fields.values()])
        T_min, T_max = all_T.min(), all_T.max()
        if T_max - T_min < 1e-10:
            T_max = T_min + 1.0  # 恒温时人工扩展范围，避免 contourf 报错

        prefix = self.output_prefix

        # ---- 图0: 热扩散率分布 (若非均匀) ----
        if not self.a_is_const:
            fig0, ax0 = plt.subplots(figsize=(8, 6))
            im = ax0.contourf(X, Y, self.a_field, levels=20, cmap='viridis')
            ax0.set_xlabel('x [cm]')
            ax0.set_ylabel('y [cm]')
            ax0.set_title('热扩散率 a(x,y) 分布 [cm^2/s]')
            ax0.set_aspect('equal')
            plt.colorbar(im, ax=ax0)
            plt.tight_layout()
            plt.savefig(f'{prefix}_diffusivity.png', dpi=150, bbox_inches='tight')
            print(f"  已保存: {prefix}_diffusivity.png")

        # ---- 图0b: Fo 分布 ----
        fig0b, (ax0b1, ax0b2) = plt.subplots(1, 2, figsize=(14, 5))
        im1 = ax0b1.contourf(X, Y, self.Fo_x, levels=20, cmap='YlOrRd')
        ax0b1.set_xlabel('x [cm]'); ax0b1.set_ylabel('y [cm]')
        ax0b1.set_title('Fo_x = a*dt/dx^2')
        ax0b1.set_aspect('equal')
        plt.colorbar(im1, ax=ax0b1)
        im2 = ax0b2.contourf(X, Y, self.Fo_y, levels=20, cmap='YlOrRd')
        ax0b2.set_xlabel('x [cm]'); ax0b2.set_ylabel('y [cm]')
        ax0b2.set_title('Fo_y = a*dt/dy^2')
        ax0b2.set_aspect('equal')
        plt.colorbar(im2, ax=ax0b2)
        fig0b.suptitle('Fourier 数分布', fontweight='normal')
        plt.tight_layout()
        plt.savefig(f'{prefix}_fourier_numbers.png', dpi=150, bbox_inches='tight')
        print(f"  已保存: {prefix}_fourier_numbers.png")

        # ---- 图1: 温度等值线 ----
        n_times = len(t_targets)
        n_cols = min(3, n_times)
        n_rows = int(np.ceil(n_times / n_cols))
        fig1, axes1 = plt.subplots(n_rows, n_cols,
                                    figsize=(6*n_cols, 5*n_rows),
                                    squeeze=False)
        levels = np.linspace(T_min, T_max, 25)

        for idx, tt in enumerate(t_targets):
            ax = axes1[idx // n_cols][idx % n_cols]
            T_plot = self.saved_fields[tt]
            contour = ax.contourf(X, Y, T_plot, levels=levels, cmap='hot_r',
                                   extend='both')
            ax.contour(X, Y, T_plot, levels=contour.levels[::3],
                       colors='black', linewidths=0.4)
            ax.set_xlabel('x [cm]')
            ax.set_ylabel('y [cm]')
            ax.set_title(f't = {times_label[idx]}')
            ax.set_xlim(0, self.Lx)
            ax.set_ylim(0, self.Ly)
            ax.set_aspect('equal')
            plt.colorbar(contour, ax=ax, label='T [ deg C]')

        # 隐藏多余的子图
        for idx in range(n_times, n_rows * n_cols):
            axes1[idx // n_cols][idx % n_cols].set_visible(False)

        fig1.suptitle('Temperature Field Evolution', fontsize=14, fontweight='normal')
        plt.tight_layout()
        plt.savefig(f'{prefix}_temperature_contours.png', dpi=150, bbox_inches='tight')
        print(f"  已保存: {prefix}_temperature_contours.png")

        # ---- 图2: 冷却曲线 ----
        fig2, ax2 = plt.subplots(figsize=(12, 7))
        for name, temps in self.history.items():
            ax2.plot([t/60 for t in self.t_history], temps,
                     linewidth=1.5, label=name)
        ax2.set_xlabel('Time [min]', fontsize=12)
        ax2.set_ylabel('Temperature [ deg C]', fontsize=12)
        ax2.set_title('Cooling Curves at Monitoring Points', fontweight='normal')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{prefix}_cooling_curves.png', dpi=150, bbox_inches='tight')
        print(f"  已保存: {prefix}_cooling_curves.png")

        # ---- 图3: 中心线分布 ----
        fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 5))
        j_mid = ny // 2
        i_mid = nx // 2
        colors = plt.cm.viridis(np.linspace(0, 1, n_times))
        for idx, tt in enumerate(t_targets):
            ax3a.plot(x, self.saved_fields[tt][j_mid, :],
                      color=colors[idx], linewidth=1.5, label=times_label[idx])
            ax3b.plot(y, self.saved_fields[tt][:, i_mid],
                      color=colors[idx], linewidth=1.5, label=times_label[idx])
        ax3a.set_xlabel('x [cm]'); ax3a.set_ylabel('T [ deg C]')
        ax3a.set_title(f'y = {y[j_mid]:.1f} cm centerline')
        ax3a.legend(fontsize=8); ax3a.grid(True, alpha=0.3)
        ax3b.set_xlabel('y [cm]'); ax3b.set_ylabel('T [ deg C]')
        ax3b.set_title(f'x = {x[i_mid]:.1f} cm centerline')
        ax3b.legend(fontsize=8); ax3b.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{prefix}_centerline_temperature.png', dpi=150, bbox_inches='tight')
        print(f"  已保存: {prefix}_centerline_temperature.png")

        # ---- 图4: 3D 表面图 (最多4个时刻) ----
        plot_3d = t_targets[:4]
        if len(plot_3d) > 0:
            fig4 = plt.figure(figsize=(14, 10))
            for idx, tt in enumerate(plot_3d):
                ax = fig4.add_subplot(2, 2, idx + 1, projection='3d')
                T_plot = self.saved_fields[tt]
                surf = ax.plot_surface(X, Y, T_plot, cmap='hot_r',
                                       linewidth=0, antialiased=True, alpha=0.9)
                ax.set_xlabel('x [cm]'); ax.set_ylabel('y [cm]')
                ax.set_zlabel('T [ deg C]')
                ax.set_title(f't = {times_label[idx]}')
                ax.set_zlim(T_min, T_max)
                fig4.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='T [ deg C]')
            fig4.suptitle('Temperature Field — 3D View', fontweight='normal')
            plt.tight_layout()
            plt.savefig(f'{prefix}_3d_surface.png', dpi=150, bbox_inches='tight')
            print(f"  已保存: {prefix}_3d_surface.png")

        # ---- 数值结果 ----
        print("\n" + "=" * 70)
        print("  Temperature at Monitoring Points [ deg C]")
        print("=" * 70)

        probe_indices = [(ny//2, nx//2), (ny//2, nx//4),
                         (ny//2, 3*nx//4), (ny//4, nx//2), (2, 2)]
        probe_names = ["center", "left-mid", "right-mid", "bottom-mid", "corner"]

        header = f"{'Point':<16}"
        for tt, tlab in zip(t_targets, times_label):
            header += f"{tlab:>12}"
        print(header)
        print("-" * 70)
        for (j, i), name in zip(probe_indices, probe_names):
            row = f"{name:<16}"
            for tt in t_targets:
                row += f"{self.saved_fields[tt][j, i]:12.2f}"
            print(row)

        print(f"\n  Center point temperature summary:")
        for tt, tlab in zip(t_targets, times_label):
            print(f"    t = {tlab}: T_center = {self.saved_fields[tt][ny//2, nx//2]:.2f}  deg C")

        print("\n  可视化完成!")


# =============================================================================
# 主程序入口
# =============================================================================

# =============================================================================
# 一维合金凝固求解器 (实验4.3.2)
# =============================================================================

class InteractiveSolidification:
    """交互式一维合金凝固数值模拟"""

    def __init__(self):
        # 几何
        self.x1 = 6.0       # 铸件半厚 [cm]
        self.x2 = 8.5       # 砂型厚度 [cm]

        # 网格
        self.dx = 0.5       # 空间步长 [cm]
        self.nx = None
        self.n_cast = None

        # 温度
        self.T_pour = 700.0     # 浇注温度 [°C]
        self.T_mold_init = 10.0 # 砂型初始温度 [°C]
        self.T_boundary = 10.0  # 外边界温度 [°C]

        # 凝固参数 (纯Al)
        self.Ts = 660.0         # 熔点 [°C]
        self.L_latent = 398.0   # 潜热 [J/g]

        # 材料物性: Al液态 / Al固态 / 砂型
        self.rho_l = 2.38;  self.Cp_l = 1.09;  self.k_l = 10.0
        self.rho_s = 2.702; self.Cp_s = 1.17;  self.k_s = 2.28
        self.rho_m = 1.55;  self.Cp_m = 0.8987; self.k_m = 0.00627

        # 时间
        self.dt = None
        self.safety = 0.7
        self.t_total = 180.0 * 60.0  # 总模拟时间 [s]
        self.t_targets = [2, 5, 10, 20, 30, 45, 60, 90, 120, 150, 180]  # min

        # 输出
        self.output_prefix = 'solidification'

    # =====================================================================
    # 交互输入
    # =====================================================================

    def interactive_input(self):
        print("\n" + "=" * 60)
        print("  一维合金凝固过程数值模拟")
        print("  控制方程: rho*Cp*dT/dt = d/dx(k*dT/dx) + 潜热(温度回升法)")
        print("=" * 60)
        self._input_geometry()
        self._input_grid()
        self._input_material()
        self._input_temperature()
        self._input_time()
        self._input_output()
        self._summary()

    def _input_geometry(self):
        print("\n--- 1. 几何尺寸 ---")
        s = input(f"  铸件半厚 x1 [cm] (默认 {self.x1}): ").strip()
        if s: self.x1 = float(s)
        s = input(f"  砂型厚度 x2 [cm] (默认 {self.x2}): ").strip()
        if s: self.x2 = float(s)

    def _input_grid(self):
        print("\n--- 2. 网格 ---")
        s = input(f"  空间步长 dx [cm] (默认 {self.dx}): ").strip()
        if s: self.dx = float(s)
        L_total = self.x1 + self.x2
        self.nx = int(L_total / self.dx) + 1
        self.n_cast = int(self.x1 / self.dx) + 1
        x1_actual = (self.n_cast - 1) * self.dx
        x2_actual = (self.nx - self.n_cast) * self.dx
        print(f"  -> 节点: 总计 {self.nx}, 铸件 {self.n_cast}, 砂型 {self.nx - self.n_cast}")
        print(f"  -> 实际 x1={x1_actual:.2f}, x2={x2_actual:.2f}")

    def _input_material(self):
        print("\n--- 3. 材料物性 ---")
        print("  当前默认: 纯Al铸件 + 水玻璃砂型")
        yn = input("  使用默认物性? [Y/n]: ").strip().lower()
        if yn not in ('n', 'no'):
            return
        print("  Al 液态:")
        s = input(f"    rho [g/cm3] ({self.rho_l}): ").strip()
        if s: self.rho_l = float(s)
        s = input(f"    Cp [J/(g.K)] ({self.Cp_l}): ").strip()
        if s: self.Cp_l = float(s)
        s = input(f"    k [W/(cm.K)] ({self.k_l}): ").strip()
        if s: self.k_l = float(s)
        print("  Al 固态:")
        s = input(f"    rho ({self.rho_s}): ").strip()
        if s: self.rho_s = float(s)
        s = input(f"    Cp ({self.Cp_s}): ").strip()
        if s: self.Cp_s = float(s)
        s = input(f"    k ({self.k_s}): ").strip()
        if s: self.k_s = float(s)
        print("  砂型:")
        s = input(f"    rho ({self.rho_m}): ").strip()
        if s: self.rho_m = float(s)
        s = input(f"    Cp ({self.Cp_m}): ").strip()
        if s: self.Cp_m = float(s)
        s = input(f"    k ({self.k_m}): ").strip()
        if s: self.k_m = float(s)

    def _input_temperature(self):
        print("\n--- 4. 温度参数 ---")
        s = input(f"  浇注温度 [°C] (默认 {self.T_pour}): ").strip()
        if s: self.T_pour = float(s)
        s = input(f"  砂型初始温度 [°C] (默认 {self.T_mold_init}): ").strip()
        if s: self.T_mold_init = float(s)
        s = input(f"  外边界温度 [°C] (默认 {self.T_boundary}): ").strip()
        if s: self.T_boundary = float(s)
        s = input(f"  熔点 Ts [°C] (默认 {self.Ts}): ").strip()
        if s: self.Ts = float(s)
        s = input(f"  潜热 L [J/g] (默认 {self.L_latent}): ").strip()
        if s: self.L_latent = float(s)

    def _input_time(self):
        print("\n--- 5. 时间参数 ---")
        # 稳定性
        dt_max_l = self.rho_l * self.Cp_l * self.dx**2 / (2.0 * self.k_l)
        dt_max_s = self.rho_s * self.Cp_s * self.dx**2 / (2.0 * self.k_s)
        dt_max_m = self.rho_m * self.Cp_m * self.dx**2 / (2.0 * self.k_m)
        dt_crit = min(dt_max_l, dt_max_s, dt_max_m)
        print(f"  稳定性 dt_max: 液态Al={dt_max_l:.4f}s, 固态Al={dt_max_s:.4f}s, 砂型={dt_max_m:.2f}s")
        print(f"  临界值: {dt_crit:.6f} s (受限于液态Al)")

        s = input(f"  安全系数 (默认 {self.safety}): ").strip()
        if s: self.safety = float(s)
        self.dt = self.safety * dt_crit
        print(f"  -> dt = {self.dt:.6f} s")

        s = input(f"  总模拟时间 [min] (默认 {self.t_total/60:.0f}): ").strip()
        if s: self.t_total = float(s) * 60.0
        self.n_steps = int(self.t_total / self.dt)
        print(f"  -> 总步数: {self.n_steps:,}")

    def _input_output(self):
        print("\n--- 6. 输出设置 ---")
        s = input("  输出时刻 [min] (逗号分隔, 默认 2,5,10,20,30,45,60,90,120,150,180): ").strip()
        if s:
            self.t_targets = [float(x.strip()) for x in s.split(',')]
        s = input(f"  输出文件前缀 (默认 {self.output_prefix}): ").strip()
        if s: self.output_prefix = s

    def _summary(self):
        print("\n" + "=" * 60)
        print("  参数汇总")
        print("=" * 60)
        print(f"  几何: 铸件半厚={self.x1}cm, 砂型={self.x2}cm")
        print(f"  网格: {self.nx} 节点, dx={self.dx:.3f}cm")
        print(f"  dt={self.dt:.6f}s, 总步数={self.n_steps:,}, 模拟{self.t_total/60:.0f}min")
        print(f"  浇注={self.T_pour}°C, 砂型={self.T_mold_init}°C, 边界={self.T_boundary}°C")
        print(f"  熔点={self.Ts}°C, 潜热={self.L_latent}J/g")
        dT_star = self.L_latent / self.Cp_s
        print(f"  等效温度回升量 dT* = L/Cp_s = {dT_star:.1f}°C")
        print("=" * 60)

    # =====================================================================
    # 数值求解
    # =====================================================================

    def run(self):
        print("\n" + "=" * 60)
        print("  开始数值求解...")
        print("=" * 60)

        L_total = self.x1 + self.x2
        self.nx = int(L_total / self.dx) + 1
        self.n_cast = int(self.x1 / self.dx) + 1
        nx, n_cast = self.nx, self.n_cast
        dx, dt = self.dx, self.dt

        x = np.linspace(0, (nx - 1) * dx, nx)

        # 材料标识
        material = np.zeros(nx, dtype=np.int32)
        material[n_cast:] = 1

        rho_arr = np.where(material == 0, self.rho_l, self.rho_m)
        Cp_arr = np.where(material == 0, self.Cp_l, self.Cp_m)
        k_arr = np.where(material == 0, self.k_l, self.k_m)

        T = np.where(material == 0, self.T_pour, self.T_mold_init)
        T[-1] = self.T_boundary

        dT_star = self.L_latent / self.Cp_s
        delta_T_acc = np.zeros(nx)
        is_solidified = np.zeros(nx, dtype=bool)

        # 保存
        save_times_sec = [t * 60 for t in self.t_targets]
        save_steps = {int(st / dt): st for st in save_times_sec}
        saved_profiles = {}

        # 监测点
        probe_x = [0.0, self.x1 * 0.25, self.x1 * 0.5,
                    self.x1 * 0.75, self.x1 - 0.1,
                    self.x1 + 1.0, self.x1 + 3.0, self.x1 + 6.0]
        probe_idx = [min(nx - 1, max(0, int(px / dx))) for px in probe_x]
        probe_names = ["center", "cast 1/4", "cast 1/2",
                       "cast 3/4", "cast interface",
                       "mold near", "mold mid", "mold far"]
        history = {n: [] for n in probe_names}
        t_history = []
        solid_frac_hist = []
        t_frac_hist = []

        self.n_steps = int(self.t_total / dt)
        inv_dx2 = 1.0 / dx**2
        thermal_factor = dt * inv_dx2
        cast_slice = slice(0, n_cast)

        import time as time_module
        t_start = time_module.time()
        report_interval = max(1, self.n_steps // 20)
        record_interval = max(1, self.n_steps // 500)

        print(f"  dT* = {dT_star:.1f}°C, 总步数: {self.n_steps:,}")

        for step in range(self.n_steps + 1):
            t = step * dt

            if step % record_interval == 0:
                t_history.append(t)
                for idx, name in zip(probe_idx, probe_names):
                    history[name].append(T[idx])
                Tc = T[cast_slice]
                sc = is_solidified[cast_slice]
                liquid_frac = np.mean((~sc) & (Tc > self.Ts))
                solid_frac = np.mean(sc)
                t_frac_hist.append(t)
                solid_frac_hist.append({'liquid': liquid_frac,
                                        'solidifying': 1 - liquid_frac - solid_frac,
                                        'solid': solid_frac})

            if step in save_steps:
                st = save_steps[step]
                saved_profiles[st] = T.copy()
                sf = solid_frac_hist[-1] if solid_frac_hist else {}
                print(f"  [OK] t={st/60:.0f}min: T_center={T[0]:.1f}C, "
                      f"solid={sf.get('solid',0)*100:.1f}%", flush=True)

            if step % report_interval == 0 and step > 0:
                elapsed = time_module.time() - t_start
                pct = step / self.n_steps * 100
                eta = elapsed / step * (self.n_steps - step) if step > 0 else 0
                print(f"  Progress: {pct:.0f}% | ETA: {eta:.0f}s | T_center={T[0]:.1f}C",
                      flush=True)

            if step == self.n_steps:
                break

            # FTCS + 潜热
            k_right = 2.0 * k_arr[:-1] * k_arr[1:] / (k_arr[:-1] + k_arr[1:])
            T_new = T.copy()
            flux_r = k_right[1:] * (T[2:] - T[1:-1])
            flux_l = k_right[:-1] * (T[1:-1] - T[:-2])
            T_new[1:-1] = T[1:-1] + thermal_factor / (rho_arr[1:-1] * Cp_arr[1:-1]) * (flux_r - flux_l)
            T_new[0] = T[0] + 2.0 * thermal_factor / (rho_arr[0] * Cp_arr[0]) * k_right[0] * (T[1] - T[0])
            T_new[-1] = self.T_boundary

            # 温度回升法
            T_oc = T[cast_slice]; T_nc = T_new[cast_slice]
            dT_ac = delta_T_acc[cast_slice]; is_sc = is_solidified[cast_slice]
            active = ~is_sc

            started = active & (T_oc > self.Ts) & (T_nc < self.Ts)
            drops_started = self.Ts - T_nc[started]
            dT_ac[started] += drops_started
            T_nc[started] = self.Ts

            solidifying = active & (T_oc <= self.Ts) & (dT_ac < dT_star)
            still = solidifying & (T_nc < self.Ts)
            drops_still = self.Ts - T_nc[still]
            dT_ac[still] += drops_still
            T_nc[still] = self.Ts

            # 记录最小单步补偿量（用于凝固前沿判定）
            all_drops = np.concatenate([drops_started, drops_still])
            min_drop = all_drops.min() if len(all_drops) > 0 else 0.0
            if not hasattr(self, '_min_comp'):
                self._min_comp = min_drop if min_drop > 0 else 1.0
            elif min_drop > 0 and min_drop < self._min_comp:
                self._min_comp = min_drop

            done = active & (dT_ac >= dT_star)
            excess = dT_ac[done] - dT_star
            T_nc[done] = self.Ts - excess
            dT_ac[done] = dT_star
            is_sc[done] = True

            T_new[cast_slice] = T_nc
            delta_T_acc[cast_slice] = dT_ac
            is_solidified[cast_slice] = is_sc

            switch = is_solidified[cast_slice] & (k_arr[cast_slice] == self.k_l)
            k_arr[cast_slice][switch] = self.k_s
            rho_arr[cast_slice][switch] = self.rho_s
            Cp_arr[cast_slice][switch] = self.Cp_s

            T = T_new

        elapsed = time_module.time() - t_start
        print(f"\n  求解完成! 耗时: {elapsed:.1f}s")

        fully_solid = np.all(is_solidified[:n_cast])
        print(f"  完全凝固: {fully_solid}")
        if fully_solid:
            for tv, sf in zip(t_frac_hist, solid_frac_hist):
                if sf['solid'] >= 0.999:
                    print(f"  完全凝固时间: {tv:.0f}s = {tv/60:.1f}min")
                    break

        self.x = x
        self.saved_profiles = saved_profiles
        self.history = history
        self.t_history = t_history
        self.solid_frac_hist = solid_frac_hist
        self.t_frac_hist = t_frac_hist
        self.n_cast = n_cast
        self.is_solidified_final = is_solidified.copy()
        self.delta_T_acc_final = delta_T_acc.copy()
        self.T_final = T

    # =====================================================================
    # 可视化
    # =====================================================================

    def plot(self):
        if not self.saved_profiles:
            print("  [!] 无数据, 请先 run()")
            return

        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        x = self.x
        n_cast = self.n_cast
        x1_actual = (n_cast - 1) * self.dx
        L_actual = (self.nx - 1) * self.dx
        save_times_min = sorted([st / 60 for st in self.saved_profiles.keys()])
        prefix = self.output_prefix

        # 图1: 全区域温度分布
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, len(save_times_min)))
        for idx, st_min in enumerate(save_times_min):
            st_sec = st_min * 60
            if st_sec in self.saved_profiles:
                ax1.plot(x, self.saved_profiles[st_sec], color=colors[idx],
                         linewidth=1.5, label=f't={st_min:.0f}min')
        ax1.axvline(x=x1_actual, color='red', linestyle='--', linewidth=1.5,
                    label=f'Interface (x={x1_actual:.1f}cm)')
        ax1.axhline(y=self.Ts, color='orange', linestyle=':', linewidth=1.5,
                    label=f'Ts={self.Ts}C')
        ax1.set_xlabel('x [cm]'); ax1.set_ylabel('T [C]')
        ax1.set_title('1D Solidification - Temperature Profiles (full domain)')
        ax1.legend(fontsize=7); ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, L_actual)
        plt.tight_layout()
        plt.savefig(f'{prefix}_temperature_profiles.png', dpi=150, bbox_inches='tight')
        print(f"  Saved: {prefix}_temperature_profiles.png")

        # 图1b: 仅铸件区域 (放大)
        fig1b, ax1b = plt.subplots(figsize=(10, 6))
        for idx, st_min in enumerate(save_times_min):
            st_sec = st_min * 60
            if st_sec in self.saved_profiles:
                Tc = self.saved_profiles[st_sec][:n_cast]
                ax1b.plot(x[:n_cast], Tc, color=colors[idx],
                          linewidth=2.0, marker='.', markersize=4,
                          label=f't={st_min:.0f}min')
        ax1b.axhline(y=self.Ts, color='orange', linestyle=':', linewidth=1.5,
                     label=f'Ts={self.Ts}C')
        # 标注液态/固态分界
        ax1b.axhline(y=self.T_pour, color='blue', linestyle='--', linewidth=1.0,
                     alpha=0.5, label=f'Pour T={self.T_pour}C')
        ax1b.set_xlabel('x [cm] (从中心到界面)'); ax1b.set_ylabel('T [C]')
        ax1b.set_title('Casting Region Only - Temperature Detail')
        ax1b.legend(fontsize=7); ax1b.grid(True, alpha=0.3)
        ax1b.set_xlim(0, x1_actual)
        # Y轴自动缩放到铸件温度范围
        T_cast_all = np.concatenate(
            [self.saved_profiles[st][:n_cast].ravel()
             for st in self.saved_profiles])
        T_c_min, T_c_max = T_cast_all.min(), T_cast_all.max()
        margin = max(5.0, (T_c_max - T_c_min) * 0.1)
        ax1b.set_ylim(T_c_min - margin, T_c_max + margin)
        plt.tight_layout()
        plt.savefig(f'{prefix}_casting_detail.png', dpi=150, bbox_inches='tight')
        print(f"  Saved: {prefix}_casting_detail.png")

        # 图2: 冷却曲线
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        cast_names = [n for n in self.history.keys() if 'cast' in n or 'center' in n]
        for name in cast_names:
            ax2.plot([t/60 for t in self.t_history], self.history[name],
                     linewidth=1.5, label=name)
        ax2.axhline(y=self.Ts, color='orange', linestyle=':', label=f'Ts={self.Ts}C')
        ax2.set_xlabel('Time [min]'); ax2.set_ylabel('T [C]')
        ax2.set_title('Casting Cooling Curves')
        ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{prefix}_cooling_casting.png', dpi=150)
        print(f"  Saved: {prefix}_cooling_casting.png")

        # 图3: 砂型温度
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        mold_names = [n for n in self.history.keys() if 'mold' in n]
        for name in mold_names:
            ax3.plot([t/60 for t in self.t_history], self.history[name],
                     linewidth=1.5, label=name)
        ax3.set_xlabel('Time [min]'); ax3.set_ylabel('T [C]')
        ax3.set_title('Mold Temperature Evolution')
        ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{prefix}_cooling_mold.png', dpi=150)
        print(f"  Saved: {prefix}_cooling_mold.png")

        # 图4: 凝固分数
        fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(14, 5))
        t_min_hist = [t/60 for t in self.t_frac_hist]
        fl = [s['liquid'] for s in self.solid_frac_hist]
        fs = [s['solidifying'] for s in self.solid_frac_hist]
        fd = [s['solid'] for s in self.solid_frac_hist]
        ax4a.fill_between(t_min_hist, 0, fl, alpha=0.7, color='red', label='Liquid')
        ax4a.fill_between(t_min_hist, fl, [a+b for a,b in zip(fl, fs)],
                          alpha=0.7, color='orange', label='Mushy')
        ax4a.fill_between(t_min_hist, [a+b for a,b in zip(fl, fs)], 1.0,
                          alpha=0.7, color='blue', label='Solid')
        ax4a.set_xlabel('Time [min]'); ax4a.set_ylabel('Fraction')
        ax4a.set_title('Solidification Progress (stacked)')
        ax4a.legend(); ax4a.grid(True, alpha=0.3); ax4a.set_ylim(0, 1.05)
        ax4b.plot(t_min_hist, fl, 'r-', label='Liquid')
        ax4b.plot(t_min_hist, fs, 'orange', label='Mushy')
        ax4b.plot(t_min_hist, fd, 'b-', label='Solid')
        ax4b.set_xlabel('Time [min]'); ax4b.set_ylabel('Fraction')
        ax4b.set_title('Solidification Progress (lines)')
        ax4b.legend(); ax4b.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{prefix}_solid_fraction.png', dpi=150)
        print(f"  Saved: {prefix}_solid_fraction.png")

        # 图5: 凝固前沿 — 阈值=本模拟最小单次补偿量
        fig5, ax5 = plt.subplots(figsize=(10, 6))
        front_pos, front_time = [], []
        threshold = getattr(self, '_min_comp', 0.01)
        for st_min in save_times_min:
            st_sec = st_min * 60
            if st_sec in self.saved_profiles:
                Tc = self.saved_profiles[st_sec][:n_cast]
                for i in range(n_cast - 2, 0, -1):
                    if Tc[i] < self.Ts - threshold:
                        front_pos.append(x[i])
                        front_time.append(st_min)
                        break
                # 不再兜底 — 没检测到就是前沿尚未到达/已全部凝固
        if front_pos:
            ax5.plot(front_time, front_pos, 'o-', linewidth=2, markersize=8)
            ax5.set_xlabel('Time [min]'); ax5.set_ylabel('Front position [cm]')
            ax5.set_title(f'Solidification Front (T < Ts - {threshold:.4f}C)')
            ax5.grid(True, alpha=0.3); ax5.invert_yaxis()
            ax5.set_ylim(x1_actual + 0.5, -0.5)
        plt.tight_layout()
        plt.savefig(f'{prefix}_solid_front.png', dpi=150)
        print(f"  Saved: {prefix}_solid_front.png")

        # 数值输出
        print("\n" + "=" * 70)
        print("  Temperature Summary [C]")
        print("=" * 70)
        probe_names = list(self.history.keys())
        probe_idx_print = [0, max(0, n_cast//4), n_cast//2,
                           max(0, 3*n_cast//4), n_cast-1,
                           n_cast, n_cast + (self.nx-n_cast)//2, self.nx-1]
        header = f"{'Point':<16}"
        for st_min in save_times_min:
            header += f"t={st_min:.0f}min".rjust(10)
        print(header)
        print("-" * 70)
        for pn, pi in zip(probe_names[:8], probe_idx_print[:8]):
            row = f"{pn:<16}"
            for st_min in save_times_min:
                st_sec = st_min * 60
                if st_sec in self.saved_profiles:
                    row += f"{self.saved_profiles[st_sec][pi]:10.1f}"
            print(row)

        print("\n  Visualization done!")


def main():
    """主函数: 统一入口，选择模拟类型"""
    print("\n" + "=" * 60)
    print("  数值模拟实验4 — 统一求解器")
    print("=" * 60)
    print("  [1] 二维非稳态导热 (实验4.3.1)")
    print("  [2] 一维合金凝固   (实验4.3.2)")
    print("=" * 60)

    # 命令行参数或交互选择
    if len(sys.argv) > 1 and sys.argv[1] in ('--solid', '--solidification', '-s'):
        mode_2d = False
    elif len(sys.argv) > 1:
        mode_2d = True  # 其他参数交给 _run_2d 处理
    else:
        while True:
            c = input("  请选择 [1/2]: ").strip()
            if c == '1':
                mode_2d = True; break
            elif c == '2':
                mode_2d = False; break
            else:
                print("  [!] 请输入 1 或 2")

    if mode_2d:
        _run_2d()
    else:
        _run_1d()


# =============================================================================
# 二维导热入口
# =============================================================================

def _run_2d():
    """二维导热 — 原有逻辑"""
    solver = InteractiveHeatConduction()

    if len(sys.argv) > 1:
        mode = sys.argv[1]

        def _setup_grid(s):
            s.dx = s.Lx / (s.nx - 1)
            s.dy = s.Ly / (s.ny - 1)
            s.X, s.Y = np.meshgrid(
                np.linspace(0, s.Lx, s.nx),
                np.linspace(0, s.Ly, s.ny))

        if mode == '--demo1':
            print("\n  [Demo 1] Uniform plate cooling")
            _setup_grid(solver)
            solver.a_func, solver.a_is_const, solver.a_const = make_function("0.05")
            solver.a_max = 0.05
            solver.T0_func, solver.T0_is_const, solver.T0_const = make_function("500")
            solver.dt = 0.8 * 0.5 / (0.05 * (1/solver.dx**2 + 1/solver.dy**2))
            solver.t_total = max(solver.t_targets)
            solver.n_steps = int(solver.t_total / solver.dt)
            solver._summary()

        elif mode == '--demo2':
            print("\n  [Demo 2] Non-uniform T0 + adiabatic BC")
            solver.Lx = 10.0; solver.Ly = 10.0
            solver.nx = 51; solver.ny = 51
            _setup_grid(solver)
            solver.a_func, solver.a_is_const, solver.a_const = make_function("0.05")
            solver.a_max = 0.05
            solver.T0_func, solver.T0_is_const, _ = make_function(
                "where((x-5)**2+(y-5)**2 < 9, 500, 300)")
            solver.bc = {
                'left': ('neumann', 0.0), 'right': ('dirichlet', 100.0),
                'bottom': ('dirichlet', 100.0), 'top': ('neumann', 0.0),
            }
            solver.dt = 0.8 * 0.5 / (0.05 * (1/solver.dx**2 + 1/solver.dy**2))
            solver.t_targets = [60, 300, 600]
            solver.t_total = max(solver.t_targets)
            solver.n_steps = int(solver.t_total / solver.dt)
            solver.output_prefix = 'problem1_demo2'
            solver._summary()

        elif mode == '--demo3':
            print("\n  [Demo 3] Non-uniform diffusivity")
            solver.Lx = 8.0; solver.Ly = 8.0
            solver.nx = 41; solver.ny = 41
            _setup_grid(solver)
            solver.a_func, solver.a_is_const, _ = make_function(
                "0.03 + 0.04*exp(-((x-4)**2+(y-4)**2)/4)")
            solver.a_max = 0.07
            solver.T0_func, solver.T0_is_const, solver.T0_const = make_function("500")
            solver.bc = {
                'left': ('dirichlet', 100.0), 'right': ('dirichlet', 100.0),
                'bottom': ('dirichlet', 100.0), 'top': ('dirichlet', 100.0),
            }
            solver.dt = 0.7 * 0.5 / (solver.a_max * (1/solver.dx**2 + 1/solver.dy**2))
            solver.t_targets = [60, 300, 600]
            solver.t_total = max(solver.t_targets)
            solver.n_steps = int(solver.t_total / solver.dt)
            solver.output_prefix = 'problem1_demo3'
            solver._summary()

        elif mode == '--demo4':
            print("\n  [Demo 4] Welding simulation")
            solver.Lx = 10.0; solver.Ly = 6.0
            solver.nx = 61; solver.ny = 37
            _setup_grid(solver)
            solver.use_material = True
            solver.rho = 7.87; solver.Cp_mat = 0.45; solver.k_mat = 0.80
            solver.a_const = solver.k_mat / (solver.rho * solver.Cp_mat)
            a_str = str(solver.a_const)
            solver.a_func, solver.a_is_const, solver.a_const = make_function(a_str)
            solver.a_max = solver.a_const if solver.a_is_const else 0.3
            solver.T0_func, solver.T0_is_const, solver.T0_const = make_function("25")
            solver.bc = {
                'left': ('dirichlet', 25.0), 'right': ('dirichlet', 25.0),
                'bottom': ('dirichlet', 25.0), 'top': ('dirichlet', 25.0),
            }
            solver.Q_func, solver.Q_is_const, _ = make_function(
                "5000*exp(-((x-0.2*t)**2 + (y-3)**2)/(2*0.4**2))",
                ('x', 'y', 't'))
            solver.dt = 0.8 * 0.5 / (solver.a_max * (1/solver.dx**2 + 1/solver.dy**2))
            solver.t_targets = [5, 15, 25, 35, 45, 50]
            solver.t_total = max(solver.t_targets)
            solver.n_steps = int(solver.t_total / solver.dt)
            solver.output_prefix = 'problem1_demo4_welding'
            solver._summary()

        else:
            print(f"  Unknown mode: {mode}")
            print("  Available: --demo1, --demo2, --demo3, --demo4")
            print("  No argument = interactive mode")
            return
    else:
        solver.interactive_input()

    solver.run()
    solver.plot()
    try:
        plt.show()
    except AttributeError:
        pass
    print("\n  Done!")


# =============================================================================
# 一维凝固入口
# =============================================================================

def _run_1d():
    """一维凝固 — 默认交互输入，--solid --demo 跑预设"""
    solver = InteractiveSolidification()
    solver.nx = int((solver.x1 + solver.x2) / solver.dx) + 1
    solver.n_cast = int(solver.x1 / solver.dx) + 1

    if len(sys.argv) > 2 and sys.argv[2] == '--demo':
        print("\n  [Solidification Demo] Pure Al casting in sand mold")
        dt_crit = min(
            solver.rho_l * solver.Cp_l * solver.dx**2 / (2.0 * solver.k_l),
            solver.rho_s * solver.Cp_s * solver.dx**2 / (2.0 * solver.k_s),
            solver.rho_m * solver.Cp_m * solver.dx**2 / (2.0 * solver.k_m))
        solver.dt = solver.safety * dt_crit
        solver.n_steps = int(solver.t_total / solver.dt)
        solver._summary()
    else:
        solver.interactive_input()

    solver.run()
    solver.plot()
    try:
        plt.show()
    except AttributeError:
        pass
    print("\n  Done!")


if __name__ == '__main__':
    # 如果是 PyInstaller 打包的 exe，用非交互式后端避免弹窗报错
    if getattr(sys, 'frozen', False):
        import matplotlib as _mpl
        _mpl.use('Agg')
    main()
    # exe 运行时暂停，防止窗口闪退
    if getattr(sys, 'frozen', False):
        input("\nPress Enter to exit...")
