"""
================================================================================
  数值模拟实验4 — Streamlit Web版
  本地: streamlit run streamlit_app.py
  部署: Cloud Studio / Streamlit Cloud
================================================================================
"""
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time as time_module

from problem1_interactive import (
    InteractiveHeatConduction, InteractiveSolidification,
    make_function, evaluate_on_grid,
)

st.set_page_config(page_title="数值模拟实验4", page_icon="🔥", layout="wide")

# =============================================================================
# 侧边栏
# =============================================================================
st.sidebar.title("数值模拟实验4")
mode = st.sidebar.radio("选择模拟类型", ["二维导热 2D Heat", "一维凝固 1D Solid"])
st.sidebar.markdown("---")

# =============================================================================
# 初始化 session_state (防止 KeyError)
# =============================================================================
S2D = st.session_state  # 简写
DEFAULTS_2D = {
    "Lx":8.0,"Ly":8.0,"nx":41,"ny":41,"a_mode":"直接输入 Direct",
    "a_expr":"0.05","T0":"500","Q":"0","safety":0.8,"t_targets":"60, 300, 600",
    "rho":7.87,"Cp":0.45,"k":0.80,
    "bcL_t":"D (定温)","bcL_v":"100",
    "bcR_t":"D (定温)","bcR_v":"100",
    "bcB_t":"D (定温)","bcB_v":"100",
    "bcT_t":"D (定温)","bcT_v":"100",
}
for k, v in DEFAULTS_2D.items():
    if k not in S2D:
        S2D[k] = v

DEFAULTS_1D = {
    "x1":6.0,"x2":8.5,"dx":0.5,
    "l_r":2.38,"l_Cp":1.09,"l_k":10.0,
    "s_r":2.702,"s_Cp":1.17,"s_k":2.28,
    "m_r":1.55,"m_Cp":0.8987,"m_k":0.00627,
    "T_pour":700.0,"T_mold":10.0,"T_bound":10.0,"Ts":660.0,"L":398.0,
    "safety1d":0.7,"t_total":15,"t_targets1d":"2,5,10,15",
}
for k, v in DEFAULTS_1D.items():
    if k not in S2D:
        S2D[k] = v

# =============================================================================
# 预设加载函数
# =============================================================================
def apply_2d_preset(data):
    """将预设数据写入 session_state"""
    for k, v in data.items():
        S2D[k] = v

PRESETS_2D = {
    "Demo1 均匀板": dict(Lx=8.0,Ly=8.0,nx=41,ny=41,a_mode="直接输入 Direct",
        a_expr="0.05",T0="500",Q="0",safety=0.8,t_targets="60, 300, 600",
        bcL_t="D (定温)",bcL_v="100",bcR_t="D (定温)",bcR_v="100",
        bcB_t="D (定温)",bcB_v="100",bcT_t="D (定温)",bcT_v="100",
        rho=7.87,Cp=0.45,k=0.80),
    "Demo2 非均匀T0+绝热": dict(Lx=10.0,Ly=10.0,nx=51,ny=51,a_mode="直接输入 Direct",
        a_expr="0.05",T0="where((x-5)**2+(y-5)**2<9,500,300)",Q="0",
        safety=0.8,t_targets="60, 300, 600",
        bcL_t="N (绝热)",bcL_v="",bcR_t="D (定温)",bcR_v="100",
        bcB_t="D (定温)",bcB_v="100",bcT_t="N (绝热)",bcT_v="",
        rho=7.87,Cp=0.45,k=0.80),
    "Demo3 非均匀a": dict(Lx=8.0,Ly=8.0,nx=41,ny=41,a_mode="直接输入 Direct",
        a_expr="0.03+0.04*exp(-((x-4)**2+(y-4)**2)/4)",T0="500",Q="0",
        safety=0.7,t_targets="60, 300, 600",
        bcL_t="D (定温)",bcL_v="100",bcR_t="D (定温)",bcR_v="100",
        bcB_t="D (定温)",bcB_v="100",bcT_t="D (定温)",bcT_v="100",
        rho=7.87,Cp=0.45,k=0.80),
    "Demo4 焊接": dict(Lx=10.0,Ly=6.0,nx=61,ny=37,a_mode="物性计算 Material",
        a_expr="",T0="25",
        Q="5000*exp(-((x-0.2*t)**2+(y-3)**2)/(2*0.4**2))",
        safety=0.8,t_targets="5, 15, 25, 35, 45, 50",
        bcL_t="D (定温)",bcL_v="25",bcR_t="D (定温)",bcR_v="25",
        bcB_t="D (定温)",bcB_v="25",bcT_t="D (定温)",bcT_v="25",
        rho=7.87,Cp=0.45,k=0.80),
}

def apply_1d_preset():
    """1D 预设"""
    for k, v in DEFAULTS_1D.items():
        S2D[k] = v

# =============================================================================
# 二维导热
# =============================================================================
if mode.startswith("二维"):
    st.title("二维非稳态导热 — 2D Heat Conduction")
    st.caption("dT/dt = a*(d^2T/dx^2 + d^2T/dy^2) + Q/(rho*Cp)")

    # -- Demo 按钮行 --
    dc = st.columns(len(PRESETS_2D))
    for i, (name, preset) in enumerate(PRESETS_2D.items()):
        with dc[i]:
            if st.button(name, key=f"demo2d_{i}", use_container_width=True):
                apply_2d_preset(preset)
                st.rerun()

    # -- 参数 --
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        Lx = st.number_input("Lx [cm]", 1.0, 100.0, key="Lx")
    with c2:
        Ly = st.number_input("Ly [cm]", 1.0, 100.0, key="Ly")
    with c3:
        nx = st.number_input("nx", 5, 200, key="nx")
    with c4:
        ny = st.number_input("ny", 5, 200, key="ny")

    a_mode = st.radio("热扩散率输入方式",
                      ["直接输入 Direct", "物性计算 Material"],
                      horizontal=True, key="a_mode")

    if a_mode.startswith("物性"):
        c1, c2, c3 = st.columns(3)
        with c1: rho = st.number_input("rho [g/cm³]", 0.1, 50.0, key="rho")
        with c2: Cp_mat = st.number_input("Cp [J/(g·K)]", 0.01, 10.0, key="Cp")
        with c3: k_mat = st.number_input("k [W/(cm·K)]", 0.001, 10.0, key="k")
        a_expr = ""
    else:
        a_expr = st.text_input("a(x,y) [cm²/s] — 常数或表达式", key="a_expr")
        rho, Cp_mat, k_mat = 7.87, 0.45, 0.80

    T0_expr = st.text_input("初始温度 T0(x,y) [°C]", key="T0")
    Q_expr = st.text_input("内热源 Q(x,y,t) [W/cm³] (0=无)", key="Q")

    st.markdown("**边界条件 BC**")
    bc_cols = st.columns(4)
    bc = {}
    for idx, (side, label) in enumerate([
        ('left','左 Left'), ('right','右 Right'),
        ('bottom','下 Bottom'), ('top','上 Top')]):
        with bc_cols[idx]:
            bt = st.selectbox(f"{label}", ["D (定温)", "N (绝热)"],
                              key=f"bc{side[0].upper()}_t")
            bv = st.text_input("T值/表达式", key=f"bc{side[0].upper()}_v")
            bc[side] = (bt[0], bv)

    c1, c2 = st.columns([1, 2])
    with c1:
        safety = st.number_input("安全系数 Safety", 0.1, 1.0, key="safety")
    with c2:
        t_targets_str = st.text_input("输出时刻 [s] (逗号分隔)", key="t_targets")

    if st.button("▶ 运行 Run", type="primary", use_container_width=True):
        with st.spinner("求解中..."):
            t0 = time_module.time()
            s = InteractiveHeatConduction()
            s.Lx, s.Ly = Lx, Ly
            s.nx, s.ny = nx, ny
            s.dx = s.Lx/(s.nx-1); s.dy = s.Ly/(s.ny-1)
            s.X, s.Y = np.meshgrid(np.linspace(0,s.Lx,s.nx), np.linspace(0,s.Ly,s.ny))

            if a_mode.startswith("物性"):
                s.use_material = True
                s.rho = rho; s.Cp_mat = Cp_mat; s.k_mat = k_mat
                s.a_const = s.k_mat/(s.rho*s.Cp_mat)
                s.a_func, s.a_is_const, s.a_const = make_function(str(s.a_const))
                s.a_max = s.a_const
            else:
                s.a_func, s.a_is_const, s.a_const = make_function(a_expr or '0.05', ('x','y'))
                s.a_max = s.a_const if s.a_is_const else evaluate_on_grid(s.a_func, s.X, s.Y).max()

            s.T0_func, s.T0_is_const, s.T0_const = make_function(T0_expr or '500', ('x','y'))
            s.Q_func, s.Q_is_const, s.Q_const = make_function(Q_expr or '0', ('x','y','t'))

            for side, (btype, bval) in bc.items():
                if btype == 'N':
                    s.bc[side] = ('neumann', 0.0)
                else:
                    try:
                        s.bc[side] = ('dirichlet', float(bval))
                    except ValueError:
                        cv = 'y' if side in ('left','right') else 'x'
                        func, _, _ = make_function(bval, (cv, 't'))
                        s.bc[side] = ('dirichlet', func)

            s.safety = safety
            dt_max = 0.5/(s.a_max*(1/s.dx**2+1/s.dy**2))
            s.dt = s.safety*dt_max
            s.t_targets = [float(x.strip()) for x in t_targets_str.split(',')]
            s.t_total = max(s.t_targets)
            s.n_steps = int(s.t_total/s.dt)

            s.run()
            elapsed = time_module.time()-t0
            st.success(f"完成! 耗时 {elapsed:.1f}s | Fo_x+Fo_y={s.a_max*s.dt*(1/s.dx**2+1/s.dy**2):.3f}")

            X, Y = s.X, s.Y
            tkeys = sorted(s.saved_fields.keys())
            r1, r2, r3, r4 = st.tabs(["温度场 Temperature", "冷却曲线 Cooling", "中心线 Centerline", "Fo Fourier"])

            with r1:
                n = len(tkeys); cols = min(3, n); rows = max(1, (n+cols-1)//cols)
                fig, axes = plt.subplots(rows, cols, figsize=(3.5*cols, 3*rows), squeeze=False)
                for idx, tt in enumerate(tkeys):
                    ax = axes[idx//cols][idx%cols]
                    Tp = s.saved_fields[tt]; Tmin, Tmax = Tp.min(), Tp.max()
                    if Tmax-Tmin<1e-10: Tmax=Tmin+1
                    c = ax.contourf(X, Y, Tp, levels=np.linspace(Tmin,Tmax,25), cmap='hot_r', extend='both')
                    ax.set_title(f"t={tt/60:.1f}min" if tt>=60 else f"t={tt:.0f}s"); ax.set_aspect('equal')
                for idx in range(n, rows*cols): axes[idx//cols][idx%cols].set_visible(False)
                st.pyplot(fig)
            with r2:
                fig, ax = plt.subplots(figsize=(10, 5))
                for name, temps in s.history.items():
                    ax.plot([t/60 for t in s.t_history], temps, lw=1.5, label=name)
                ax.set_xlabel('Time [min]'); ax.set_ylabel('T [C]'); ax.legend(); ax.grid(True, alpha=0.3)
                st.pyplot(fig)
            with r3:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
                jm, im = s.ny//2, s.nx//2
                for tt in tkeys: ax1.plot(s.x, s.saved_fields[tt][jm,:], lw=1.2)
                ax1.set_xlabel('x [cm]'); ax1.set_ylabel('T [C]'); ax1.grid(True, alpha=0.3)
                for tt in tkeys: ax2.plot(s.y, s.saved_fields[tt][:,im], lw=1.2)
                ax2.set_xlabel('y [cm]'); ax2.set_ylabel('T [C]'); ax2.grid(True, alpha=0.3)
                st.pyplot(fig)
            with r4:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
                im1=ax1.contourf(X,Y,s.Fo_x,levels=20,cmap='YlOrRd'); ax1.set_title('Fo_x'); ax1.set_aspect('equal'); plt.colorbar(im1,ax=ax1)
                im2=ax2.contourf(X,Y,s.Fo_y,levels=20,cmap='YlOrRd'); ax2.set_title('Fo_y'); ax2.set_aspect('equal'); plt.colorbar(im2,ax=ax2)
                st.pyplot(fig)

# =============================================================================
# 一维凝固
# =============================================================================
else:
    st.title("一维合金凝固 — 1D Solidification")
    st.caption("rho*Cp*dT/dt = d/dx(k*dT/dx) + 潜热(温度回升法)")

    if st.button("Demo 纯Al凝固（重置默认值）", key="demo1d"):
        apply_1d_preset()
        st.rerun()

    c1, c2, c3 = st.columns(3)
    with c1: x1 = st.number_input("铸件半厚 x1 [cm]", 0.5, 50.0, key="x1")
    with c2: x2 = st.number_input("砂型厚度 x2 [cm]", 0.5, 50.0, key="x2")
    with c3: dx = st.number_input("空间步长 dx [cm]", 0.05, 2.0, key="dx")

    st.markdown("**材料物性 [rho g/cm³, Cp J/(g·K), k W/(cm·K)]**")
    for name, pfx in [("Al 液态","l"), ("Al 固态","s"), ("砂型 Mold","m")]:
        cols = st.columns(4); cols[0].markdown(f"**{name}**")
        for i, lbl in enumerate(["rho","Cp","k"]):
            v = st.number_input(lbl, 0.0001, 100.0, key=f"{pfx}_{lbl}", format="%.4f",
                                label_visibility="collapsed" if i>0 else "visible")
            # 这里的 label 只是占位——实际用上方 Markdown

    # 简化：用独立控件
    st.markdown("**温度 & 潜热**")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: T_pour = st.number_input("浇注 Pour [°C]", 0.0, 3000.0, key="T_pour")
    with c2: T_mold = st.number_input("砂型初温 Mold [°C]", -100.0, 1000.0, key="T_mold")
    with c3: T_bound = st.number_input("边界 T [°C]", -100.0, 1000.0, key="T_bound")
    with c4: Ts = st.number_input("熔点 Ts [°C]", 0.0, 3000.0, key="Ts")
    with c5: L = st.number_input("潜热 L [J/g]", 1.0, 1000.0, key="L")

    c1, c2, c3 = st.columns(3)
    with c1: safety = st.number_input("安全系数 Safety", 0.1, 1.0, key="safety1d")
    with c2: t_total_min = st.number_input("总时间 [min]", 1.0, 1000.0, key="t_total")
    with c3: t_targets_str = st.text_input("输出时刻 [min]（逗号分隔）", key="t_targets1d")

    if st.button("▶ 运行 Run 1D", type="primary", use_container_width=True):
        with st.spinner("求解中..."):
            t0 = time_module.time()
            s = InteractiveSolidification()
            s.x1 = x1; s.x2 = x2; s.dx = dx
            s.nx = int((s.x1+s.x2)/s.dx)+1; s.n_cast = int(s.x1/s.dx)+1

            s.rho_l = S2D.get("l_rho", 2.38); s.Cp_l = S2D.get("l_Cp", 1.09); s.k_l = S2D.get("l_k", 10.0)
            s.rho_s = S2D.get("s_rho", 2.702); s.Cp_s = S2D.get("s_Cp", 1.17); s.k_s = S2D.get("s_k", 2.28)
            s.rho_m = S2D.get("m_rho", 1.55); s.Cp_m = S2D.get("m_Cp", 0.8987); s.k_m = S2D.get("m_k", 0.00627)

            s.T_pour = T_pour; s.T_mold_init = T_mold; s.T_boundary = T_bound; s.Ts = Ts; s.L_latent = L

            dt_crit = min(s.rho_l*s.Cp_l*s.dx**2/(2*s.k_l),
                          s.rho_s*s.Cp_s*s.dx**2/(2*s.k_s),
                          s.rho_m*s.Cp_m*s.dx**2/(2*s.k_m))
            s.dt = safety*dt_crit
            s.t_total = t_total_min*60
            s.n_steps = int(s.t_total/s.dt)
            s.t_targets = [float(x.strip()) for x in t_targets_str.split(',')]

            s.run()
            elapsed = time_module.time()-t0
            dT_star = s.L_latent/s.Cp_s
            st.success(f"完成! 耗时 {elapsed:.1f}s | dT* = {dT_star:.1f}°C")

            x = s.x; n_cast = s.n_cast; x1_act = (n_cast-1)*s.dx
            tkeys = sorted(s.saved_profiles.keys())
            r1, r2, r3 = st.tabs(["温度分布 Profiles", "冷却曲线 Cooling", "凝固分数 Fraction"])

            with r1:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
                colors = plt.cm.viridis(np.linspace(0, 1, len(tkeys)))
                for idx, stk in enumerate(tkeys):
                    ax1.plot(x, s.saved_profiles[stk], color=colors[idx], lw=1.2, label=f'{stk/60:.0f}min')
                    Tc = s.saved_profiles[stk][:n_cast]
                    ax2.plot(x[:n_cast], Tc, color=colors[idx], lw=1.5, marker='.', markersize=3)
                ax1.axvline(x=x1_act, color='red', ls='--'); ax1.axhline(y=Ts, color='orange', ls=':')
                ax1.set_xlabel('x [cm]'); ax1.set_ylabel('T [C]'); ax1.set_title('Full Domain')
                ax1.legend(fontsize=6); ax1.grid(True, alpha=0.3)
                ax2.axhline(y=Ts, color='orange', ls=':')
                ax2.set_xlabel('x [cm]'); ax2.set_ylabel('T [C]'); ax2.set_title('Casting Detail')
                ax2.legend(fontsize=6); ax2.grid(True, alpha=0.3)
                st.pyplot(fig)
            with r2:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
                for name in s.history:
                    if 'cast' in name or 'center' in name:
                        ax1.plot([t/60 for t in s.t_history], s.history[name], lw=1.2, label=name)
                    elif 'mold' in name:
                        ax2.plot([t/60 for t in s.t_history], s.history[name], lw=1.2, label=name)
                ax1.axhline(y=Ts, color='orange', ls=':')
                ax1.set_xlabel('Time [min]'); ax1.set_ylabel('T [C]'); ax1.set_title('Casting')
                ax1.legend(fontsize=6); ax1.grid(True, alpha=0.3)
                ax2.set_xlabel('Time [min]'); ax2.set_ylabel('T [C]'); ax2.set_title('Mold')
                ax2.legend(fontsize=6); ax2.grid(True, alpha=0.3)
                st.pyplot(fig)
            with r3:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
                tm = [t/60 for t in s.t_frac_hist]
                fl = [sf['liquid'] for sf in s.solid_frac_hist]
                fs = [sf['solidifying'] for sf in s.solid_frac_hist]
                fd = [sf['solid'] for sf in s.solid_frac_hist]
                ax1.fill_between(tm, 0, fl, alpha=0.6, color='red', label='Liquid')
                ax1.fill_between(tm, fl, [a+b for a,b in zip(fl,fs)],
                                 alpha=0.6, color='orange', label='Mushy')
                ax1.fill_between(tm, [a+b for a,b in zip(fl,fs)], 1.0,
                                 alpha=0.6, color='blue', label='Solid')
                ax1.set_xlabel('Time [min]'); ax1.set_ylabel('Fraction'); ax1.set_title('Stacked')
                ax1.legend(fontsize=7); ax1.grid(True, alpha=0.3); ax1.set_ylim(0, 1.05)
                ax2.plot(tm, fl, 'r-', label='Liquid'); ax2.plot(tm, fs, 'orange', label='Mushy')
                ax2.plot(tm, fd, 'b-', label='Solid')
                ax2.set_xlabel('Time [min]'); ax2.set_ylabel('Fraction'); ax2.set_title('Lines')
                ax2.legend(fontsize=7); ax2.grid(True, alpha=0.3)
                st.pyplot(fig)
