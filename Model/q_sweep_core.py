# -*- coding: utf-8 -*-
"""Q 扫描核心：高 Q 腔体的频率牵引与模态选择。

三种扫描：
  fixed_q_sweep   —— 固定 U，扫 Q；
  multi_q_u_sweep —— 固定若干 Q，扫 U；
  mode_gain_scan  —— 各阶 Rossiter 分支的 Gcrit_n(U)，解释模态竞争。

模型：model_core 的两端口+延迟闭环特征方程。
"""
import numpy as np
from scipy.optimize import root

import model_core as mc

# Liu D=120 mm 逐模态参数：n: (Q0, St_s, phi_r=phi_e [deg])
LIU_MODE = {
    3: (7.5704, 1.8725, 6.782),
    4: (10.0000, 2.4314, 14.220),
    5: (10.0000, 3.0327, 18.308),
    6: (10.0000, 3.5260, 58.930),
}

CASE_LIU = dict(
    name="Liu D=120",
    f_e=585.0, L=0.080, W=0.080, c=340.3, kappa=0.61,
    U=20.0, St_s=2.4314, phi_deg=14.220, Q0=10.0,
    use_liu=True,
)

CASE_CAVITY = dict(
    name="当前空腔 554.9 Hz",
    f_e=554.9, L=0.120, W=0.030, c=343.0, kappa=0.60,
    U=15.0, St_s=0.40, phi_deg=5.73, Q0=30.0,
    use_liu=False,
)

# 论文 7（飞机典型空腔部件）表 1 + 图 42：
# D(mm): (f_first_exp Hz, f_first_pred Hz, kappa)
# 固定 L=80 mm, W=60 mm；实验值在 70–120 mm，60/50 只有预测值。
DEPTH_TABLE = {
    120: (585.0, 567.0, 0.610),
    110: (622.0, 609.0, 0.615),
    100: (670.0, 658.0, 0.620),
    90: (706.0, 715.0, 0.630),
    80: (755.0, 784.0, 0.640),
    70: (800.0, 869.0, 0.650),
    60: (np.nan, 977.0, 0.660),
    50: (np.nan, 1119.0, 0.670),
}

DEPTH_DEFAULT = [120, 110, 100, 90, 80, 70]


def depth_case(D, use_exp=True, c=343.0):
    """按论文表 1/图 42 取某深度的一阶深度模态与 kappa。"""
    D = int(D)
    if D not in DEPTH_TABLE:
        # 线性插值
        ks = sorted(DEPTH_TABLE)
        if D < ks[0] or D > ks[-1]:
            raise ValueError("深度需在 %d–%d mm 之间" % (ks[0], ks[-1]))
        for a, b in zip(ks[:-1], ks[1:]):
            if a <= D <= b:
                w = (D - a) / (b - a)
                fe = (1 - w) * DEPTH_TABLE[a][0] + w * DEPTH_TABLE[b][0]
                fp = (1 - w) * DEPTH_TABLE[a][1] + w * DEPTH_TABLE[b][1]
                ka = (1 - w) * DEPTH_TABLE[a][2] + w * DEPTH_TABLE[b][2]
                f_e = fe if (use_exp and np.isfinite(fe)) else fp
                return dict(name="论文变深度 D=%d mm" % D,
                            f_e=float(f_e), L=0.080, W=0.060, c=float(c),
                            kappa=float(ka), U=20.0, St_s=0.40,
                            phi_deg=0.0, Q0=10.0, use_liu=False,
                            D=D)
    fe, fp, ka = DEPTH_TABLE[D]
    f_e = fe if (use_exp and np.isfinite(fe)) else fp
    return dict(name="论文变深度 D=%d mm" % D,
                f_e=float(f_e), L=0.080, W=0.060, c=float(c),
                kappa=float(ka), U=20.0, St_s=0.40,
                phi_deg=0.0, Q0=10.0, use_liu=False, D=D)


def liu_target(U, f_e, L, c, kappa):
    """Liu 频率公式。"""
    U = float(U)
    M = U / c
    fa = U / (L * (M + 1.0 / kappa))
    Rd = f_e / fa
    n = int(round(Rd))
    gamma = n / Rd - 1.0
    fnp = fa * (n - gamma)
    return n, fa, Rd, gamma, fnp


def interp_liu_mode(n):
    """取 Liu 逐模态参数；表外 n 用最近模态。"""
    if n in LIU_MODE:
        return LIU_MODE[n]
    k = min(LIU_MODE, key=lambda q: abs(q - n))
    return LIU_MODE[k]


def mode_for_u(u, case, use_liu, n_override=0):
    """给定 U，返回 (n, St_s, phi_rad, f_target)。"""
    n_liu, fa, Rd, gamma, fnp = liu_target(
        u, case["f_e"], case["L"], case["c"], case["kappa"])
    n = int(n_override) if n_override and int(n_override) > 0 else n_liu
    if use_liu:
        _, St, phi_deg = interp_liu_mode(n)
        ft = fnp if n == n_liu else np.nan
    else:
        St = float(case["St_s"])
        phi_deg = float(case["phi_deg"])
        ft = np.nan
    return n, float(St), np.deg2rad(float(phi_deg)), float(ft)


def _param(Q, u, case, St_s, phi, n_branch, eps):
    p = mc.delayed_params(
        f_e=case["f_e"], Q=Q, U=u, c=case["c"], L=case["L"],
        W=case["W"], kappa=case["kappa"], St_s=St_s, rho=1.2,
        sigma_s=-50.0, beta_s=1.0e-2, phi_r=phi, phi_e=phi,
    )
    G, gc = mc.auto_gain(p, n=n_branch, eps=eps)
    p["G"] = G
    p["K_r"] = G / p["K_e"] if p["K_e"] else 0.0
    return p, G, gc


def _root_near(p, f0, g0=0.1):
    def fun(z):
        lam = z[0] + 1j * z[1]
        val = mc.delayed_C(lam, p)
        s = max(abs(mc.delayed_C(1j * z[1], p)), 1e-300)
        return np.array([val.real / s, val.imag / s])

    for g in (g0, 0.0, -1.0, 1.0, -5.0):
        sol = root(fun, np.array([g, 2.0 * np.pi * f0]),
                   method="hybr", tol=1e-11)
        if not sol.success:
            continue
        z = sol.x[0] + 1j * sol.x[1]
        if z.imag <= 0:
            continue
        s0 = max(abs(mc.delayed_C(1j * z.imag, p)), 1e-300)
        if abs(mc.delayed_C(z, p)) / s0 < 1e-6:
            return z
    return None


def _dominant(p, gc, nscan=2000):
    zc = _root_near(p, gc["f"]) if gc else None
    rs = [z for z in mc.delayed_roots(p, nscan=nscan)
          if z.imag > 0 and np.isfinite(z.real)]
    if zc is not None:
        rs.append(zc)
    uniq = []
    for z in rs:
        if all(abs(z - q) > 1e-3 * max(1.0, abs(z)) for q in uniq):
            uniq.append(z)
    dom = max(uniq, key=lambda z: z.real) if uniq else None
    return zc, dom


def _wrap(x):
    return (x + 0.5) % 1.0 - 0.5


def fixed_q_sweep(case, Qs, u_fix, use_liu=True, n_override=0,
                  eps=0.10, prog=None):
    """固定 U，扫 Q。返回 dict of arrays。"""
    n, St, phi, ft = mode_for_u(u_fix, case, use_liu, n_override)
    out = {k: [] for k in ("Q", "G", "f_crit", "f_cav", "growth_cav",
                           "f_dom", "growth_dom", "alpha", "n")}
    N = len(Qs)
    for i, Q in enumerate(Qs):
        if prog is not None:
            prog((i + 0.5) / N, "Q=%.3g" % Q)
        p, G, gc = _param(Q, u_fix, case, St, phi, n, eps)
        tau = p["tau_e"] + p["tau_r"]
        zc, dom = _dominant(p, gc)
        fc = zc.imag / (2 * np.pi) if zc is not None else np.nan
        gcav = zc.real if zc is not None else np.nan
        fd = dom.imag / (2 * np.pi) if dom is not None else np.nan
        gd = dom.real if dom is not None else np.nan
        alpha = _wrap(n - fc * tau) if np.isfinite(fc) else np.nan
        for k, v in (("Q", Q), ("G", G), ("f_crit", gc["f"]),
                     ("f_cav", fc), ("growth_cav", gcav),
                     ("f_dom", fd), ("growth_dom", gd),
                     ("alpha", alpha), ("n", n)):
            out[k].append(v)
    if prog is not None:
        prog(1.0, "完成")
    out = {k: np.asarray(v, float) for k, v in out.items()}
    out["u_fix"] = float(u_fix)
    out["f_e"] = float(case["f_e"])
    out["f_target"] = float(ft)
    out["n_branch"] = int(n)
    out["case"] = dict(case)
    return out


def multi_q_u_sweep(case, U, Qs, use_liu=True, n_override=0,
                    eps=0.10, prog=None):
    """固定若干 Q，扫 U。返回长表 dict of arrays。"""
    rows = {k: [] for k in ("Q", "U", "n", "f_target", "f_cav",
                            "f_dom", "growth_dom", "n_dom")}
    total = max(1, len(U) * len(Qs))
    cnt = 0
    for Q in Qs:
        for u in U:
            cnt += 1
            if prog is not None:
                prog(cnt / total, "Q=%.3g, U=%.2f" % (Q, u))
            n, St, phi, ft = mode_for_u(u, case, use_liu, n_override)
            p, G, gc = _param(Q, u, case, St, phi, n, eps)
            tau = p["tau_e"] + p["tau_r"]
            zc, dom = _dominant(p, gc)
            fc = zc.imag / (2 * np.pi) if zc is not None else np.nan
            fd = dom.imag / (2 * np.pi) if dom is not None else np.nan
            gd = dom.real if dom is not None else np.nan
            nd = int(round(fd * tau)) if np.isfinite(fd) else 0
            for k, v in (("Q", Q), ("U", u), ("n", n),
                         ("f_target", ft), ("f_cav", fc),
                         ("f_dom", fd), ("growth_dom", gd),
                         ("n_dom", nd)):
                rows[k].append(v)
    if prog is not None:
        prog(1.0, "完成")
    out = {k: np.asarray(v, float) for k, v in rows.items()}
    out["case"] = dict(case)
    return out


def depth_u_scan(Ds, U, Q, use_exp=True, St_s=0.40, phi_deg=0.0,
                 eps=0.10, prog=None):
    """论文变深度：固定 Q，对每个 D 扫 U。

    返回长表：
      D, kappa, f_e, U, n, f_target(alpha=0), f_cav, f_dom,
      growth_dom, n_dom
    """
    rows = {k: [] for k in ("D", "kappa", "f_e", "U", "n", "f_target",
                            "f_cav", "f_dom", "growth_dom", "n_dom")}
    total = max(1, len(Ds) * len(U))
    cnt = 0
    for D in Ds:
        case = depth_case(D, use_exp=use_exp)
        case["St_s"] = float(St_s)
        case["phi_deg"] = float(phi_deg)
        for u in U:
            cnt += 1
            if prog is not None:
                prog(cnt / total, "D=%s mm, U=%.2f" % (D, u))
            n, St, phi, _ = mode_for_u(u, case, False, 0)
            p, G, gc = _param(Q, u, case, St, phi, n, eps)
            tau = p["tau_e"] + p["tau_r"]
            # 深度对比看腔体分支：优先取 f_e 附近的根
            zc = _root_near(p, case["f_e"])
            if zc is None:
                zc = _root_near(p, gc["f"])
            _, dom = _dominant(p, gc)
            fc = zc.imag / (2 * np.pi) if zc is not None else np.nan
            fd = dom.imag / (2 * np.pi) if dom is not None else np.nan
            gd = dom.real if dom is not None else np.nan
            nd = int(round(fd * tau)) if np.isfinite(fd) else 0
            # 论文里非耦合相位延迟 alpha=0
            M = u / case["c"]
            fa = u / (case["L"] * (M + 1.0 / case["kappa"]))
            ft = fa * n
            for k, v in (("D", D), ("kappa", case["kappa"]),
                         ("f_e", case["f_e"]), ("U", u), ("n", n),
                         ("f_target", ft), ("f_cav", fc),
                         ("f_dom", fd), ("growth_dom", gd),
                         ("n_dom", nd)):
                rows[k].append(v)
    if prog is not None:
        prog(1.0, "完成")
    out = {k: np.asarray(v, float) for k, v in rows.items()}
    out["Q"] = float(Q)
    out["use_exp"] = bool(use_exp)
    return out


# Liu 2023, Fig. 14(a) 主导频率的近似数字化点（D=120 mm）。
# 仅用于趋势对比；精确值请用“载入实验 CSV”替换。
LIU_EXP_D120 = [
    (13.3, 585.0), (15.0, 540.0), (15.9, 576.0), (17.5, 620.0),
    (18.3, 552.0), (19.2, 568.0), (20.8, 595.0), (21.7, 620.0),
    (22.0, 620.0), (23.3, 544.0), (24.1, 555.0), (25.0, 568.0),
    (27.1, 591.0), (28.3, 604.0), (29.1, 616.0), (30.0, 628.0),
]


def liu_validate(U, eps=0.10, exp=None):
    """Liu D=120 基准验证：逐模态 Q/St/phi，模型 vs Liu f_np/实验。"""
    case = CASE_LIU
    exp = LIU_EXP_D120 if exp is None else exp
    out = {k: [] for k in ("U", "n", "Q", "St_s", "phi_deg",
                           "f_target", "f_model", "growth",
                           "f_exp")}
    for u in U:
        n, fa, Rd, gamma, ft = liu_target(
            u, case["f_e"], case["L"], case["c"], case["kappa"])
        if n not in LIU_MODE:
            continue
        Q, St, phi_deg = LIU_MODE[n]
        phi = np.deg2rad(phi_deg)
        p, G, gc = _param(Q, u, case, St, phi, n, eps)
        zc = _root_near(p, gc["f"])
        fm = zc.imag / (2 * np.pi) if zc is not None else np.nan
        g = zc.real if zc is not None else np.nan
        # 最近实验点（同一 U 附近）
        e = np.nan
        if exp:
            arr = np.asarray(exp, float)
            k = int(np.argmin(np.abs(arr[:, 0] - u)))
            if abs(arr[k, 0] - u) <= 1.0:
                e = arr[k, 1]
        for key, val in (("U", u), ("n", n), ("Q", Q), ("St_s", St),
                         ("phi_deg", phi_deg), ("f_target", ft),
                         ("f_model", fm), ("growth", g), ("f_exp", e)):
            out[key].append(val)
    return {k: np.asarray(v, float) for k, v in out.items()}


def mode_gain_scan(case, U, ns=(3, 4, 5, 6), use_liu=True, Q=None,
                   eps=0.10, prog=None):
    """各阶 Rossiter 分支的临界增益 Gcrit_n(U)，用于解释模态竞争。

    对每个 U、每个 n：
      use_liu=True  : Q/St_s/phi 取 LIU_MODE[n]（逐模态拟合值）；
      use_liu=False : Q=Q（默认 case["Q0"]），St/phi 取 case。
    然后扫描延迟闭环的相位分支，取标号为 n 的分支中 Gcrit 最低者。
    Gcrit 最低的分支就是最先失稳的主导模态；Gop=Gcrit*(1+eps)。

    返回长表 U,n,Gcrit,Gop,f,alpha,gamma,Rd,Q，以及每个 U 的
    dom_u/dom_n/dom_G（主导阶数与该 U 的最低临界增益）。
    """
    U = np.asarray(U, float)
    ns = [int(n) for n in ns]
    out = {k: [] for k in ("U", "n", "Gcrit", "Gop", "f", "alpha",
                           "gamma", "Rd", "Q")}
    dom_u, dom_n, dom_G = [], [], []
    total = max(1, U.size * max(1, len(ns)))
    cnt = 0
    for u in U:
        best = None
        for n in ns:
            cnt += 1
            if prog is not None:
                prog(cnt / total, "U=%.2f m/s, n=%d" % (u, n))
            if use_liu:
                Qn, St, phdeg = interp_liu_mode(n)
                Qn = float(Qn)
                St = float(St)
                phi = np.deg2rad(float(phdeg))
            else:
                Qn = float(Q if Q is not None else case.get("Q0", 10.0))
                St = float(case["St_s"])
                phi = np.deg2rad(float(case["phi_deg"]))
            p = mc.delayed_params(
                f_e=case["f_e"], Q=Qn, U=float(u), c=case["c"],
                L=case["L"], W=case["W"], kappa=case["kappa"],
                St_s=St, rho=1.2, sigma_s=-50.0, beta_s=1e-2,
                phi_r=phi, phi_e=phi)
            br = mc.delayed_critical_gain(p, nscan=4000)
            cand = [d for d in br if d["n"] == n]
            if cand:
                b = min(cand, key=lambda d: d["G"])
                gc = float(b["G"])
                ff = float(b["f"])
                al = float(b["alpha"])
                ga = float(b["gamma"])
                rd = float(b["Rd"])
            else:
                gc = ff = al = ga = rd = np.nan
            out["U"].append(float(u))
            out["n"].append(float(n))
            out["Gcrit"].append(gc)
            out["Gop"].append(gc * (1.0 + eps) if np.isfinite(gc) else np.nan)
            out["f"].append(ff)
            out["alpha"].append(al)
            out["gamma"].append(ga)
            out["Rd"].append(rd)
            out["Q"].append(Qn)
            if np.isfinite(gc) and (best is None or gc < best[1]):
                best = (n, gc)
        if best is None:
            dom_u.append(float(u))
            dom_n.append(0.0)
            dom_G.append(np.nan)
        else:
            dom_u.append(float(u))
            dom_n.append(float(best[0]))
            dom_G.append(float(best[1]))
    out = {k: np.asarray(v, float) for k, v in out.items()}
    out["dom_u"] = np.asarray(dom_u, float)
    out["dom_n"] = np.asarray(dom_n, float)
    out["dom_G"] = np.asarray(dom_G, float)
    out["ns"] = np.asarray(ns, float)
    out["eps"] = float(eps)
    out["case"] = dict(case)
    return out


def selftest():
    """小规模自检：Liu U=20，Q=10 应接近 f_np。"""
    case = CASE_LIU
    r = fixed_q_sweep(case, np.array([5.0, 10.0, 100.0]), 20.0,
                      use_liu=True, eps=0.10)
    f10 = float(r["f_cav"][1])
    ft = float(r["f_target"])
    ok = np.isfinite(f10) and abs(f10 - ft) < 5.0
    print("Q=10: f_cav=%.3f, f_target=%.3f, ok=%s" % (f10, ft, ok))
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
