# -*- coding: utf-8 -*-
"""Suite 流场显示 / POD / SPOD / DMD 的纯计算核心。

只依赖 numpy/scipy，不导入 Tk/matplotlib；输入是 Suite 已读入的
2D 快照列表 good（每项含 t/gu/gv/Z={u,v,p,rho}）。
"""
import numpy as np


R_AIR = 287.058
P_INF = 101325.0


def derive(Z, gu, gv, p_inf=P_INF):
    """由 u,v,p,rho 计算基础显示场；返回新的 dict。"""
    u = np.asarray(Z["u"], float)
    v = np.asarray(Z["v"], float)
    p = np.asarray(Z["p"], float)
    rho = np.asarray(Z["rho"], float)
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        dudx = np.gradient(u, dx, axis=1, edge_order=2)
        dudy = np.gradient(u, dy, axis=0, edge_order=2)
        dvdx = np.gradient(v, dx, axis=1, edge_order=2)
        dvdy = np.gradient(v, dy, axis=0, edge_order=2)
        omega_z = dvdx - dudy
        sxx, syy = dudx, dvdy
        sxy = 0.5 * (dudy + dvdx)
        s2 = sxx ** 2 + syy ** 2 + 2.0 * sxy ** 2
        strain = np.sqrt(np.maximum(2.0 * s2, 0.0))
        q2d = 0.5 * (omega_z ** 2 - s2)
        umag = np.hypot(u, v)
        temp = p / (rho * R_AIR)
    return dict(Z, p_pinf=p - p_inf, umag=umag, omega_z=omega_z,
                strain_mag=strain, Q=q2d, T=temp)


def smooth_2d(Z, gu, gv, sigma_mm):
    """NaN 感知归一化高斯平滑；返回时恢复原掩膜（不侵入固体）。"""
    from scipy.ndimage import gaussian_filter
    sm = float(sigma_mm)
    if sm <= 0:
        return np.asarray(Z, float)
    A = np.asarray(Z, float)
    sx = sm * 1e-3 / abs(gu[1] - gu[0])
    sy = sm * 1e-3 / abs(gv[1] - gv[0])
    nan = ~np.isfinite(A)
    if not nan.any():
        return gaussian_filter(A, (sy, sx), mode="nearest")
    W = gaussian_filter((~nan).astype(float), (sy, sx), mode="nearest")
    Af = gaussian_filter(np.where(nan, 0.0, A), (sy, sx), mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(W > 1e-8, Af / W, np.nan)
    return np.where(nan, np.nan, out)


def mean_tke(good):
    """时间平均、RMS、TKE（2D 面内 u,v）。"""
    u = np.array([np.asarray(r["Z"]["u"], float) for r in good])
    v = np.array([np.asarray(r["Z"]["v"], float) for r in good])
    p = np.array([np.asarray(r["Z"]["p"], float) for r in good])
    um = u.mean(axis=0)
    vm = v.mean(axis=0)
    pm = p.mean(axis=0)
    up, vp, pp = u - um, v - vm, p - pm
    ur = np.sqrt(np.mean(up ** 2, axis=0))
    vr = np.sqrt(np.mean(vp ** 2, axis=0))
    pr = np.sqrt(np.mean(pp ** 2, axis=0))
    tke = 0.5 * np.mean(up ** 2 + vp ** 2, axis=0)
    return dict(u_mean=um, v_mean=vm, p_mean=pm,
                u_rms=ur, v_rms=vr, p_rms=pr, tke=tke)


def _pod(X, nmodes):
    C = X.T @ X
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w = np.clip(w[order], 0.0, None)
    V = V[:, order]
    total = float(w.sum())
    nm = int(min(max(1, nmodes), len(w)))
    Phi = X @ V[:, :nm]
    norms = np.linalg.norm(Phi, axis=0)
    norms[norms < 1e-300] = 1.0
    Phi /= norms
    coeff = Phi.T @ X
    energy = (w[:nm] / total) if total > 0 else np.zeros(nm)
    return Phi, w[:nm], energy, coeff


def _dmd(X, dt, rank):
    N = X.shape[1]
    if N < 3:
        raise ValueError("DMD 至少需要 3 个快照。")
    X1, X2 = X[:, :-1], X[:, 1:]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    r = int(min(max(1, rank), len(S)))
    Sr = S[:r].copy()
    Sr[Sr < 1e-300] = 1e-300
    Ur = U[:, :r]
    Vr = Vh[:r, :].conj().T
    Atil = (Ur.conj().T @ X2 @ Vr) / Sr[None, :]
    w, W = np.linalg.eig(Atil)
    Phi = (X2 @ Vr / Sr[None, :]) @ W
    b, *_ = np.linalg.lstsq(Phi, X[:, 0], rcond=None)
    order = np.argsort(np.abs(b))[::-1]
    w, Phi, b = w[order], Phi[:, order], b[order]
    freq = np.angle(w) / (2.0 * np.pi * dt)
    growth = np.log(np.maximum(np.abs(w), 1e-300)) / dt
    return Phi, w, freq, growth, b


def _spod_blocks(N, nfft, overlap):
    nfft = int(min(max(2, nfft), N))
    step = max(1, int(round(nfft * (1.0 - overlap / 100.0))))
    starts = np.arange(0, N - nfft + 1, step)
    if len(starts) < 2:
        raise ValueError("SPOD 块数不足 2：减小块长或增加快照。")
    return nfft, step, starts


def _spod_spectrum(X, dt, nfft, overlap, nmodes, progress=None):
    N = X.shape[1]
    nfft, step, starts = _spod_blocks(N, nfft, overlap)
    nblk = len(starts)
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, dt)
    nf = len(freqs)
    nm = int(min(max(1, nmodes), nblk))
    C_all = np.zeros((nf, nblk, nblk), dtype=complex)
    m = X.shape[0]
    chunk = 2000
    for a in range(0, m, chunk):
        b = min(a + chunk, m)
        Xhs = []
        for s in starts:
            seg = X[a:b, s:s + nfft].astype(float)
            seg = seg - seg.mean(axis=1, keepdims=True)
            Xhs.append(np.fft.rfft(seg * win[None, :], axis=1))
        for k in range(nf):
            Vk = np.column_stack([xh[:, k] for xh in Xhs])
            C_all[k] += Vk.conj().T @ Vk
        if progress is not None:
            progress(b, m)
    C_all /= nblk
    eig = np.zeros((nf, nm))
    for k in range(nf):
        w = np.sort(np.real(np.linalg.eigvalsh(C_all[k])))[::-1]
        eig[k, :nm] = np.clip(w[:nm], 0.0, None)
    return freqs, eig, starts, win, nfft, step


def _spod_mode(X, starts, win, nfft, k, nmodes):
    m = X.shape[0]
    nblk = len(starts)
    Q = np.empty((m, nblk), dtype=complex)
    for j, s in enumerate(starts):
        seg = X[:, s:s + nfft].astype(float)
        seg = seg - seg.mean(axis=1, keepdims=True)
        for a in range(0, m, 20000):
            b = min(a + 20000, m)
            Xh = np.fft.rfft(seg[a:b] * win[None, :], axis=1)
            Q[a:b, j] = Xh[:, k]
    C = (Q.conj().T @ Q) / nblk
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w = np.clip(np.real(w[order]), 0.0, None)
    V = V[:, order]
    nm = int(min(max(1, nmodes), len(w)))
    Phi = Q @ V[:, :nm]
    sc = np.sqrt(np.maximum(w[:nm], 1e-300))
    Phi = Phi / sc[None, :]
    return Phi, w[:nm], V[:, :nm]


class SPODMPT:
    """联合 SPOD (rho, rho*u, rho*v, p) + 单频 MPT 分解。

    模态是 SPOD 的复特征向量；MPT 用密度源：
        ∇²ψ = iωρ̂, p_A=iωψ, p_H=p−p_A
    远场用 ψ 线积分 Dirichlet，物面 Neumann（litpsi）。
    """

    def __init__(self, good, gu, gv, params=None, progress=None):
        import mpt_core as mc
        self.mc = mc
        self.method = "SPOD-MPT"
        self.var = "p_A"
        self.gu = np.asarray(gu, float)
        self.gv = np.asarray(gv, float)
        self.params = dict(params or {})
        self.times = np.array([r["t"] for r in good], float)
        dt = np.diff(self.times)
        self.dt = float(np.median(dt)) if len(dt) else 1.0
        rho = np.array([np.asarray(r["Z"]["rho"], float)
                        for r in good])
        u = np.array([np.asarray(r["Z"]["u"], float)
                      for r in good])
        v = np.array([np.asarray(r["Z"]["v"], float)
                      for r in good])
        p = np.array([np.asarray(r["Z"]["p"], float)
                      for r in good])
        mask = np.isfinite(rho[0]) & np.isfinite(u[0]) & \
            np.isfinite(v[0]) & np.isfinite(p[0])
        for a in (rho, u, v, p):
            mask &= np.isfinite(a).all(axis=0)
        if int(mask.sum()) < 10:
            raise ValueError("有效网格点太少：检查掩膜/范围。")
        m = int(mask.sum())
        X = np.empty((4 * m, len(good)), float)
        for j in range(len(good)):
            X[:m, j] = rho[j][mask]
            X[m:2 * m, j] = (rho[j] * u[j])[mask]
            X[2 * m:3 * m, j] = (rho[j] * v[j])[mask]
            X[3 * m:, j] = p[j][mask]
        self.mask = mask
        self.valid = mask
        N = X.shape[1]
        nfft = int(self.params.get("nfft", 0) or 0)
        if nfft <= 0:
            nfft = int(min(256, max(4, N // 2)))
        overlap = float(self.params.get("overlap", 50.0))
        nmodes = int(self.params.get("nmodes", 5))
        self.freqs, self.eig, self.starts, self.win, self.nfft, self.step = \
            _spod_spectrum(X, self.dt, nfft, overlap, nmodes, progress)
        self.X = X
        self.nm = self.eig.shape[1]
        self.freq_index = (int(np.argmax(self.eig[1:, 0]) + 1)
                           if len(self.freqs) > 1 else 0)
        self.rank_index = 0
        self.mpt_component = "p_A"
        self.c0 = float(self.params.get("c0", 343.0))
        self.top_bc = str(self.params.get("top_bc", "litpsi")).lower()
        self.om = 2.0 * np.pi * float(self.freqs[self.freq_index])
        self._cache = {}

    def _compute(self):
        key = (self.freq_index, self.rank_index)
        if key in self._cache:
            return self._cache[key]
        self.om = 2.0 * np.pi * float(self.freqs[self.freq_index])
        Phi, w, _ = _spod_mode(self.X, self.starts, self.win, self.nfft,
                               self.freq_index, self.nm)
        v = Phi[:, self.rank_index]
        m = int(self.mask.sum())
        rho = v[:m]
        rhou = v[m:2 * m]
        rhov = v[2 * m:3 * m]
        p = v[3 * m:]
        shape = self.mask.shape
        def grid(a):
            z = np.full(shape, np.nan, complex)
            z[self.mask] = a
            return z
        hat = dict(rho=grid(rho), rhou=grid(rhou),
                   rhov=grid(rhov), p=grid(p))
        far_bc = (self.mc.far_field_psi_bc(
            hat, self.gu, self.gv, self.mask)
            if self.top_bc == "litpsi" else None)
        src = np.where(self.mask, 1j * self.om * hat["rho"], 0)
        psi = self.mc.poisson_solve(
            src, self.mask, float(self.gu[1] - self.gu[0]),
            float(self.gv[1] - self.gv[0]), top_dirichlet=False,
            top_bc=self.top_bc, k=self.om / self.c0, far_bc=far_bc)
        pa = 1j * self.om * psi
        ph = hat["p"] - pa
        lab = ("SPOD-MPT  f=%.2f Hz  阶 %d / %d  %s"
               % (self.freqs[self.freq_index], self.rank_index + 1,
                  self.nm, self.mpt_component))
        out = dict(pa=pa, ph=ph, p=hat["p"], w=w, label=lab)
        self._cache[key] = out
        return out

    def as_mpt(self):
        """把当前 SPOD 模态的 MPT 结果包装成 MPT 页可显示的结果。"""
        d = self._compute()
        pa, ph, p = d["pa"], d["ph"], d["p"]
        valid = self.mask & np.isfinite(pa) & np.isfinite(ph)
        ea = float(np.nansum(np.abs(pa[valid]) ** 2))
        et = float(np.nansum(np.abs(p[valid]) ** 2))
        i0 = int(np.argmin(np.abs(self.gu - 0.04)))
        prof = dict(y=self.gv.copy(), pa=pa[:, i0],
                    ph=ph[:, i0], p=p[:, i0])
        return dict(gu=self.gu, gv=self.gv, pa=pa, ph=ph,
                    hat={"p": p}, valid=valid,
                    f0=float(self.freqs[self.freq_index]),
                    N=len(self.times), prof=prof,
                    c0=self.c0, rho0=1.225,
                    acoustic_ratio=(ea / et if et > 0 else np.nan),
                    residual=0.0,
                    energy=dict(acoustic=ea, hydro=0.0, total=et),
                    top_bc=self.top_bc,
                    top_dirichlet=bool(self.top_bc == "dirichlet"),
                    src=("SPOD-MPT 联合 SPOD（rho,rho*u,rho*v,p）"
                         " + 密度源 MPT"),
                    spod_label=d["label"])

    def current_mode(self):
        d = self._compute()
        comp = self.mpt_component.upper().replace("_", "")
        key = "pa" if comp in ("PA", "P A") else \
            "ph" if comp in ("PH", "P H") else "p"
        Z = d[key]
        vec = np.asarray(Z)[self.mask]
        return vec, self.label()

    def label(self):
        d = self._compute()
        return ("SPOD-MPT  f=%.2f Hz  阶 %d / %d  %s"
                % (self.freqs[self.freq_index], self.rank_index + 1,
                   self.nm, self.mpt_component))

    def mode_grid(self, component="real"):
        vec, label = self.current_mode()
        if component == "imag":
            a = np.imag(vec)
        elif component == "abs":
            a = np.abs(vec)
        elif component == "phase":
            a = np.angle(vec)
        else:
            a = np.real(vec)
        Z = np.full(self.mask.shape, np.nan)
        Z[self.mask] = a
        return Z, label

    def spectrum(self):
        x = self.freqs
        y = self.eig[:, 0]
        return (x, y, None, "f [Hz]", "λ",
                self.freqs[self.freq_index], y[self.freq_index],
                "SPOD 谱（最高阶）")


class Modal:
    """POD / SPOD / DMD 结果；模态向量位于 valid 网格点。"""

    def __init__(self, method, var, gu, gv, valid, X, times,
                 params=None, progress=None):
        self.method = method
        self.var = var
        self.gu = np.asarray(gu, float)
        self.gv = np.asarray(gv, float)
        self.valid = np.asarray(valid, bool)
        self.X = np.asarray(X, float)
        self.times = np.asarray(times, float)
        self.params = dict(params or {})
        dt = np.diff(self.times)
        self.dt = float(np.median(dt)) if len(dt) else 1.0
        self.demean = bool(self.params.get("demean", True))
        self.mean = self.X.mean(axis=1)
        self.Xc = self.X - self.mean[:, None] if self.demean else self.X
        self.nmodes = int(self.params.get("nmodes", 10))
        self._cache = {}
        self.mode_index = 0
        self.freq_index = 0
        self.rank_index = 0
        if method == "POD":
            self._init_pod()
        elif method == "DMD":
            self._init_dmd()
        elif method == "SPOD":
            self._init_spod(progress)
        else:
            raise ValueError("未知模态分解方法：%s" % method)

    def _init_pod(self):
        self.modes, self.eig, self.energy, self.coeff = _pod(
            self.Xc, self.nmodes)
        self.nm = self.modes.shape[1]

    def _init_dmd(self):
        n = self.Xc.shape[1]
        rank = int(min(self.nmodes, max(1, n - 1)))
        Phi, w, freq, growth, b = _dmd(self.Xc, self.dt, rank)
        scale = np.maximum(np.max(np.abs(Phi), axis=0), 1e-300)
        self.modes = Phi / scale[None, :]
        self.eig = w
        self.freq = freq
        self.growth = growth
        self.amp = b * scale
        self.nm = self.modes.shape[1]

    def _init_spod(self, progress):
        n = self.Xc.shape[1]
        nfft = int(self.params.get("nfft", 0) or 0)
        if nfft <= 0:
            nfft = int(min(256, max(4, n // 2)))
        overlap = float(self.params.get("overlap", 50.0))
        nmodes = int(self.params.get("nmodes", 5))
        self.freqs, self.eig, self.starts, self.win, self.nfft, self.step = \
            _spod_spectrum(self.Xc, self.dt, nfft, overlap, nmodes,
                           progress)
        self.nm = self.eig.shape[1]
        if len(self.freqs) > 1:
            self.freq_index = int(np.argmax(self.eig[1:, 0]) + 1)

    def current_mode(self):
        if self.method == "POD":
            return self.modes[:, self.mode_index], self.label()
        if self.method == "DMD":
            return self.modes[:, self.mode_index], self.label()
        key = (self.freq_index, self.rank_index)
        if key not in self._cache:
            Phi, w, _ = _spod_mode(self.Xc, self.starts, self.win,
                                   self.nfft, self.freq_index, self.nm)
            self._cache[key] = (Phi[:, self.rank_index], w)
        v, w = self._cache[key]
        return v, self._spod_label(w)

    def label(self):
        if self.method == "POD":
            return ("POD 模态 %d / %d   能量 %.2f%%"
                    % (self.mode_index + 1, self.nm,
                       100.0 * self.energy[self.mode_index]))
        if self.method == "DMD":
            i = self.mode_index
            return ("DMD 模态 %d / %d   f=%+.2f Hz   growth=%+.1f 1/s"
                    % (i + 1, self.nm, self.freq[i], self.growth[i]))
        return self._spod_label(self.eig[self.freq_index])

    def _spod_label(self, w):
        return ("SPOD  f = %.2f Hz   阶 %d / %d   λ = %.4g"
                % (self.freqs[self.freq_index], self.rank_index + 1,
                   self.nm, w[self.rank_index]))

    def mode_grid(self, component="real"):
        v, label = self.current_mode()
        if component == "imag":
            a = np.imag(v)
        elif component == "abs":
            a = np.abs(v)
        elif component == "phase":
            a = np.angle(v)
        else:
            a = np.real(v)
        Z = np.full(self.valid.shape, np.nan)
        Z[self.valid] = a
        return Z, label

    def spectrum(self):
        if self.method == "POD":
            x = np.arange(1, self.nm + 1)
            y = self.energy * 100.0
            return (x, y, None, "模态", "能量占比 [%]",
                    self.mode_index + 1, y[self.mode_index],
                    "POD 能量谱")
        if self.method == "DMD":
            x = self.freq
            y = np.abs(self.eig)
            return (x, y, self.growth, "f [Hz]", "|λ|",
                    self.freq[self.mode_index], y[self.mode_index],
                    "DMD 特征值")
        x = self.freqs
        y = self.eig[:, 0]
        return (x, y, None, "f [Hz]", "λ",
                self.freqs[self.freq_index], y[self.freq_index],
                "SPOD 谱（最高阶）")
