# -*- coding: utf-8 -*-
"""Suite 计算引擎（独立进程）。

GUI 只发 job、收 progress/result；所有重计算都在这个进程里，
主进程不做 NumPy/SciPy 重活，因此窗口不会被 GIL/CPU 拖死。

job 协议：
    {"kind": "mpt"|"howe"|"fig14", "id": int, "key": str,
     "good": <可选>，首次发送后子进程按 key 缓存}
"""
import traceback

import numpy as np

import mpt_core as mc
import mpt3d_core as m3
import howe_core as hc
import flow_core as fc


def _load_good(job, prog):
    """在引擎进程里按文件+参数读取快照，避免把 4 GB good 走 Queue。"""
    load = job["load"]
    kind = load.get("kind")
    mesh_path = load["mesh_path"]
    files = load["files"]
    p = load["params"]
    jobs = [dict(path=fn, **p) for fn in files]
    n = len(jobs)
    last = [0.0]

    def on_done(k, nn, r):
        f = 0.02 + 0.38 * (k + 1) / max(1, nn)
        if f - last[0] > 0.01 or k + 1 == nn:
            last[0] = f
            prog(f, "引擎读取快照 %d/%d" % (k + 1, nn))

    nproc = mc.auto_nproc(n)
    is3d = kind in ("3d", "3d_avg")
    # 3D 每个 worker 会拷贝一份网格；进程太多反而在慢盘上互相拖死。
    if is3d:
        nproc = max(1, min(int(nproc), 16))
    else:
        nproc = max(1, min(int(nproc), 32))
    if kind == "2d":
        mesh = hc.PyFRMesh(mesh_path)
        res = hc.map_jobs(jobs, mesh=mesh, mesh_path=mesh_path,
                          nproc=nproc, on_done=on_done,
                          on_msg=lambda s: None)
    else:
        mesh = mc.PyFRMesh(mesh_path)
        res = mc.map_jobs(jobs, mesh=mesh, mesh_path=mesh_path,
                          nproc=nproc, on_done=on_done,
                          on_msg=lambda s: None, job_fn=m3.volume_job)
    good = []
    for r in res:
        if not r or not r.get("ok"):
            continue
        if not np.isfinite(r.get("t", np.nan)):
            continue
        good.append(r)
    good.sort(key=lambda r: r["t"])
    if kind == "3d_avg":
        # 3D 体积沿 z 平均成 2D，给 Howe 用
        avg = []
        for r in good:
            Z = {}
            for k in ("u", "v", "p", "rho"):
                Z[k] = np.nanmean(np.asarray(r["Z"][k], float), axis=2)
            avg.append(dict(t=r["t"], gu=r["gu"], gv=r["gv"], Z=Z))
        good = avg
    if len(good) < 4:
        raise ValueError("引擎读到有效快照不足（%d 个）。" % len(good))
    return good


def engine_main(job_q, res_q, prog_q):
    cache = {}

    def prog(frac, msg):
        try:
            prog_q.put((float(frac), str(msg)))
        except Exception:
            pass

    while True:
        try:
            job = job_q.get()
        except (EOFError, OSError, AssertionError):
            break
        if job is None:
            break
        jid = job.get("id")
        try:
            key = job.get("key")
            if "good" in job:
                cache[key] = job.pop("good")
            good = cache.get(key)
            if good is None and "load" in job:
                prog(0.01, "引擎开始读取快照…")
                good = _load_good(job, prog)
                cache[key] = good
            if good is None:
                raise ValueError("引擎进程里没有快照缓存（key=%r）。"
                                 % (key,))
            kind = job["kind"]
            if kind == "mpt":
                if job["dim"] == "2D":
                    r = mc.compute_mpt(
                        good, job["f0"], rho0=job["rho0"],
                        c0=job["c0"], top_dirichlet=job["top"],
                        prog=prog,
                        mode=("full" if job.get("full") else "density"),
                        top_dirichlet_pH=False,
                        top_bc=job.get("top_bc"))
                else:
                    if job["full"]:
                        r = m3.full_linear_mpt3d(
                            good, job["f0"], rho0=job["rho0"],
                            c0=job["c0"], top_dirichlet=job["top"],
                            top_dirichlet_pH=False,
                            top_bc=job.get("top_bc"), prog=prog)
                    else:
                        r = m3.compute_mpt3d(
                            good, job["f0"], rho0=job["rho0"],
                            c0=job["c0"], top_dirichlet=job["top"],
                            top_bc=job.get("top_bc"), prog=prog)
            elif kind == "howe":
                r = hc.compute_from_flow(
                    good, job["f0"], pa_kind=job["pa_kind"],
                    rho0=job["rho0"], c0=job["c0"], span=job["span"],
                    cs=job.get("cs"),
                    align=tuple(job.get("align", (0.0, 0.0, 1.0))),
                    calib_mode="amp_phase", ref_xy=job["ref"],
                    comsol_velocity=job["comsol_velocity"],
                    comsol_smooth_mm=float(job.get("comsol_smooth_mm", 4.0)),
                    mpt_top_dirichlet=True,
                    smooth_mm=float(job.get("smooth_mm", 0.0)), prog=prog)
            elif kind == "spectrum":
                # 腔底参考点的流场总压时程谱峰（与独立 MPT3D 的“流场谱峰”一致）
                dim = job.get("dim", "3D")
                gu = np.asarray(good[0]["gu"], float)
                gv = np.asarray(good[0]["gv"], float)
                i = int(np.argmin(np.abs(
                    gu - 0.5 * (mc.CAV[0] + mc.CAV[1]))))
                j = int(np.argmin(np.abs(gv - (mc.CAV[2] + 0.01))))
                if dim == "3D":
                    gw = np.asarray(good[0]["gw"], float)
                    k = int(np.argmin(np.abs(
                        gw - 0.5 * (mc.CAV[4] + mc.CAV[5]))))
                    series = [float(np.asarray(r["Z"]["p"])[j, i, k])
                              for r in good]
                    ref = (gu[i], gv[j], gw[k])
                else:
                    series = [float(np.asarray(r["Z"]["p"])[j, i])
                              for r in good]
                    ref = (gu[i], gv[j])
                times = np.array([r["t"] for r in good], float)
                peak, f, amp = mc.spectrum_peak(series, times, 50.0, 5000.0)
                if peak is None:
                    raise ValueError("谱峰计算失败（有效快照不足）。")
                r = dict(peak=float(peak), freq=np.asarray(f),
                         amp=np.asarray(amp), ref=tuple(ref),
                         N=len(good), dim=dim)
            elif kind == "spod_mpt":
                gu = np.asarray(good[0]["gu"], float)
                gv = np.asarray(good[0]["gv"], float)
                m = fc.SPODMPT(
                    good, gu, gv,
                    dict(nmodes=int(job.get("nmodes", 5)),
                         nfft=int(job.get("nfft", 0)),
                         overlap=float(job.get("overlap", 50.0)),
                         c0=float(job.get("c0", 343.0)),
                         top_bc=job.get("top_bc", "litpsi")),
                    progress=prog)
                freq = job.get("freq")
                if freq is not None and np.isfinite(float(freq)):
                    m.freq_index = int(np.argmin(
                        np.abs(np.asarray(m.freqs) - float(freq))))
                rank = int(job.get("rank", 1)) - 1
                m.rank_index = int(np.clip(rank, 0, m.nm - 1))
                r = m.as_mpt()
            elif kind == "fig14":
                pa_list = None
                if job["ref"] == "pa":
                    pa_list = []
                    for f in job["freqs"]:
                        if job["full"]:
                            rr = m3.full_linear_mpt3d(
                                good, f, rho0=job["rho0"],
                                c0=job["c0"],
                                top_dirichlet=job["top"],
                                top_bc=job.get("top_bc"), prog=prog)
                        else:
                            rr = m3.compute_mpt3d(
                                good, f, rho0=job["rho0"],
                                c0=job["c0"],
                                top_dirichlet=job["top"],
                                top_bc=job.get("top_bc"), prog=prog)
                        pa_list.append(rr)
                r = m3.phase_sync_multi3d(
                    good, job["freqs"], y_mouth=job["y"],
                    span_avg=bool(job.get("span", True)),
                    ref=job["ref"], pa_list=pa_list, prog=prog)
            else:
                raise ValueError("未知 job kind: %r" % (kind,))
            try:
                res_q.put(("done", jid, r))
            except Exception:
                pass
        except Exception:
            try:
                res_q.put(("error", jid, traceback.format_exc()))
            except Exception:
                pass
