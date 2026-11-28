# Changelog

## v0.1.0 — 2026-11-27

Initial open-source, source-only release.

### Included

- `Alpha/`: Rossiter alpha measurement and phase budget.
- `Doak3M/`: Doak three-mode Helmholtz decomposition (acoustic / vortical /
  thermal).
- `Howe/`: Howe acoustic power and four-term decomposition.
- `MPT/`: Doak momentum-potential pressure decomposition, 2D and 3D.
- `Model/`: two-port delayed low-order model, Q sweep, modal competition,
  Claire/JFM 2021 reproduction, Liu/JSV 2023 `f_np` validation.
- `probe/`: probe time-series / PSD / SPL / wavelet analysis.
- `slice/`: PyFR slice analysis, POD/SPOD/DMD, animations, Howe page.
- `Suite/`: integrated 11-page GUI wrapping the modules above.
- `wall/`: wall-pressure statistics, maps, PSD, animation, PyFR plugin and
  command-line tools.
- `docs/`, `examples/`, `scripts/`, `requirements*.txt`, MIT `LICENSE`.

### Excluded

- Prebuilt `.exe` binaries (build locally with the included `.spec` files).
- All sample data and generated CSV/PNG/GIF/TXT files.
- Large raw data: `.pyfrs`, `.pyfrm`, `wall-p.h5`, large `.npz`/`.dat`.
- Logs, `build/`, `dist/`, `__pycache__/`, backups.
- Copyrighted paper PDFs/translations and personal absolute paths.

### Known limitations

- Single-mode, lumped-parameter dynamics; no spatial mode shape.
- Effective `Q`, `St`, `phi`; absolute amplitude requires calibration.
- The built-in `LIU_EXP_D120` points are approximate digitizations of
  Fig. 14(a), not raw measurements; generated comparison files are not shipped.
- Not all modules have independent quantitative validation in this release.
