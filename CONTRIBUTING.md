# Contributing

Thanks for considering a contribution.

## Issues

Please include:

- module and entry point;
- Python version and OS;
- the command you ran;
- the full traceback;
- a minimal, non-confidential data sample if the issue is data-dependent.

## Pull requests

1. Fork the repository and create a branch.
2. Keep changes focused; do not reformat unrelated code.
3. Run the available self-tests:
   ```powershell
   python scripts\run_selftests.py
   ```
4. Update the relevant `README.txt` / `docs/` page if behavior changes.
5. Add a short note to `CHANGELOG.md`.

## Data policy

Do **not** commit:

- `.pyfrs`, `.pyfrm`, `wall-p.h5`, large `.npz/.dat/.vtu` files;
- unpublished experimental data without permission;
- personal paths, user names, machine names, API keys, or credentials;
- copyrighted paper PDFs or translations.

Use small synthetic or already-public data for tests, or Git LFS / an
external data archive for large files.

## License of contributions

By contributing, you agree that your contribution is licensed under the
repository's MIT License (or the license that replaces it before release).
