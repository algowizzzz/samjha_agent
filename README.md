# Windows offline wheels — Agent + SAJHA (Python 3.12, win_amd64)

Orphan branch, no shared history with `main`. 243 wheels, ~373 MB, every package
plus all transitive dependencies, resolved for **Windows x64 / CPython 3.12**
(Windows-only deps like `colorama`, `tzdata`, `pywin32` included; Linux-only ones like `uvloop` excluded).
Checked: offline resolution against `wheels/` alone reproduces `requirements.lock.txt` exactly.

## On the offline PC

```bat
git clone --single-branch --branch windows-wheels --depth 1 https://github.com/algowizzzz/samjha_agent sajha-wheels
cd sajha-wheels
py -3.12 -m venv .venv
.venv\Scripts\activate
install.bat
```

`--single-branch --depth 1` downloads only these wheels, not the app history.
Equivalent manual command:

```bat
python -m pip install --no-index --find-links wheels -r requirements.lock.txt
```

## Files
- `requirements.txt` — the direct packages (input)
- `requirements.lock.txt` — exact pinned set of all 243 packages (Windows resolution)
- `wheels/` — the `.whl` files
- `install.bat` — offline installer

Test-only packages (pytest, pytest-asyncio, pytest-playwright, respx) are not included.

## Regenerating (on any machine with internet)

```bash
uv pip compile requirements.txt --python-version 3.12 --python-platform x86_64-pc-windows-msvc \
  --only-binary :all: --no-header --no-annotate -o requirements.lock.txt
pip download --no-deps -d wheels --only-binary=:all: --python-version 3.12 \
  --platform win_amd64 --implementation cp --abi cp312 -r requirements.lock.txt
```
