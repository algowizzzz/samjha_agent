# Offline wheels — Windows (Python 3.12) and Linux (Python 3.13)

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

## wcr app

`wcr/` has its own lock (66 packages, exact pins from `wcr\requirements.txt`: dash 4.4.1,
pandas 3.0.6, duckdb 1.5.6, …). It shares the `wheels/` folder. Use a **separate venv**
from Agent + SAJHA, because the two pin different pandas/duckdb/plotly versions.

```bat
py -3.12 -m venv .venv-wcr
.venv-wcr\Scripts\activate
wcr\install.bat
```

## Linux (Python 3.13, x86_64) — `linux/`

Same apps rebuilt for Linux, plus a `data-core` set (numpy 2.5.3, pandas 3.0.6, pyarrow 26.0.1,
scipy 1.18.1, deltalake 1.6.6, arro3-core, pydantic 2.14.4 / pydantic-core 2.50.5,
cryptography 50.0.2, cffi, pyyaml, markupsafe, brotli, rpds-py, wrapt, deprecated).
Wheels are manylinux_2_28 or older: needs **glibc 2.28+** (RHEL/Rocky 8+, Ubuntu 20.04+, Debian 10+).
Agent + SAJHA keeps the same versions as the Windows set wherever a Linux wheel exists.

```bash
git clone --single-branch --branch windows-wheels --depth 1 https://github.com/algowizzzz/samjha_agent sajha-wheels
cd sajha-wheels
python3.13 -m venv .venv && source .venv/bin/activate
linux/install.sh agent-sajha     # or: wcr, data-core  (one venv per set)
```

| Set | Packages |
|---|---|
| `linux/agent-sajha` | 244 |
| `linux/wcr` | 66 |
| `linux/data-core` | 22 |

### Linux installers — `linux/installers/`

| File | What |
|---|---|
| `OpenJDK25U-jdk_x64_linux_hotspot_25.0.5.1_2.tar.gz.part-00/01` | Temurin **JDK 25** (25.0.5.1+2), split in 2 (GitHub's 100 MB limit) |
| `OpenJDK21U-jre_x64_linux_hotspot_21.0.13.1_2.tar.gz` | Temurin **JRE 21** (21.0.13.1+2) |
| `cpython-3.13.18+20261215-x86_64-unknown-linux-gnu-install_only.tar.gz` | Standalone **Python 3.13.18** (python-build-standalone) |

Checksums are the publishers' own (Adoptium API, python-build-standalone SHA256SUMS).

```bash
linux/installers/assemble-and-verify.sh          # rejoins JDK 25, verifies all three
mkdir -p ~/opt && cd ~/opt
tar xzf ~/sajha-wheels/linux/installers/OpenJDK25U-jdk_x64_linux_hotspot_25.0.5.1_2.tar.gz    # -> jdk-25.0.5.1+2/
tar xzf ~/sajha-wheels/linux/installers/OpenJDK21U-jre_x64_linux_hotspot_21.0.13.1_2.tar.gz   # -> jdk-21.0.13.1+2-jre/
tar xzf ~/sajha-wheels/linux/installers/cpython-3.13.18+20261215-x86_64-unknown-linux-gnu-install_only.tar.gz  # -> python/
export JAVA_HOME=~/opt/jdk-25.0.5.1+2 PATH=~/opt/jdk-25.0.5.1+2/bin:$PATH
~/opt/python/bin/python3.13 -m venv ~/sajha-wheels/.venv
```

## Windows installers and data-core — `windows/installers/`, `data-core/`

| File | What |
|---|---|
| `OpenJDK25U-jdk_x64_windows_hotspot_25.0.5.1_2.zip.part-00/01` | Temurin **JDK 25**, zip (no admin needed), split in 2 |
| `OpenJDK25U-jdk_x64_windows_hotspot_25.0.5.1_2.msi.part-00/01` | Temurin **JDK 25**, installer (admin), split in 2 |
| `OpenJDK21U-jre_x64_windows_hotspot_21.0.13.1_2.zip` / `.msi` | Temurin **JRE 21** |
| `cpython-3.12.16+20261215-x86_64-pc-windows-msvc-install_only.tar.gz` | Standalone **Python 3.12.16** (no admin; extract with `tar -xzf`) |

```powershell
cd windows\installers
powershell -ExecutionPolicy Bypass -File .\assemble-and-verify.ps1   # rejoins JDK 25, verifies all
```

`data-core\install.bat` installs the data-core set (numpy 2.5.3, pandas 3.0.6, pyarrow, deltalake, …)
for Windows Python 3.12 from the shared `wheels\` folder. Use its own venv.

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

## Consilium (Frappe, Windows and Linux)

Full offline bundles for Consilium (`algowizzzz/enterprise-management-`), with Python 3.11 and the PDF engine:
see [`consilium/README.md`](consilium/README.md).

## Drishti / riskgpt_analytics main app (Python 3.13, Java 21 JDK)

- `drishti/windows-py313/` and `drishti/linux-py313/`: every wheel for Drishti release i11.3 on Python 3.13 (47 wheels:
  numpy, pandas, pyarrow, scipy, PyYAML, fastapi, ... and the `drishti_lake-0.10.0` wheel built from source), plus
  `requirements.txt` (the console) and `python.lock` (the compute lock, hash-checked). Built with Drishti's own
  `make_wheels.py`; both files resolve offline. Use the folder as the wheels folder:

      py -3.13 -m pip install --no-index --find-links <this folder> -r python.lock
      py -3.13 -m pip install --no-index --find-links <this folder> -r requirements.txt

- Python 3.13 for Windows: `windows/installers/cpython-3.13.18+20261215-x86_64-pc-windows-msvc-install_only.tar.gz`
  (extract with `tar -xzf`, then use `python\python.exe`).
- Java 21 **JDK** (Temurin 21.0.13.1): `windows/installers/OpenJDK21U-jdk_x64_windows_hotspot_21.0.13.1_2.zip` / `.msi`
  and `linux/installers/OpenJDK21U-jdk_x64_linux_hotspot_21.0.13.1_2.tar.gz`, split into parts. Run
  `assemble-and-verify.ps1` (Windows) or `assemble-and-verify.sh` (Linux) in that folder to rejoin and check them.
- The server JAR is not here: it is built from the app's source with Maven (`mvnw`), which needs the Maven
  dependencies offline too.

## Full SAJHA / Digital Worker set (Windows, Python 3.12)

`sajha-full/` = the Agent + SAJHA list plus the packages Copilot found missing: pytest, respx, croniter,
python-pptx, PyMuPDF, PyPDF2, pywin32, mcp, defusedxml, yfinance, openbb, holidays, sqlglot, playwright.
373 packages, resolved with every existing Agent + SAJHA pin kept (duckdb stays 2.0.1; duckdb 1.5.6 is also in `wheels/`).
The lock resolves offline from `wheels/` alone. Install: `sajha-full\install.bat`.

Playwright's browser is not a wheel and is not included. On Windows, use the installed Edge instead:
`browser = p.chromium.launch(channel="msedge")`.
