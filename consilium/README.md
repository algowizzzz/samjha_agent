# Consilium: offline install bundles

Consilium (the Governance, Risk and Policy platform on Frappe v15 and PostgreSQL) lives in
`algowizzzz/enterprise-management-`. These bundles were built from its `main` (commit f19ca7a) with its own
`deploy/make_bundle.py`, against Frappe v15.121.0. Each bundle carries every Python wheel (151 on Windows,
150 on Linux, including Frappe itself, Frappe's PyPika fork, the Consilium app and its launcher), the prebuilt
front-end assets, the installer kit, the reference data and the help-assistant documents. The builder checked that
each bundle installs with no index (no network).

**Python must be 3.11.** Consilium's pinned set does not install on 3.12 or 3.13 (`hiredis==2.2.3` has no
3.12 wheel), so a standalone Python 3.11 is included for each platform.

## Windows (`windows/`)

| File | What |
|---|---|
| `consilium-win_amd64-py311.tar.gz.part-00..02` | the bundle, split for GitHub (186 MB together) |
| `cpython-3.11.18+...-x86_64-pc-windows-msvc-install_only.tar.gz` | Python 3.11, no installer needed |
| `wkhtmltox-0.12.6-1.msvc2015-win64.exe` | the PDF engine (official build with patched Qt) |

```powershell
cd windows
powershell -ExecutionPolicy Bypass -File .\assemble-and-verify.ps1     # rejoins the parts, checks SHA256
mkdir C:\py311; tar -xzf cpython-3.11.18+20261215-x86_64-pc-windows-msvc-install_only.tar.gz -C C:\py311
$env:PATH = "C:\py311\python;$env:PATH"; python --version                # 3.11.18
.\wkhtmltox-0.12.6-1.msvc2015-win64.exe                                    # install the PDF engine
tar -xzf consilium-win_amd64-py311.tar.gz
.\consilium-bundle\install\install.ps1 -Target C:\consilium -Site consilium.local -DbRootPassword <pg password>
```

## Linux x86_64 (`linux/`)

| File | What |
|---|---|
| `consilium-linux_x86_64-py311.tar.gz.part-00..03` | the bundle (270 MB together), including wkhtmltopdf as `.deb` (Ubuntu 22.04/24.04) and `.rpm` (RHEL 8/9) |
| `cpython-3.11.18+...-x86_64-unknown-linux-gnu-install_only.tar.gz` | Python 3.11 |

```bash
cd linux && ./assemble-and-verify.sh

tar -xzf consilium-linux_x86_64-py311.tar.gz
cp consilium-bundle/install/consilium.conf.example consilium.conf    # edit it
consilium-bundle/install/install.sh --config consilium.conf --bundle consilium-linux_x86_64-py311.tar.gz
```

## Not included (install separately, none are on GitHub)

- **PostgreSQL 13+ (16 recommended)**: the EDB installer on Windows, the distribution package on Linux.
- **Redis**: Memurai on Windows (there is no official Windows Redis), `redis-server` on Linux. Two databases on one
  server is enough (`/0` for the cache, `/1` for the queue).

See `docs/DEPLOYMENT.md` and `docs/RUNBOOK.md` in `enterprise-management-` for the full procedure.

Note: the Windows build needed one fix in a local copy of `deploy/make_bundle.py`. Its missing-dependency check
refused when one package (`colorama`, Windows-only) was needed by several others. The repository itself was not changed.
