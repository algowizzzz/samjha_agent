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

## PostgreSQL 16 and Redis (included)

| File | What | Source |
|---|---|---|
| `windows/postgresql-16.16.0-x86_64-pc-windows-msvc.zip` | portable PostgreSQL 16.16, no installer | theseus-rs/postgresql-binaries (checksum matches theirs) |
| `windows/Redis-8.12.2-Windows-x64-msys2-with-Service.zip` | Redis 8.12.2 for Windows, can run as a service | redis-windows/redis-windows (community build) |
| `linux/postgresql-16.16.0-x86_64-unknown-linux-gnu.tar.gz` | portable PostgreSQL 16.16; needs glibc 2.34+ (RHEL 9, Ubuntu 22.04+) | theseus-rs/postgresql-binaries (checksum matches theirs) |
| `linux/redis-8.12.2-x86_64-linux-static.tar.gz` | Redis 8.12.2, fully static (any x86_64 Linux) | built from redis/redis 8.12.2 source with musl |

These are community builds, not the vendors' own installers. Check they are allowed where you install them.

Windows, start both (PowerShell):

```powershell
Expand-Archive postgresql-16.16.0-x86_64-pc-windows-msvc.zip C:\pgsql
$pg = "C:\pgsql\postgresql-16.16.0-x86_64-pc-windows-msvc\bin"
& "$pg\initdb.exe" -D C:\pgsql\data -U postgres -A scram-sha-256 -W     # asks for the postgres password
& "$pg\pg_ctl.exe" -D C:\pgsql\data -l C:\pgsql\log.txt start
Expand-Archive Redis-8.12.2-Windows-x64-msys2-with-Service.zip C:\redis
C:\redis\Redis-8.12.2-Windows-x64-msys2-with-Service\redis-server.exe    # or install RedisService.exe as a service (see its README.md)
```

Linux (as a normal user, not root):

```bash
tar -xzf postgresql-16.16.0-x86_64-unknown-linux-gnu.tar.gz -C ~/
PG=~/postgresql-16.16.0-x86_64-unknown-linux-gnu/bin
$PG/initdb -D ~/pgdata -U postgres -A scram-sha-256 -W && $PG/pg_ctl -D ~/pgdata -l ~/pg.log start
tar -xzf redis-8.12.2-x86_64-linux-static.tar.gz -C ~/ && ~/redis-8.12.2-x86_64-linux-static/redis-server --daemonize yes
```

Frappe uses two Redis databases on the one server: `redis://127.0.0.1:6379/0` (cache) and `/1` (queue).

See `docs/DEPLOYMENT.md` and `docs/RUNBOOK.md` in `enterprise-management-` for the full procedure.

Note: the Windows build needed one fix in a local copy of `deploy/make_bundle.py`. Its missing-dependency check
refused when one package (`colorama`, Windows-only) was needed by several others. The repository itself was not changed.
