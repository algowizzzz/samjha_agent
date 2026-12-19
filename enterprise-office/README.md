# enterpriseOffice (DocForge / Consilium Docs) — offline prerequisites

enterpriseOffice needs exactly one thing that is not in its own repository: **Node.js 22.5+**.
Every npm package (496 tarballs, Windows x64 and Linux x64) is already vendored in
`algowizzzz/enterpriseOffice` under `vendor/npm`, and storage is Node's built-in SQLite,
so there is nothing to compile and no database server to install.

| File | For |
|---|---|
| `node/node-v22.24.0-x64.msi` | Windows x64, normal install (needs admin) |
| `node/node-v22.24.0-win-x64.zip` | Windows x64, no-admin: unzip and add the folder to PATH |
| `node/node-v22.24.0-linux-x64.tar.xz` | Linux x64 |
| `node/SHA256SUMS` | nodejs.org's own checksums for the three files |

## Windows (PowerShell)
```powershell
# install node\node-v22.24.0-x64.msi, or unzip the .zip and add it to PATH
git clone https://github.com/algowizzzz/enterpriseOffice
cd enterpriseOffice
node --version                        # v22.24.0
node scripts/offline-install.mjs      # installs from vendor/npm, no registry
npm run build                         # npm.cmd if script policy blocks npm
npm start
```

## Linux
```bash
sha256sum -c node/SHA256SUMS
sudo tar -xJf node/node-v22.24.0-linux-x64.tar.xz -C /opt
export PATH=/opt/node-v22.24.0-linux-x64/bin:$PATH
git clone https://github.com/algowizzzz/enterpriseOffice && cd enterpriseOffice
node scripts/offline-install.mjs && npm run build
DOCFORGE_HOST=127.0.0.1 DOCFORGE_ADMIN_PASSWORD='Choose-A-Strong-One-1' npm start
```

Optional, not needed to run the app (per the project's deploy guide): LibreOffice (PDF
export, paused), Playwright + Chromium (browser walkthrough tests), Python (rebuilding
the guide's HTML; a standalone Python 3.13 is in `linux/installers/`).
