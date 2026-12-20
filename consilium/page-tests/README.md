# Consilium page tests (vitest 5.0.1 + jsdom 26.1.0), Windows x64, offline

Built with `npm install --os=win32 --cpu=x64`, so the Windows native pieces (rolldown, lightningcss) are the right ones.
77 packages. The same lock ran a vitest + jsdom test on Linux.

Either, from the project folder that runs the page tests (Node 22 at C:\node22):

1. Unzip `node_modules-win32-x64.zip` there (it holds a `node_modules` folder), or merge it into the existing one.
2. Or use the offline cache with your own package.json (it must ask for vitest 5.0.1 and jsdom 26.1.0):

       powershell Expand-Archive npm-cache.zip C:\npm-offline-cache
       npm install --offline --cache C:\npm-offline-cache

Then: `npx vitest run`.

Browser journeys: `greenlet-3.5.6-cp311-cp311-win_amd64.whl` (plus playwright 1.66.1 and pyee 13.0.1) are in `wheels\`:

    py -3.11 -m pip install --no-index --find-links <samjha_agent>\wheels playwright==1.66.1

Use the installed Edge: `p.chromium.launch(channel="msedge")`.
