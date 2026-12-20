Drishti platform i11.3: Python wheels for linux-x64, Python 3.13

What it is: every wheel the Drishti console needs on this platform (manylinux2014_x86_64, manylinux_2_17_x86_64, manylinux_2_28_x86_64) and CPython 3.13,
downloaded from PyPI as binary wheels, plus the pinned Drishti Lake wheel (drishti_lake-0.10.0-py3-none-any.whl) and its dependencies.
Nothing needs a compiler or the network.

How to use (on the offline machine, from the unzipped source bundle):
    py tools\drishti.py setup --system --wheels <this zip or the folder you unzipped it to>
    (Linux and macOS: python3 tools/drishti.py setup --system --wheels <zip or folder>)

The pack carries two requirement files, and setup installs both: requirements.txt (the console, with the Lake wheel) and python.lock
(the server's compute lock: numpy, pandas, pyarrow, scipy ..., checked against the system interpreter before any Python run).
They were resolved together, so they agree.

Or by hand, into any Python 3.13 (python.lock first: it is hash-checked, so pip takes it on its own):
    python -m pip install --no-index --find-links <folder> -r python.lock
    python -m pip install --no-index --find-links <folder> drishti_lake==0.10.0 -r requirements.txt

Wheels: 47. Each file's SHA-256 is in SHA256SUMS.
