Vendored unmodified from https://github.com/JonathonLuiten/TrackEval
commit 12c8791b303e0a0b50f753af204249e622d0281a (2022-11-29), MIT licence.
Only the `trackeval/` package and LICENSE are copied. The removed numpy
aliases (np.float/np.int/np.bool) are restored at import time by
`sdb/evaluate.py`, not by editing this code.
