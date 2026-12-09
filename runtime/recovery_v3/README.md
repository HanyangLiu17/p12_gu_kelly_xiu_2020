# Recovery v3 source distribution

This directory contains the reviewed acceleration v2, overnight helpers and
Recovery v3 sources. `manifest.json` pins every payload file and 27 original
source files. Source snapshots live under `files/`; the repository entry point
is `scripts/recovery_v3.py`.

Existing Midway copies were installed outside Git. Tracking those same paths
would make `git pull --ff-only` reject the existing untracked files, even when
their contents match. Keeping the payload here makes the Git update additive.
The entry point validates all files before adding any missing canonical copy.
Existing canonical sources and completed outputs are retained; a differing
source stops installation for review.

From the existing Midway project directory:

```bash
git pull --ff-only
"$HOME/.venvs/p12/bin/python" scripts/recovery_v3.py --start
"$HOME/.venvs/p12/bin/python" scripts/recovery_v3.py --status
```

`--check` is a read-only compatibility check. `--install-only` stages missing
helpers without submitting jobs and is used by CI. `--start` reuses recorded
neural recovery intents, checks CPU/GPU resource requests, then requests the
same bounded recovery controllers as the original v3 installer. Their own
shared locks and case receipts continue to govern scheduling and completion.

`RECOVERY_V3_STARTED` confirms controller startup; Slurm allocation and the two
empirical neural pilots are checked separately. `RECOVERY_CHECK_REQUIRED`
requires reading the reported error or saved controller logs before retrying.
The standalone downloaded installer is no longer needed for this Git route.

The original package reference is recovery commit `a8ceb8f` from the earlier
execution environment. The neural kernel and its focused tests were recovered
with SHA-256 verification; other source texts were recovered from their
chronological file diffs and cross-checked against final recorded file reads.
All 27 acceleration-v2 legacy hashes matched this checkout's Git blobs.

The Git route passed 246 local project checks. A separate retained Git fixture
replayed the real `3967a1f` source revision with the installed v2 and overnight
files, pulled this namespace delivery, and added the missing helpers. All 39
existing source/output-fixture files were preserved byte for byte. Those are
delivery checks; no Midway recovery controller was started by this validation.

Scientific conventions and numerical solver identities are described in
[RECOVERY_V3.md](files/RECOVERY_V3.md) and the deployed acceleration-v2
[implementation notes](files/ACCELERATION.md). This delivery change does not certify
empirical completion or guarantee the December 10 deadline.
