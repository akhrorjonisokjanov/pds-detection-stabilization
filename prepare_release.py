r"""
Collect the files that exist only on the experiment PC into this repository.

Run once on the PC where the experiments were run:
    python prepare_release.py C:\tqm

It
  1. copies seq_nms.py and pds_v15_summary.json from C:\tqm into experiments/ and results/,
  2. packs C:\tqm\pds_v3_cache and C:\tqm\pds_v8_cache into release/pds_cache.zip
     (upload this zip as a GitHub release asset; it is too large for the repository itself),
  3. writes release/pds_cache_sha256.txt with the SHA-256 of every cached file and of the zip.
"""
import hashlib
import os
import shutil
import sys
import zipfile

SRC = sys.argv[1] if len(sys.argv) > 1 else r"C:\tqm"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "release")
os.makedirs(OUT, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# 1. single files
for name, dst in [("seq_nms.py", "experiments"), ("pds_v15_summary.json", "results")]:
    p = os.path.join(SRC, name)
    if os.path.exists(p):
        shutil.copy2(p, os.path.join(HERE, dst, name))
        print("copied", name)
    else:
        print("NOT FOUND (please copy by hand):", p)

# 2. + 3. caches
lines, n = [], 0
zpath = os.path.join(OUT, "pds_cache.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for folder in ("pds_v3_cache", "pds_v8_cache"):
        d = os.path.join(SRC, folder)
        if not os.path.isdir(d):
            print("NOT FOUND:", d)
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".pkl"):
                continue
            p = os.path.join(d, name)
            z.write(p, f"{folder}/{name}")
            lines.append(f"{sha256(p)}  {folder}/{name}")
            n += 1
lines.append(f"{sha256(zpath)}  pds_cache.zip")
with open(os.path.join(OUT, "pds_cache_sha256.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"{n} cache files -> {zpath} ({os.path.getsize(zpath) / 2**20:.1f} MB)")
print("pds_v3_cache should hold 22 files (2 detectors x 11 sequences).")
