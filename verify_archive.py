"""Check the recovery snapshot without extracting it or importing simulation code."""
from pathlib import Path
from zipfile import ZipFile
import ast
import hashlib

archive = Path(__file__).with_name("simulation.zip")
if hashlib.sha256(archive.read_bytes()).hexdigest() != "b7e3229cb9cbd7fa472a2065914b05d935973d3e25494cda0482abef25bc468e":
    raise SystemExit("Archive differs from the reviewed recovery snapshot")
with ZipFile(archive) as z:
    files = z.namelist()
    if z.testzip() or len(set(files)) != len(files):
        raise SystemExit("Corrupt or duplicate entries")
    scripts = [f for f in files if f.endswith(".py")]
    for f in scripts:
        ast.parse(z.read(f), filename=f)
    print(f"Verified {len(files)} files and parsed {len(scripts)} Python sources")
