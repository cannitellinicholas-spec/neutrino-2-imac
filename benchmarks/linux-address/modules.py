"""Install only the pinned modules from the two runtime build directories."""
import hashlib
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
if len(sys.argv) != 3:
    raise SystemExit("usage: python3 modules.py BASE_SPV_DIR CANDIDATE_SPV_DIR")
sources = {"base": Path(sys.argv[1]), "candidate": Path(sys.argv[2])}
verified = {}
for row in (root/"modules.sha256").read_text().splitlines():
    digest, file = row.split()
    arm, name = file.split("_", 1)
    if name not in ("mul_mat_id_tb.spv", "mul_mat_id_tb_rot.spv"):
        raise ValueError("unexpected shader name")
    blob = (sources[arm]/name).read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("SPIR-V hash mismatch for "+file)
    verified[root/file] = blob
if len(verified) != 4:
    raise ValueError("expected four distinct modules")
for path, blob in verified.items():
    if not path.exists():
        with path.open("xb") as out:
            out.write(blob)
    if path.is_symlink() or path.read_bytes() != blob:
        raise ValueError("destination mismatch for "+path.name)
    print(path.name, "verified")
