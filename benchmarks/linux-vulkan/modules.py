"""Copy exact shader modules produced by a matching GGML Vulkan build."""
import hashlib
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
def install(src):
    pins=json.loads((root/'modules.json').read_text())
    inputs={}
    for short,full in [('count','count_experts.spv'),('tb','mul_mat_id_tb.spv')]:
        blob=(src/full).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=pins[short]['sha256']:
            raise ValueError('shader digest mismatch in '+full)
        inputs[root/(short+'.spv')]=blob
    for dest,blob in inputs.items():
        if not dest.exists():
            with dest.open('xb') as out:out.write(blob)
        if dest.is_symlink() or dest.read_bytes()!=blob:
            raise ValueError('unexpected file '+str(dest))
        print(dest.name,len(blob),'bytes verified')
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: python3 modules.py /path/to/vulkan-shaders.spv')
    install(Path(sys.argv[1]))
