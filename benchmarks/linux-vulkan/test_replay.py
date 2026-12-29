from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replay
count=0
for f in sorted((replay.ROOT/'logs').glob('*.txt')):
    kind=f.stem.split('-')[1]
    blob=f.read_bytes()
    replay.parse(blob,kind)
    lines=blob.splitlines(keepends=True)
    bad=[blob+b'extra\n',blob[:-1],blob.replace(b'llvmpipe',b'Radeon'),blob.replace(b'failures=0',b'failures=1'),
         blob.replace(b' 1 0 0 ',b' 1 0 1 ',1),blob.replace(b'full_checks=56',b'full_checks=55'),blob.replace(b'groups32=',b'groups32=1',1),
         blob.replace(lines[3].split()[-1],b'0',1),blob.replace(b' 1 1 1 ',b' 1 1 0 ',1)]
    bad.extend(b''.join(lines[:i]+lines[i+1:]) for i in range(len(lines)))
    for wrong in bad:
        if wrong==blob: raise ValueError('mutation missed')
        try:replay.parse(wrong,kind)
        except ValueError:count+=1
        else:raise ValueError('invalid log accepted')
if not count:raise ValueError('no traces')
print('Rejected',count,'altered logs')
