"""Offline, deterministic replay. No Vulkan device, queue or network required."""
from pathlib import Path
from statistics import median
import hashlib, json, re, sys
ROOT=Path(__file__).resolve().parent
DIGESTS={'count':'d184a3d71ad8da8bb65237a87327f3e295b5299e7cdae0710949a78e33c61165',
         'tb':'5f2a78d20da08a08628e3d2f4cff1b1b0fe5ad3673caad8d1de6d19497a668b0'}
CASES={'eight':[(8,1152,'even'),(8,2304,'even')], 'down':[(16,1152,'even'),(16,1152,'skew')], 'gate':[(16,2304,'even'),(16,2304,'skew')]}
def check(ok,why):
    if not ok: raise ValueError(why)
def sha(f):
    check(f.is_file() and not f.is_symlink(),str(f))
    return hashlib.sha256(f.read_bytes()).hexdigest()
def parse(raw,kind):
    check(raw.endswith(b'\n') and b'\r' not in raw and len(raw)<100000,'bad payload')
    lines=raw.decode('ascii').split('\n')[:-1]
    check(len(lines)==21 and lines[:2]==[v+'  '+k+'.spv' for k,v in DIGESTS.items()],'shader hash or length')
    check(re.fullmatch(r'CPU driver llvmpipe \(LLVM [0-9.]+, [0-9]+ bits\)',lines[2]),'wrong device')
    cursor=3
    out={}
    for k,cols,route in CASES[kind]:
        key=f'T32-K{k}-C{cols}-{route}'
        pairs=[]
        for block in range(6):
            lead=block%2
            row=re.fullmatch(f'SAMPLE {key} 1 {block} {lead}'+r' ([1-9][0-9]{0,11})'*4,lines[cursor])
            check(row is not None, 'sample order, count or duration')
            cursor+=1
            t=list(map(int,row.groups()))
            check(max(t)<85*10**9,'timer overflow')
            pair=[(t[0]+t[3])/2,(t[1]+t[2])/2]
            if lead: pair.reverse()
            pairs.append(pair)
        check(lines[cursor]==f'CASE {key} groups32={k} groups8={40 if route=="skew" else 32}', 'routing geometry')
        cursor+=1
        delta=[100*(b/a-1) for a,b in pairs]
        out[key]={'a_ms':round(median(v[0] for v in pairs)/1e6,4),
                  'b_ms':round(median(v[1] for v in pairs)/1e6,4),
                  'median_paired_pct':round(median(delta),3),
                  'paired_pct':[round(d,3) for d in delta],
                  'b_faster':sum(b<a for a,b in pairs)}
    check(lines[cursor:]==['T078 PASS cases=2 mapped=1024 bit_equal_f32=1179648',
        'full_checks=56 float_words=33030144','paired=2 actual_dispatches=112 samples=12','failures=0'],'failed assertions or unexpected counters')
    return out
def replay(manifest):
    out={}
    seen=set()
    check({k:v['sha256'] for k,v in json.loads((ROOT/'modules.json').read_text()).items()}==DIGESTS,'changed module list')
    for s,d in manifest['source_inputs'].items():
        check(sha(ROOT/s)==d,'source drift '+s)
    check(set(manifest['source_inputs'])=={'compare.cpp','run.sh','tb.inc','timed.inc','module-pins.inc'},'source list')
    for r in manifest['runs']:
        key=r['name']
        check(re.fullmatch(r'(box|server)-(eight|down|gate)-[12]',key) and key not in seen,'run key')
        seen.add(key)
        host,shape,rep=key.split('-')
        check(r['cpu_id']==(31 if host=='box' else 19),'core')
        check(0<r['peak_cpu_c']<(85 if host=='box' else 80) and r['min_free_kib']>=4194304 and 0<r['seconds']<86,'resource guard')
        f=ROOT/'logs'/(key+'.txt')
        check(sha(f)==r['log_sha256'],'log mismatch')
        out[key]=parse(f.read_bytes(),shape)
    check(seen=={f'{h}-{s}-1' for h in ('box','server') for s in CASES},'unexpected measurement set')
    for field in ('driver_sha256','binary_sha256','compiler'):
        check(len({row[field] for row in manifest['runs']})==1,field+' mismatch')
    return out
if __name__=='__main__':
    result=replay(json.loads((ROOT/'evidence.json').read_text()))
    check(result==json.loads((ROOT/'results.json').read_text()),'summary mismatch')
    for key,cases in result.items():
        for case,v in cases.items():
            print(f"{key:16} {case:20} {v['a_ms']:9.3f} ms {v['b_ms']:9.3f} ms {v['median_paired_pct']:+7.2f}% {v['b_faster']}/6")
    print('Verified',len(result),'runs,',len(result)*12,'paired blocks and',len(result)*33030144,'float comparisons')
