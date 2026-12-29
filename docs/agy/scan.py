"""Usage: python3 -B scan.py --next /path/to/work/next --grok '/path/to/Grok Build'."""
from pathlib import Path
import collections, json, re, hashlib, zipfile, argparse
HERE=Path(__file__).resolve().parent
def ensure(cond,why):
    if not cond: raise ValueError(why)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    ensure(p.is_file() and not p.is_symlink(),p.name)
    return p.read_text()
def save(name,obj):
    raw=json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n'
    ensure(not re.search(r'/(?:Users|Volumes|home)/|localhost|[a-zA-Z0-9._-]+@[a-zA-Z0-9-]+[.]',raw), 'private path or identifier')
    (HERE/name).write_text(raw)
def collect(r,g):
    reg=json.loads(read(r/'stage/progress.json'))
    src=r.parent/'Neutrino-2/planning'
    agy=src/'NEUTRINO2-ARCHAEOLOGY-INVENTORY.md'
    manifest=src/'Neutrino-2-Neon-100/manifest.json'
    for p in (agy,manifest):ensure(sha(p)==reg['source_sha256'][p.name],'AGY register mismatch')
    roster=json.loads(read(manifest))
    ensure(len(roster['assignments'])==100,'brief count')
    for a in roster['assignments']:ensure(sha(manifest.parent/a['brief'])==a['sha256'],a['id'])
    allids={f'N2-{i:03d}' for i in range(1,263)}
    ensure(set(roster['owner_by_record'])==set(reg['records'])==allids,'inventory IDs')
    lines=read(agy).splitlines()
    batches={}
    out=r.parents[1]/'outputs'
    with zipfile.ZipFile(out/'Neutrino-2-AGY-125.zip') as z:
        ensure(z.testzip() is None,'125 archive CRC')
        for b,count in [('25',25),('50A',50),('50B',50)]:
            data=z.read(b+'/selection.json')
            with zipfile.ZipFile(out/f'Neutrino-2-AGY-{b}.zip') as batch:
                ensure(data==batch.read('selection.json'),b+' archive selection')
            items=json.loads(data)
            ensure(len(items)==count,b+' size')
            for item in items:
                k=item['id']
                ensure(k not in batches and item['owner']==roster['owner_by_record'][k],k+' duplicate or owner')
                batches[k]=b
    scopes={'G2':'50A','G3':'25','G7':'50B','G8':'50A','Repo':'50B'}
    sources={'G2':'neutrino-2 grok 2/verdicts.json','G3':'neutrino-2 grok 3/RANKING.md',
             'G7':'neutrino-2 grok 7/EVALUATION.md','G8':'neutrino-2 Grok 8/VERDICTS.md',
             'Repo':'agy-50b-eval/13-reconcile-grok7.md'}
    rec14='agy-50b-eval/14-coverage-after-09.md'
    docs={s.split('/')[0]:n for n,s in sources.items()}
    trace=collections.defaultdict(dict)
    for session,path in sources.items():
        raw=read(g/path)
        expected={k for k,v in batches.items() if v==scopes[session]}
        if session=='G2':rows=[(d['id'],d['bucket'],i) for i,d in enumerate(json.loads(raw),2)]
        else:
            rows=[]
            for i,line in enumerate(raw.splitlines(),1):
                if not line.startswith('| '):continue
                cols=[v.strip() for v in line.split('|')[1:-1]]
                if not cols:continue
                if session in ('G3','G8') and len(cols)>2 and cols[0].isdigit() and re.fullmatch('N2-[0-9]{3}',cols[1]):
                    rows.append((cols[1],cols[2],i))
                elif session=='G7' and re.fullmatch('N2-[0-9]{3}',cols[0]):rows.append((cols[0],cols[2],i))
                elif session=='Repo' and re.fullmatch('N2-[0-9]{3}',cols[0]) and len(cols)>=6:rows.append((cols[0],cols[3],i))
        ensure(len(rows)==len(expected) and {k for k,_,_ in rows}==expected,session+' verdicts')
        for k,v,i in rows:
            ensure(k in raw.splitlines()[i-1],k+' source line')
            trace[k][session]=dict(row=i,source=path,verdict=v.replace('**','').strip() or 'see row')
    corrected=set()
    for i,line in enumerate(read(g/rec14).splitlines(),1):
        if re.match(r'^\| N2-\d{3} \|',line):
            cols=[v.strip() for v in line.split('|')[1:-1]]
            k=cols[0]
            trace[k]['Repo']=dict(row=i,source=rec14,verdict=cols[3].replace('**',''))
            corrected.add(k)
    ensure(corrected=={'N2-187','N2-189','N2-190','N2-191','N2-192','N2-256'},'reconciliation corrections')
    catalog='neutrino-2 grok 7/source-catalog/CATALOG.json'
    entries=json.loads(read(g/catalog))
    ensure(len(entries)==262 and {c['id'] for c in entries}==allids,'source index')
    ensure('Nothing was implemented.' in read((g/catalog).with_name('REPORT.md')),'catalog scope')
    index_only={catalog,'neutrino-2 grok 7/source-catalog/REPORT.md','neutrino-2 grok 3/evidence/Do-not-retry.md'}
    if (g/'grok-agy25').is_dir():
        docs['grok-agy25']='G3'
        index_only.add('grok-agy25/Do-not-retry.md')
        ensure({v.stem for v in (g/'grok-agy25/verdicts').glob('*.md')}=={k for k in batches if batches[k]=='25'},'duplicate G3 workspace')
    only=allids-set(batches)
    indirect=collections.defaultdict(list)
    scanned=collections.Counter()
    gid=re.compile(r'(?<![A-Za-z0-9])N2-(\d{3})(?!\d)(?:\s*(?:\.\.|–|—|through|to)\s*(?:N2-)?(\d{3})(?!\d))?',re.I)
    for f in sorted(g.rglob('*')):
        if f.is_symlink():
            scanned['symlink']+=1
            continue
        if not f.is_file():continue
        name=f.relative_to(g).as_posix()
        if name in index_only:
            scanned['copied_inventory']+=1
            continue
        raw=f.read_bytes()
        if b'\0' in raw:
            scanned['binary']+=1
            continue
        scanned['text']+=1
        for n,line in enumerate(raw.decode('utf8',errors='replace').splitlines(),1):
            for m in gid.finditer(line):
                first,last=int(m[1]),int(m[2] or m[1])
                ensure(1<=first<=last<=262,'bad ID range in '+name)
                for num in range(first,last+1):
                    k=f'N2-{num:03d}'
                    if k not in only:continue
                    indirect[k].append(dict(source=name,row=n,range=first!=last))
    ensure(set(docs)=={p.name for p in g.iterdir() if p.is_dir()},'missing Grok session')
    rows=[]
    for k,d in sorted(reg['records'].items()):
        num=d['historical_line']
        ensure(lines[num-1].startswith('| **'+k+':**') and d['owner']==roster['owner_by_record'][k],k+' inventory')
        his=d['historical']
        title=his['idea'].split('** ',1)[-1]
        title=re.sub(r'/Volumes[/][^ /]+','external',title)
        title=re.sub(r'~/Library/Application Support/[^/]+/neutrino2/','Application Support',title)
        title=re.sub(r'ai[.][^. ]+[.]neutrino2-imac','managed Neutrino-2 service',title)
        title=re.sub(r'127[.]0[.]0[.]1:[0-9]+','local API',title)
        title=re.sub(r'[a-zA-Z0-9_]+-local-ai','managed service',title)
        title=title.replace(';',',')
        if k in trace: status='reviewed'
        elif k in indirect:status='reference only'
        else:status='index only'
        rows.append(dict(id=k,title=title,inventory_line=num,owner=d['owner'],batch=batches.get(k),
                         coverage=status,groks=trace[k],other_references=indirect[k],
                         original_status=his['implemented'],reconsider=his['reconsider'].startswith('Yes')))
    ensure(sum(len(v['groks']) for v in rows)==225,'verdict count')
    counts=collections.Counter(v['coverage'] for v in rows)
    counts['off_assignment']=len(only)
    checks={'hashes':{name:sha(g/name) for name in [*sources.values(),rec14,*sorted(index_only)]},
            'register':reg['source_sha256'],'scanned':dict(scanned),'counts':dict(counts)}
    print(checks['scanned'],checks['counts'])
    print('Reference only:',','.join(x['id'][3:] for x in rows if x['coverage']=='reference only'))
    return rows,checks
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--next',type=Path,default=HERE.parents[1])
    p.add_argument('--grok',type=Path,required=True)
    a=p.parse_args()
    rows,checks=collect(a.next,a.grok)
    save('crosswalk.json',rows)
    save('source-checks.json',checks)
