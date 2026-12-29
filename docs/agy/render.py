"""Rebuild or verify the public crosswalk. No model, network, or system commands."""
import argparse, collections, csv, io, json, re, sys, statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scan, check_address
from scan import HERE,ensure,sha
def jsontext(obj):return json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n'
def load(n):return json.loads((HERE/n).read_bytes())
def load_decisions():
    d={}
    for line in (HERE/'decisions.txt').read_text().splitlines():
        k,action,file,evidence,test=line.split('|')
        ident='N2-'+k
        ensure(ident not in d and len(evidence)>50 and len(test)>35 and action in {'Keep','Superseded','Reject','Exclude','Test only','Separate','Candidate'},ident)
        d[ident]=dict(decision=action,source=file,finding=evidence,check=test)
    return d
def sources(r,g,keys):
    files={k:f'{k}/README.md' for k in keys}
    for k in ('kv-attribution','kv-quality','kv-lifetime','route-study'):files[k]=k+'/result.md'
    files.update(address='release/coverage/address.json',rotation='build/b3/src/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_id_tb_rot.comp',**{'stage-launcher':'stage-launcher/deliverable/README.md'},fleet='release/guide.txt',blocked='../Neutrino-2/planning/Neutrino-2-Neon-100/Do-not-retry.md',
                 architecture='repo/docs/RDNA1-5500XT-ARCHITECTURE.md',bench='repo/docs/BENCHMARKS.md',display='repo/tools/display_smoothness_probe.py',timing='radeon-timing/results.json',
                 repeat='radeon-timing/replication.json',host='driver/host.json',model='build/b3/src/src/llama-model.cpp',draft='build/b3/src/common/speculative.cpp',
                 vulkan='build/b3/src/ggml/src/ggml-vulkan/ggml-vulkan.cpp',tb='build/b3/src/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_id_tb.comp',
                 grader='Grok Build/neutrino-2 grok 7/n2-247-grader/RESULT.md',quality='Grok Build/agy-50b-eval/10-quality-guards.md')
    def ref(f):
        if f.startswith('repo/'):return g.parents[1]/f
        if f.startswith('Grok Build/'):return g/f[11:]
        return r/f
    def content(alias): return scan.read(ref(files[alias]))
    def js(alias):return json.loads(content(alias))
    t=js('host')['topology']
    ensure(t['distinct_entries']==1 and t['NumSE']*t['NumSH']*t['NumCUPerSH']==t['physical_cu']==24,'CU count')
    live=content('vulkan'); helper=live[live.index('uint64_t ggml_vk_get_node_flops('):][:2000]
    ensure(re.search(r'if \(node->op == GGML_OP_MUL_MAT_ID_TB\) \{[^}]*return 0;',helper),'FLOP accounting')
    ensure('device->shader_core_count = 24;' in live and '0x7340' in live,'fallback')
    ensure('grouped    = n_tokens > 1;' in live and 'n_groups = n_used*n_tokens;' in live,'dispatch')
    ensure('group / p.n_used' in content('tb') and 'gl_WorkGroupID.x / p.n_b' in content('rotation'),'source addressing')
    ensure('atomicMax(' not in content('rotation') and '128.0*float(NH)' in content('rotation'),'rotation')
    layer=content('model')
    ensure(layer.index('llm->build_layer_inp_dev();')<layer.index('llm->build_logits();'),'layer ordering')
    ensure('DSpark draft has no confidence head' in content('draft'),'DSpark')
    ensure('5/9' in content('kv-quality') and '6/9' in content('kv-quality') and 'impossible' in content('grader'),'grading')
    ensure('no retroactive pass' in content('quality'),'correction')
    timings={}
    for key in ('timing','repeat'):
        timing=js(key)
        rot={name:row for name,row in timing.items() if name.startswith('rotation-')}
        ensure(len(rot)==6 and all(statistics.median(v['paired_deltas_pct'])==v['paired_median_pct']>0 for v in rot.values()),'rotation comparison')
        timings[key]={k:round(v['paired_median_pct'],4) for k,v in rot.items()}
    return dict(sources={key:dict(file=f,sha256=sha(ref(f))) for key,f in files.items()},observations=dict(physical_cu=t['physical_cu'],rotation_slowdown_pct=timings))
def verify(rows,checks,d):
    ids={f'N2-{i:03}' for i in range(1,263)}
    ensure(len(rows)==len(ids) and {x['id'] for x in rows}==ids,'inventory IDs')
    counts=collections.Counter(x['coverage'] for x in rows)
    ensure(counts=={'reviewed':125,'index only':111,'reference only':26} and {**counts,'off_assignment':137}==checks['counts'],'coverage counts')
    ensure(set(d)=={v['id'] for v in rows if v['batch'] is None},'decision IDs')
    ensure(len(set(v['check'] for v in d.values()))==len(d)==len(set(v['finding'] for v in d.values())),'reused decision')
    sessions={'25':{'G3'},'50A':{'G2','G8'},'50B':{'G7','Repo'},None:set()}
    for item in rows:
        batch=item['batch']
        ensure(set(item['groks'])==sessions[batch] and bool(item['groks'])==(item['coverage']=='reviewed'),'wrong session')
        ensure(bool(item['other_references'])==(item['coverage']=='reference only'),'reference mismatch')
        ensure(all(a['row']>0 and a['source'] for a in [*item['groks'].values(),*item['other_references']]),'source location')
    ensure(check_address.check()==load('address.json'),'address check')
def render(rows,checks,d,proof):
    verify(rows,checks,d)
    counts=collections.Counter(x['decision'] for x in d.values())
    sources=proof['sources']
    lines=['# Neutrino-2 iMac · AGY review for v12.5','',
    '**137 of 262 ideas lacked a dedicated Grok verdict.** All 137 received a separate source or evidence review here. Of these, 111 had no explicit ID outside copied indexes and instructions, and 26 appeared as context or exclusions. This is a record of decisions. Individual tests are identified separately.','',
    'The five sessions delivered 225 verdicts on 125 unique IDs. Grok 3 covered 25. Grok 2 and 8 each reviewed the same 50A. Grok 7 and the repository session each reviewed the same 50B. The second Grok 3 folder is the working copy of its assignment. Six late attention and KV decisions use the corrected repository table.','',
    '### How coverage was counted','',
    'The [full crosswalk](crosswalk.json) keeps original status, owner, batch, verdict source and line. The [source checks](source-checks.json) pin the inputs. The scan expands explicit numeric ID ranges and skips binary blobs and symlinks. The Grok 7 inventory lists all 262 ideas and explicitly describes itself as extraction. That index and copies of the original do-not-retry list carry no review credit.','',
    '“Index only” means no further explicit ID was found. A related concept can still appear without an ID. For example, the Grok 7 launcher fixture addresses parallel-slot overrides relevant to N2-204, and the topology estimate in Grok 8 overlaps N2-124. The grader work on N2-247 informs N2-241 and N2-245. A reference to an excluded range does not establish a new implementation.','',
    '### Release decisions','',
    'The [137-row CSV](off-assignment.csv) contains a separate finding and check for each ID. “Keep” preserves existing behavior. “Superseded” identifies an obsolete route. “Reject” records an adverse result or unacceptable trade-off. “Exclude” covers a safety, resource or scope constraint. “Separate” belongs to a different runtime or operating environment. “Test only” has insufficient evidence for a default. “Candidate” identifies work proposed for integration. Consult the release manifest for what actually shipped.','',
    ' · '.join(f'**{n}** {a.lower()}' for a,n in sorted(counts.items())),'',
    '- **N2-070 and N2-098** address expert indexing and rotation strides. The [integer model](address.json) matched 1,369,644 address evaluations including fallback cases. These are arithmetic checks, without shader execution, physical memory or speed claims.',
    '- **N2-241 and N2-245** cover readiness and evaluation. A bad reference condition makes one historical coding item unscorable. The matched nine-case sensitivity is 5/9 versus 6/9 at 29.772 versus 27.602 tokens/s. No missing historical answer is credited. Two shader arrays with 12 compute units each give 24 on the observed iMac.',
    '- **N2-262** corrects the interpretation of submit accounting. Trellis multiplication contributes zero to that FLOP counter. The initial threshold is not a fixed per-submit ceiling.',
    '- **N2-099** stays off. Both saved Radeon windows show positive paired median time changes for all six rotation shapes. The [source evidence](evidence.json) preserves those deltas.','',
    '### Item-by-item findings','',
    'Each check describes how to decide a regression or open question. Checks listed here are not counts of new benchmark runs. The AGY column links the inventory line to the primary assignment. Evidence keys resolve to the hashed paths in [evidence.json](evidence.json), which are relative to the original workspace unless prefixed by repo or Grok Build.','']
    table=io.StringIO()
    writer=csv.writer(table,lineterminator='\n')
    writer.writerow(['id','owner','inventory_line','idea','grok_coverage','historical_status','reconsider','decision','finding','check','evidence','grok_references'])
    group=None
    for x in rows:
        if x['id'] not in d:continue
        k=x['id']; item=d[k]
        category=next(name for cap,name in [(53,'Base runtime and dispatch'),(118,'Projection, expert and controller paths'),(188,'Driver, memory, drafting and attention'),(234,'Placement, system limits and companion work'),(262,'Service, validation and build tooling')] if int(k[3:])<=cap)
        if group!=category:
            lines+=['#### '+category,'','| AGY | Idea | Decision | Evidence and risk | Regression or next check | Source |','|---|---|---|---|---|---|']
            group=category
        alias=item['source']
        title=x['title'].replace('|','\\|').replace('<','&lt;')
        lines.append(f"| {k} · {x['owner']} · L{x['inventory_line']} | {title} | {item['decision']} | {item['finding']} | {item['check']} | {alias} |")
        cite=' / '.join(q['source']+'#L'+str(q['row']) for q in x['other_references'])
        cells=[k,x['owner'],x['inventory_line'],x['title'],x['coverage'],x['original_status'],x['reconsider'],item['decision'],item['finding'],item['check'],sources[alias]['file'],cite]
        writer.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v for v in cells])
    lines+=['','### Reproduction','',
    'Run `python3 -I -S -B render.py --check` in this folder for the public consistency and arithmetic checks. With the original archive available, add `--next /path/to/work/next --grok "/path/to/Grok Build"` to re-read the 100 brief hashes, AGY inventory, individual handoffs, combined archive, all five verdict sources and the supporting evidence. The source checks require the original workspace snapshot. The public check runs without it.','']
    return {'README.md':'\n'.join(lines),'off-assignment.csv':table.getvalue()}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--next',type=Path)
    p.add_argument('--grok',type=Path)
    a=p.parse_args()
    ensure(bool(a.next)==bool(a.grok),'supply both roots')
    rows=load('crosswalk.json'); checks=load('source-checks.json')
    d=load_decisions()
    if a.next:
        fresh=scan.collect(a.next,a.grok)
        ensure(fresh==(rows,checks),'source scan differs')
        proof=sources(a.next,a.grok,{v['source'] for v in d.values()})
        if a.check:ensure(proof==load('evidence.json'),'source evidence differs')
        else:scan.save('evidence.json',proof)
    else:proof=load('evidence.json')
    outputs=render(rows,checks,d,proof)
    for filename,text in outputs.items():
        f=HERE/filename
        if a.check:ensure(f.read_text()==text,filename+' differs')
        else:f.write_text(text)
    print('PASS',len(rows),'ideas',len(d),'new decisions',dict(collections.Counter(x['decision'] for x in d.values())))
