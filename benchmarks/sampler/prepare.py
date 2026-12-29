"""Prepare a standalone CPU test from pinned, unmodified runtime sources and the server patch."""
from pathlib import Path
import json, hashlib, shutil, subprocess as sp, sys, os
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if not __debug__:raise RuntimeError
source=Path(sys.argv[1]).resolve(strict=True)
patch=Path(sys.argv[2]).resolve(strict=True)
target=Path(sys.argv[3]).resolve()
target.mkdir(exist_ok=False)
assert sha(patch)=='4f9a2cbf1f3be857f2c46ff3f26501f72c876463a22d391c93459672f75f4b5e'
for f,h in json.loads((D/'sources.json').read_text()).items():
    assert sha(source/f)==h,f
    if f.endswith('.h'):
        shutil.copyfile(source/f,target/Path(f).name)
def lines(f,*ranges):
    s=(source/f).read_text().splitlines(True)
    return ''.join(''.join(s[start-1:end])+'\n' for start,end in ranges)
def section(t,a,b):
    i=t.index(a)
    return t[i:t.index(b,i+len(a))]
def code(s,name):
    v=section(s,'            // verify and try to accept the draft','                if (trace > 0) {\n                    SLT_INF(slot, "accepted')
    assert v.count('smpl_save')==2
    save=section(v,'            {\n','                GGML_ASSERT(spec_i_batch.size()')
    branch=section(v,'                GGML_ASSERT(accepted.size() >= 1);','                        if (trace > 0)')
    restore=next(x for x in v.splitlines() if 'common_sampler_copy(smpl_save.' in x)
    return 'static __attribute__((noinline)) void '+name+'''(slot_stub & slot,input_type ctx_tgt_seq_rm_type,const params_stub * ctx_tgt,size_t n_draft,unsigned n,counts & stats,bool simulate) {
    struct Draft { size_t len; size_t size()const{return len;} } accepted{n};
'''+save+'''
    if (smpl_save) {
        stats.saves++;
        stats.bytes+=smpl_save->cur.size()*sizeof(llama_token_data);
    }
    if (simulate)for(unsigned i=0;i<n;i++)sample_step(slot.smpl.get(),i+8);
'''+branch.replace('slot.spec_draft.size()', 'n_draft')+'''
        assert(smpl_save);
'''+restore+'''
        stats.restores++;
        return;
     }}
    }
}
'''

server=Path('tools/server/server-context.cpp')
(target/server).parent.mkdir(parents=True)
shutil.copyfile(source/server,target/server)
def apply(*flags):
    sp.run(['git','apply','--whitespace=error',*flags,patch],cwd=target,check=True,env=dict(os.environ,GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM='1',GIT_CEILING_DIRECTORIES=str(target.parent)))
(target/'original.inc').write_text(code((target/server).read_text(),'original'))
apply()
assert sha(target/server)=='aaccc8e02dd0aef572dcb4f7850708b2757fca714d54c58ebf16d808693b3228'
(target/'candidate.inc').write_text(code((target/server).read_text(),'candidate'))
apply('-R')
assert (target/server).read_bytes()==(source/server).read_bytes()
(target/server).unlink()
(target/server).parent.rmdir()
target.joinpath('tools').rmdir()
assert sha(target/'original.inc')=='0e0435e4d09d253cb272d27a1d5320a289d049c3936d02aa89d13402fe81dff3'
assert sha(target/'candidate.inc')=='ec7fdb85262b3f93af84b455e41038199f202b20da34b01db3d8acf1975865b3'
# The sampler and common translation units each declare ring_buffer. Disambiguate
# their internal names. Backend graph callbacks are never used by this fixture.
child=lines('src/llama-sampler.cpp',(9,133),(341,431),(535,577),(666,732),(839,884),(967,973),(1125,1262),(1376,1422),(2829,2983),(3161,3198),(4295,4319))
child=child.replace('ring_buffer','child_ring_buffer')
child=child.replace('return llama_sampler_init_empty("?penalties");','std::abort();')
entries=[l for l in child.splitlines() if '/* .backend_' in l and ' = */ llama_sampler_' in l]
assert len(entries)==13,len(entries)
for line in entries:child=child.replace(line,line.split('*/')[0]+'*/ nullptr,')
common=lines('common/sampling.cpp',(20,173),(457,558),(873,898))
setup=lines('src/llama.cpp',(78,84))+lines('src/llama-impl.h',(80,87))+lines('src/llama-impl.cpp',(42,48))+lines('common/common.cpp',(70,76))
(target/'extracted.inc').write_text(setup+child+common)
for name in ['benchmark.cpp','run.sh']:
    shutil.copyfile(D/name,target/name)
