#!/usr/bin/env python3
"""T072 sampler checkpoint regression. Supply CTRL_SRC TEST_SRC BUILD from clean source and build trees."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SERVER = 'tools/server/server-context.cpp'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def between(text, left, right):
    i = text.index(left)
    return text[i:text.index(right, i+len(left))]


def server(text, name):
    region = between(text, '// verify and try to accept the draft',
                     'common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);')
    if region.count('smpl_save') != 2 or region.count('common_sampler_clone(') != 1:
        raise RuntimeError('Unexpected sampler save lifetime')
    start = min(region.index('common_sampler_ptr smpl_save'), region.index('const bool use_ckpt_tgt'))
    save = region[start:region.index('GGML_ASSERT(spec_i_batch.size()')]
    rollback = between(region,'GGML_ASSERT(accepted.size() >= 1);','if (trace > 0)')
    copy, = [row for row in region.splitlines() if 'common_sampler_copy(smpl_save.' in row]
    return 'static void '+name+'''(Slot &slot, Mode ctx_tgt_seq_rm_type, const Context *ctx_tgt,
                            unsigned n, Counts &stats) {
    const size_t n_draft=slot.spec_draft.size();
    '''+save+'''
    if (smpl_save) {
        ++stats.clones;
        stats.rows+=smpl_save->cur.size();
    }
    std::vector<llama_token> accepted;
    for (unsigned i=0;i<n;++i) accepted.push_back(sample_step(slot.smpl.get(),i+8));
    '''+rollback+'''
        CHECK(smpl_save);
        '''+copy+'''
        ++stats.restores;
    }}
}
'''


def test(control, candidate, build, require_window=False):
    cache = (build / 'CMakeCache.txt').read_text()
    source, = [Path(line.split('=',1)[1]) for line in cache.splitlines()
               if line.startswith('CMAKE_HOME_DIRECTORY:INTERNAL=')]
    if 'GGML_METAL:BOOL=ON' in cache or 'GGML_CUDA:BOOL=ON' in cache:
        raise RuntimeError('Use a CPU-only build or the iMac Vulkan build with Metal and CUDA off')
    if 'GGML_VULKAN:BOOL=ON' in cache and 'getenv("GGML_DISABLE_VULKAN") == nullptr' not in (
            source / 'ggml/src/ggml-backend-reg.cpp').read_text():
        raise RuntimeError('Expected explicit Vulkan opt-out support')
    common = source / 'common/sampling.cpp'
    chain = source / 'src/llama-sampler.cpp'
    fixture = Path(__file__).resolve().with_name('clone_skip.cpp')
    libdir = build / 'bin'
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    libcommon, llama, base = [(libdir / ('lib'+stem+suffix)).resolve(strict=True)
                               for stem in ('llama-common','llama','ggml-base')]
    files = {'control_server':control/SERVER, 'test_server':candidate/SERVER}
    for path in (libcommon,llama,base,common,chain,fixture,Path(__file__)):
        files[path.name] = path
    hashes = {name:sha(p) for name,p in files.items()}
    old = server((control/SERVER).read_text(), 'control')
    new = server((candidate/SERVER).read_text(), 'candidate')
    if 'smpl_save(common_sampler_clone(' not in old or 'smpl_save(use_ckpt_tgt ? common_sampler_clone(' not in new:
        raise RuntimeError('Expected pre-T072 and post-T072 server sources, respectively')
    # common_sampler is opaque in the public API. Read its type definitions only
    # from the build source. All sampler entry points remain in the shared libraries.
    layout = between(common.read_text(), 'template<typename T>\nstruct ring_buffer', 'std::string common_params_sampling::print()')
    env = {k:v for k,v in os.environ.items() if not k.startswith(
           ('LD_', 'DYLD_', 'LLAMA_', 'GGML_', 'VK_', 'MVK_', 'VULKAN_'))}
    env['GGML_DISABLE_VULKAN'] = '1'
    with tempfile.TemporaryDirectory(prefix='clone-skip-') as tmp:
        wd = Path(tmp)
        (wd/'sampler_layout.inc').write_text(layout)
        (wd/'control.inc').write_text(old)
        (wd/'candidate.inc').write_text(new)
        env['CLANG_MODULE_CACHE_PATH'] = str(wd/'clang-cache')
        exe = wd/'sampler'
        command = [env.get('CXX','c++'), '-std=c++17','-O1','-I'+str(wd),
                   *['-I'+str(source/x) for x in ('include','common','ggml/include','src')],
                   str(fixture),str(libcommon),str(llama),str(base),'-Xlinker','-rpath','-Xlinker',str(libdir),
                   '-o',str(exe)]
        if sys.platform != 'darwin':
            command.append('-ldl')
        subprocess.run(command,cwd=wd,env=env,check=True,timeout=60)
        result = json.loads(subprocess.check_output([exe,libcommon,llama],env=env,cwd=wd,text=True,timeout=30))
    expected = dict(cases=1056,control_clones=1056,candidate_clones=548,restores_each=456,
                    continuations=8448,large_skipped_rows=200058,item_bytes=12)
    if not all(result[k]==v for k,v in expected.items()):
        raise RuntimeError('Unexpected clone-skip coverage '+repr(result))
    if hashes!={name:sha(p) for name,p in files.items()}:
        raise RuntimeError('Sources or libraries changed during the test')
    checks = {name:result.pop(name) for name in (
        'owned_window','shifted_copy','cloned_counters','restored_counters','independent_sort')}
    checks['all_windows_correct'] = result['windows']==495 and result['window_incorrect']==0
    if require_window and not all(checks.values()):
        raise RuntimeError('Checkpoint state controls failed '+repr(checks))
    return {'test':'T072', 'clone_skip':'PASS', 'candidate_window_controls':checks,
            'coverage':result, 'library_paths_verified':True,'sha256':hashes}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('CTRL_SRC','TEST_SRC','BUILD'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--json',type=Path)
    parser.add_argument('--require-window-fix',action='store_true',help='Additionally enforce shifted candidate and timing state controls')
    args=parser.parse_args()
    report=test(args.CTRL_SRC.resolve(),args.TEST_SRC.resolve(),args.BUILD.resolve(),args.require_window_fix)
    if args.json:
        args.json.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,sort_keys=True))
