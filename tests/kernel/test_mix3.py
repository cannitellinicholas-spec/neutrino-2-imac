#!/usr/bin/env python3
"""Extract the current loop and mix implementation and compare GGML CPU results."""
from pathlib import Path
import argparse, os, shutil, subprocess, tempfile

GRAPH = 'src/models/inkling2.cpp'
LOOP = 'src/models/inkling2-loop.cpp'
HARNESS = Path(__file__).resolve().with_name('test_mix3.cpp')

def extract(src, work):
    g = (src/GRAPH).read_text()
    loop = (src/LOOP).read_text()
    def definition(s, prefix):
        a = s.index(prefix)
        return s[a:s.index('\n}', a)+2]+'\n'
    pieces = [definition(g,'static ggml_tensor * inkling2_op('),
              definition(g,'ggml_tensor * llama_model_inkling2::graph::mix('),
              definition(g,'ggml_tensor * llama_model_inkling2::graph::mix3('),
              definition(loop,'llama_model_inkling2_loop::graph::graph(')]
    assert 'GGML_ASSERT(visit == n_layer)' in pieces[-1]
    (work/'mix3_actual.inc').write_text('\n'.join(pieces))
    v = g.index('    auto message = [&](int ctrl)')
    (work/'mix3_view.inc').write_text(g[v:g.index('\n    };',v)+7]+'\n')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('build',type=Path)
    args = parser.parse_args()
    src = args.source.resolve()
    lib = args.build.resolve() / 'bin'
    env = {k:v for k,v in os.environ.items()
           if not k.startswith(('GGML_','LLAMA_','LD_','DYLD_','VK_','MVK_'))}
    env['GGML_DISABLE_VULKAN'] = '1'
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        extract(src,work)
        shutil.copyfile(HARNESS,work/HARNESS.name)
        subprocess.run([env.get('CXX','c++'),'-std=c++17','-O1','-I'+str(src/'ggml/include'),
                        HARNESS.name,'-L'+str(lib),'-lggml-cpu','-lggml-base',
                        '-Wl,-rpath,'+str(lib),'-o','mix3'],cwd=work,env=env,check=True)
        subprocess.run([work/'mix3'],env=env,cwd=work,check=True,timeout=60)


if __name__=='__main__':
    main()
