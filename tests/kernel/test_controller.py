"""Verify the actual graph and dispatch selection using a CPU-only call recorder."""
from pathlib import Path
import argparse, os, shutil, subprocess, tempfile
K=Path(__file__).resolve().parent
VK=Path('ggml/src/ggml-vulkan')
HOST=VK/'ggml-vulkan.cpp'
GRAPH=Path('src/models/inkling2.cpp')

def part(s,a,b):
    i=s.index(a)
    return s[i:s.index(b,i)]

def extract(src,w):
    h=(src/HOST).read_text()
    graph=(src/GRAPH).read_text()
    push=(src/VK/'ggml-vulkan-push-constants.h').read_text()
    funcs=part(push,'struct vk_op_inkling2_push_constants','struct vk_op_mul_mat_id_tb_rot_push_constants')
    funcs+=part(h,'static bool ggml_vk_ctrl_pair_available','void ggml_vk_load_shaders(')
    funcs+=part(h,'static bool ggml_vk_ctrl_pair_supported','// the internal ops of inkling2')
    funcs+=part(graph,'static ggml_tensor * inkling2_op(','// multiply with scale')
    (w/'functions.inc').write_text(funcs)
    route=part(graph,'ggml_tensor * llama_model_inkling2::graph::control(','// cur and message as two rows')
    (w/'route.inc').write_text(route.split('{',1)[1])
    (w/'pipeline.inc').write_text(part(h,'        const uint32_t gate_size = device->','\n        ggml_vk_create_pipeline(device, device->pipeline_inkling2_ctrl_gate,'))
    op=part(h,'static void ggml_vk_inkling2_op(','    } else if (strcmp(id, "ggml_inkling2_ctrl_down")')
    dispatch=part(op,'    const char * id =','    auto buf =')+part(op,'    const uint32_t n        =','    if (strcmp(id, "ggml_inkling2_mix3")')
    dispatch+=op[op.index('if (strcmp(id, "ggml_inkling2_ctrl_pair")'): ]+'}\n'
    (w/'dispatch.inc').write_text(dispatch)
    if "return ggml_vk_ctrl_pair_supported(device, op);" not in h: raise ValueError("missing support predicate")
    shutil.copyfile(K/'ctrl_host.cpp',w/'mock.cpp')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('build',type=Path,help='CMake build tree with bin/libggml-base')
    p.add_argument('--extract-only',action='store_true')
    args=p.parse_args()
    src=args.source.resolve()
    lib=args.build.resolve()/'bin'
    with tempfile.TemporaryDirectory() as td:
        wd=Path(td)
        extract(src,wd)
        if args.extract_only:
            print('Controller paths extracted')
            return
        subprocess.run([os.getenv('CXX','c++'),'-std=gnu++17','-O0',
                        '-I'+str(src/'ggml/src'),'-I'+str(src/'ggml/include'),'mock.cpp',
                        '-L'+str(lib),'-lggml-base','-Wl,-rpath,'+str(lib),'-o','mock'],cwd=wd,check=True)
        for flag in ['0','01','1 ','1']:
            subprocess.run([wd/'mock',flag],cwd=wd,check=True)

if __name__=='__main__':main()
