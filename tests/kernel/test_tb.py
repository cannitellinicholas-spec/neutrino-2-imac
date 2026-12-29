"""Extract and test the actual patched TB host code. No Vulkan calls or shader execution."""
import argparse, hashlib, os, subprocess, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
REL=Path('ggml/src/ggml-vulkan')
CPP,TYPES,PUSH,COMMON=['ggml-vulkan'+s for s in ('.cpp','-types.h','-push-constants.h','-common.h')]
PINS={
    'vulkan-shaders/count_experts.comp':'57afe6e09f9137d92edec50f7ae3c601de8571c7387fafe0483cca06b49a613d',
    'vulkan-shaders/mul_mat_id_tb.comp':'ec7da1c87e092614770f32db5137131673a970a01ae55aea2c31993cff1aa8ed',
    'vulkan-shaders/mul_mat_id_tb_rot.comp':'6182da17e4d79bc75f572fd66fc102bb1bd923c703ea66a485520c99b39616b9',
}

def need(condition, why):
    if not condition: raise ValueError(why)

def extract(src, root):
    """Build includes for the host-only fake descriptor and command recorder."""
    cpp, push = src[CPP], src[PUSH]

    def between(text, start, end):
        need(text.count(start) == 1, 'source anchor ' + start)
        i = text.index(start)
        return text[i:text.index(end, i)]

    def lines(name, prefix):
        return ''.join(x for x in src[name].splitlines(True) if x.strip().startswith(prefix))

    constants = lines(COMMON, '#define GGML_VK_TB_GROUP') + lines(TYPES, '#define CEIL_DIV(')
    constants += lines(CPP, 'static constexpr uint32_t ggml_vk_tb_mid8_width')
    constants += between(push, 'struct vk_op_count_experts_push_constants {', 'struct vk_op_glu_push_constants {')
    constants += between(push, 'static void init_fastdiv_values(', 'static uint32_t pack_fastdiv_L')
    constants += 'template <typename T> void init_pushconst_fastdiv(T &);\n'
    constants += between(push, 'template <> inline void init_pushconst_fastdiv(vk_op_count_experts_push_constants &p)',
                         'struct vk_op_binary_push_constants')
    (root / 'constants.inc').write_text(constants)
    members = lines(TYPES, ('vk_pipeline pipeline_mul_mat_id_tb', 'vk_pipeline pipeline_count_experts;'))
    need(members.count('vk_pipeline ') == 6, 'unexpected pipeline members')
    (root / 'members.inc').write_text(members)
    # Include the legacy grouped registration and its outer subgroup gate too.
    registration = between(cpp, '        if (device->subgroup_basic) {\n            // V10 grouped:',
                           '\n    }\n')
    (root / 'registration.inc').write_text(registration)
    body = between(cpp, 'static uint64_t ggml_vk_mul_mat_id_max_tiles(', 'static void ggml_vk_matmul_id(')
    body += between(cpp, 'static void ggml_vk_mul_mat_id_tb(', 'void ggml_vk_ssm_conv(')
    (root / 'dispatch.inc').write_text(body)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='llama.cpp source with v12 patches applied')
    args=parser.parse_args()
    vk=args.source.resolve()/REL
    for path,expected in PINS.items():
        need(hashlib.sha256((vk/path).read_bytes()).hexdigest()==expected, 'shader differs '+path)
    src={k:(vk/k).read_text() for k in [CPP,PUSH,COMMON,TYPES]}
    with tempfile.TemporaryDirectory() as wd:
        root=Path(wd)
        extract(src,root)
        subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-Wall','-Wextra','-O0',
                        '-I'+str(root),HERE/'host.cpp','-o',root/'host'],cwd=root,check=True)
        subprocess.run([root/'host'],cwd=root,check=True)
if __name__=='__main__':main()
