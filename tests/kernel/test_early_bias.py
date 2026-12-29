#!/usr/bin/env python3
"""N2-117 CPU regression. Usage: python3 test_early_bias.py SRC [--lib-dir BUILD/bin].

Compile model source excerpts with the matching libggml-base. Use synthetic
projections, a minimal recurrent context and an attention consumer. Inspect the
real GGML DAG in no-allocation mode. No model, service or GPU is opened.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ENV_NAME = 'LLAMA_INKLING2_EARLY_BIAS'


def between(text, start, stop):
    i = text.index(start)
    return text[i:text.index(stop, i)]


def body(text, signature):
    return between(text, signature, '\n}\n').split('{', 1)[1]


def source(src):
    model = (src / 'src/models/inkling2.cpp').read_text()
    graph = (src / 'src/llama-graph.cpp').read_text()
    layer = body(model, 'ggml_tensor * llama_model_inkling2::graph::build_layer(')
    attention = between(layer, 'for (ggml_tensor * res : { Kcur, Vcur, Rcur, gate, sinks, Qcur })',
                        'cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));')
    iswa = body(graph, 'static ggml_tensor * build_attn_iswa_impl(')
    parts = {
        'OP': between(model, 'static ggml_tensor * inkling2_op(', '\n}\n') + '\n}',
        'CLIP': body(model, 'ggml_tensor * llama_model_inkling2::graph::clip('),
        'CONV': body(model, 'ggml_tensor * llama_model_inkling2::graph::convolve('),
        'STORE': body(model, 'void llama_model_inkling2::graph::store_conv_states('),
        'STATE': body(graph, 'void llm_graph_context::build_conv_state_store('),
        'QKV': between(iswa, 'ggml_build_forward_expand(gf, q_cur);', '// whole seq fits'),
        'LAYER': attention,
    }
    result = HARNESS
    for key, code in parts.items():
        result = result.replace('@' + key + '@', code)
    return result


HARNESS = r"""
#include "ggml.h"
#include "ggml-impl.h"
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <map>
#include <utility>
#define CHECK(X) do { if (!(X)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #X); std::exit(3); } } while (0)
using T = ggml_tensor *;
@OP@
struct Memory {
    int64_t count;
    int64_t get_head() const { return 0; }
    int64_t get_size() const { return count; }
};
struct llm_graph_input_rs { Memory * mctx; };

static void test(bool expected, bool is_swa, int64_t n_tokens, int64_t n_sequences, int rollback) {
    auto * ctx0 = ggml_init({4*1024*1024, nullptr, true});
    auto * gf = ggml_new_graph(ctx0);
    auto tensor = [&](int64_t a, int64_t b = 1, int64_t c = 1) {
        return ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, a, b, c);
    };
    constexpr int64_t n_head=4, n_head_kv=2, n_embd_head=8, n_embd_k_gqa=n_embd_head*n_head_kv;
    constexpr int64_t n_conv=4, n_rel=8, n_extent=64, embd=32;
    struct { int64_t n_relative=n_rel, n_shortconv_l_cache=n_conv;
             float f_qk_clip=2.f, f_relative_clip=1.5f, f_norm_rms_eps=1e-6f; } hparams;
    struct { int64_t n_seq_tokens, n_seqs; } ubatch{n_tokens/n_sequences, n_sequences};
    struct { int n_rs_seq; } cparams{rollback};
    Memory memory{n_sequences};
    llm_graph_input_rs rec{&memory}, *recr=&rec;
    const int il=0;
    T conv_slot_rev=nullptr;
    std::vector<std::pair<T,int64_t>> conv_inputs;
    auto cb = [](T, const char *, int){};
    auto clip = [&](T cur, T scale, float threshold, T factor = nullptr) { @CLIP@ };
    auto build_conv_state_store = [&](llm_graph_input_rs * inp, T s, T conv_x, int64_t n_cols, size_t offs) { @STATE@ };
    auto store_conv_states = [&](T state, llm_graph_input_rs * inp) { @STORE@ };
    auto convolve = [&](T cur, T weight, T dynamic, T state, T history, llm_graph_input_rs * inp,
                        int64_t offset, T residual = nullptr, bool store_later = false) -> T { @CONV@ };
    struct {
        T attn_rel_clip, attn_rel_bias, attn_q_clip, attn_k_conv, attn_v_conv, attn_k_conv_proj, attn_v_conv_proj;
    } layer{tensor(n_rel,n_head),tensor(n_rel,n_extent,n_head),tensor(n_embd_head,n_head),
            tensor(n_conv,n_embd_k_gqa),tensor(n_conv,n_embd_k_gqa),tensor(embd,n_conv*n_head_kv),tensor(embd,n_conv*n_head_kv)};
    T state=tensor((n_conv-1)*2*n_embd_k_gqa,n_sequences*(rollback+1));
    T history=tensor(n_conv-1,2*n_embd_k_gqa,n_sequences);
    T tau=tensor(1,1,n_tokens);
    T inputs[]={tensor(embd,n_tokens),tensor(embd,n_tokens),tensor(embd,n_tokens)};
    auto build_lora_mm = [&](T w, T x) { return ggml_mul_mat(ctx0,w,x); };
    T Qcur=build_lora_mm(tensor(embd,n_head*n_embd_head),inputs[0]);
    T Kcur=build_lora_mm(tensor(embd,n_embd_k_gqa),inputs[1]);
    T Vcur=build_lora_mm(tensor(embd,n_embd_k_gqa),inputs[2]);
    T Rcur=build_lora_mm(tensor(embd,n_head*n_rel),inputs[0]);
    T gate=build_lora_mm(tensor(embd,n_head*n_embd_head),inputs[0]);
    T sinks=build_lora_mm(tensor(embd,n_head),inputs[0]);
    T original_r=Rcur, projected_sinks=sinks, last_proj=Qcur;
    std::map<int64_t,T> zero_sinks;
    T inp=nullptr, cur=nullptr;
    auto build_attn = [&](T,T,T,T q_cur,T k_cur,T v_cur,T bias_input,T zero_sink,float,int) {
        CHECK(bias_input && zero_sink && zero_sink != projected_sinks);
        @QKV@
        // Force a real downstream reference, just as the full attention graph would.
        T consumer = ggml_dup(ctx0,bias_input);
        ggml_build_forward_expand(gf,consumer);
        return consumer;
    };
    @LAYER@
    CHECK(early_bias == expected && bias && cur && cur->src[0] == bias);
    CHECK(bias->src[0]==layer.attn_rel_bias && bias->src[1]==Rcur && bias->src[2]==projected_sinks);
    CHECK(bias->ne[0]==n_extent+1 && bias->ne[1]==n_head && bias->ne[2]==n_tokens);
    CHECK(Rcur->src[0]->src[0]==original_r && Rcur->src[1]==layer.attn_rel_clip);
    CHECK(Rcur->src[2]==(is_swa ? nullptr : tau));
    CHECK(ggml_internal_op_id(Rcur) && !strcmp(ggml_internal_op_id(Rcur),"ggml_inkling2_clip"));
    int ib=-1, ir=-1, iq=-1, ip=-1, ic=-1, nb=0, nr=0;
    std::vector<int> conv;
    const int count=ggml_graph_n_nodes(gf);
    for (int j=0; j<count; ++j) {
        T node=ggml_graph_node(gf,j);
        const char * id=ggml_internal_op_id(node);
        if (id && !strcmp(id,"ggml_inkling2_bias")) { CHECK(node==bias); ++nb; ib=j; }
        if (id && !strcmp(id,"ggml_inkling2_clip") && node->src[1]==layer.attn_rel_clip) { CHECK(node==Rcur); ++nr; ir=j; }
        if (node->op==GGML_OP_SSM_CONV || (id && !strcmp(id,"ggml_inkling2_conv"))) {
            T weight = node->src[node->op==GGML_OP_SSM_CONV ? 1 : 2];
            CHECK(weight==(conv.empty() ? layer.attn_k_conv : layer.attn_v_conv));
            conv.push_back(j);
        }
        if (node==Qcur) iq=j;
        if (node==last_proj) ip=j;
        if (node==cur) ic=j;
    }
    CHECK(nb==1 && nr==1 && conv.size()==2 && ip>=0 && ip<ir && ir<ib && ib<ic);
    CHECK(ip<conv[0] && conv[1]<iq && iq<ic);
    CHECK(expected ? (ib<conv[0]) : (iq<ir));
    printf("%d %lld %lld %d %d %d %d %d %d %d %d %d\n", int(is_swa), (long long)n_tokens,
            (long long)n_sequences,rollback,count,ip,ir,ib,conv[0],conv[1],iq,ic);
    ggml_free(ctx0);
}
int main(int argc, char ** argv) {
    CHECK(argc==2);
    for (bool swa : {false,true}) for (int n : {1,4,256}) for (int ns : {1,2}) for (int rs : {0,3}) {
        if (n%ns==0) test(argv[1][0]=='1',swa,n,ns,rs);
    }
}
"""


def run(src, libdir):
    text = source(src)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_', 'DYLD_', 'VK_', 'MVK_'))}
    rows = {}
    with tempfile.TemporaryDirectory(prefix='graph-117-') as tmp:
        root = Path(tmp)
        program = root / 'check'
        cpp = root / 'graph.cpp'
        cxx = env.get('CXX', 'c++')
        command = [cxx, '-std=c++17', '-O0', '-I'+str(src/'ggml/include'), '-I'+str(src/'ggml/src'),
                   str(cpp), '-L'+str(libdir), '-lggml-base', '-Xlinker','-rpath','-Xlinker',str(libdir), '-o', str(program)]
        env['CLANG_MODULE_CACHE_PATH'] = str(root / 'module-cache')
        cpp.write_text(text)
        subprocess.run(command, check=True, cwd=root, env=env, timeout=60)
        for value in (None, '', '0', '01', '1 ', 'true', '1'):
            process_env = dict(env)
            if value is not None:
                process_env[ENV_NAME] = value
            out = subprocess.check_output([program, str(int(value == '1'))], cwd=root, env=process_env,
                                          text=True, timeout=15)
            data = [list(map(int,line.split())) for line in out.splitlines()]
            if len(data) != 20 or any(len(row) != 12 for row in data):
                raise ValueError('Missing cases')
            if value is not None and value != '1' and data != rows['unset']:
                raise ValueError('Non-opt-in flag changed node order')
            rows['unset' if value is None else value] = data
        if [x[:6] for x in rows['unset']] != [x[:6] for x in rows['1']]:
            raise ValueError('Unexpected change to node count or projection prefix')
        # A missing expansion can leave a correctly constructed node late in the graph.
        anchor = 'ggml_build_forward_expand(gf, bias);'
        if text.count(anchor) != 1:
            raise ValueError('Expected a single explicit bias expansion')
        cpp.write_text(text.replace(anchor, '/* negative control, omit expansion */'))
        subprocess.run(command, check=True, cwd=root, env=env, timeout=60)
        bad = subprocess.run([program, '1'], cwd=root, env={**env, ENV_NAME: '1'}, text=True,
                             capture_output=True, timeout=15)
        if bad.returncode != 3 or 'ib<conv[0]' not in bad.stderr:
            raise ValueError('Missing-expansion control did not fail the expected ordering check')
    return {'test': 'N2-117', 'result':'PASS','cases':sum(map(len,rows.values())),
            'omitted_expansion_rejected':True, 'fields':'swa tokens sequences rollback nodes projection clip bias Kconv Vconv Qclip consumer'.split(),
            'source':hashlib.sha256((src/'src/models/inkling2.cpp').read_bytes()).hexdigest(),
            'harness':hashlib.sha256(text.encode()).hexdigest(), 'order':rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('SRC', type=Path)
    parser.add_argument('--lib-dir', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    src = args.SRC.resolve()
    dirs = [args.lib_dir] if args.lib_dir else [src.parent/'out/bin', src.parent/'llama.cpp-vulkan/bin', src/'build/bin']
    libdir = next((p.resolve() for p in dirs if any((p / ('libggml-base.'+ext)).is_file() for ext in ('so','dylib','a'))),None)
    if not libdir:
        parser.error('Supply --lib-dir pointing to the matching build/bin with libggml-base')
    result = run(src,libdir)
    if args.json:
        args.json.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS N2-117: {} GGML graph orders, missing-expansion negative control rejected'.format(result['cases']))


if __name__ == '__main__':
    main()
