// CPU-only synthetic GGML graph. The driver extracts unmodified constructor,
// mix methods, custom node builder and view lambda from the patched sources.
// Attention, controller math, KV, conv and model loading are deliberately absent.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * label) {
    if (!ok) { throw std::runtime_error(label); }
}

static ggml_tensor * fill(ggml_context * ctx, int64_t rows, uint32_t seed) {
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, rows);
    auto * p = static_cast<float *>(x->data);
    for (int64_t j = 0; j < rows*2304; ++j) {
        seed = 1664525u*seed + 1013904223u;
        p[j] = float(int(seed >> 16) - 32768)/32768.0f;
    }
    return x;
}

struct llama_model_inkling2;
struct llm_graph_params {
    const llama_model_inkling2 & m;
    ggml_context * ctx;
    int tokens;
    int block;
};

struct llama_model_inkling2 {
    enum { LOOP_CTRL_Q, LOOP_CTRL_K, LOOP_CTRL_V, LOOP_CTRL_FFN, LOOP_CTRL_COUNT };
    struct loop_layer { ggml_tensor * msg_query = nullptr; };
    struct graph {
        struct no_build {};
        const llama_model_inkling2 & model;
        ggml_context * ctx0;
        ggml_cgraph * gf;
        int64_t n_tokens, n_embd = 2304, n_layer = 48;
        struct { int attn_res_block_size; float f_norm_rms_eps; } hparams;
        struct features { ggml_tensor * t_layer_inp[49] = {}; } saved, * res = &saved;
        std::vector<ggml_tensor *> inputs, outputs, views, sources;
        std::set<ggml_tensor *> ops;
        graph(const llm_graph_params & p, no_build) :
            model(p.m), ctx0(p.ctx), gf(ggml_new_graph_custom(ctx0, 512, false)),
            n_tokens(p.tokens), hparams{p.block,1e-6f} {}
        ggml_tensor * build_inputs() { return fill(ctx0, n_tokens, 17); }
        void build_output(ggml_tensor *, const std::vector<ggml_tensor *> &) {}
        enum { LLM_NORM_RMS };
        ggml_tensor * build_norm(ggml_tensor *, ggml_tensor *, ggml_tensor *, int, int) {
            throw std::runtime_error("unexpected output norm");
        }
        ggml_tensor * mix(const std::vector<ggml_tensor *> &, ggml_tensor *, ggml_tensor *, ggml_tensor * = nullptr);
        ggml_tensor * mix3(ggml_tensor *, ggml_tensor *, const loop_layer *);
        ggml_tensor * build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
                ggml_tensor * messages = nullptr, const loop_layer * loop = nullptr, int first_ctrl = 0);
    };
};
struct llama_model_inkling2_loop : llama_model_inkling2 {
    int n_phys = 24;
    uint32_t core_start = 6, core_end = 18, n_passes = 3;
    bool varying = false;
    std::vector<loop_layer> loop_layers;
    struct graph : llama_model_inkling2::graph {
        graph(const llm_graph_params & params);
    };
};

#include "mix3_actual.inc"

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur,
        std::vector<ggml_tensor *> & blocks, ggml_tensor * messages, const loop_layer * loop, int first_ctrl) {
    const int visit = int(inputs.size());
    const int expected_ip = visit < 18 ? visit : visit < 42 ? 6 + (visit-18)%12 : visit - 24;
    const int expected_il = visit < 18 ? visit : visit < 42 ? visit + 6 : visit - 24;
    check(il == expected_il && ip == expected_ip, "physical/cache layer mismatch");
    const bool later = visit >= 18 && visit < 42;
    check(bool(messages) == later && bool(loop) == later, "message visit");
    if (ip % hparams.attn_res_block_size == 0) { blocks.push_back(cur); }
    inputs.push_back(cur);
    check(res->t_layer_inp[visit] == (later && ip == 6 ? outputs.back() : cur), "feature order");
    if (later) {
        const int pass = 1 + (visit-18)/12;
        const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
        check(loop == &m.loop_layers[ip-6], "wrong controller");
        check(messages->ne[0] == n_embd && messages->ne[1] == n_tokens &&
              messages->ne[3] == 1 && ggml_is_contiguous(messages), "message shape");
        const bool tile = messages->ne[2] == 12;
        check(tile || messages->ne[2] == 4, "message planes");
        const int local = tile ? (ip-6)%3 : 0;
        check(first_ctrl == 4*local && messages->src[local] == loop->msg_query, "query route");
        const int s = tile ? 3 : 1;
        if (hparams.attn_res_block_size == 6) {
            check(messages->src[s]->data == inputs[12 + 12*(pass-1)]->data, "first bank input");
            check(messages->src[s+1]->data == outputs[17 + 12*(pass-1)]->data, "bank output");
            check(messages->src[s+2] == nullptr, "extra state or norm");
        }
        ops.insert(messages);
#include "mix3_view.inc"
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            ggml_tensor * v = message(c);
            check(v->view_src == messages && v->view_offs == size_t(first_ctrl + c)*n_embd*n_tokens*sizeof(float),
                  "incorrect view window");
            check(v->nb[1] == 2304*sizeof(float) && v->ne[1] == n_tokens && ggml_is_contiguous(v), "view stride");
            ggml_build_forward_expand(gf, v);
            views.push_back(v);
        }
    }
    outputs.push_back(fill(ctx0, n_tokens, 100u + visit));
    return outputs.back();
}

static std::vector<float> run(int tokens, const char * flag, int expected, int mode = 0, bool execute = true) {
    if (flag) { check(setenv("LLAMA_INKLING2_MIX3", flag, 1) == 0, "setenv"); }
    else { check(unsetenv("LLAMA_INKLING2_MIX3") == 0, "unsetenv"); }
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({64u*1024u*1024u, nullptr, false}), &ggml_free);
    check(ctx != nullptr, "context allocation");
    llama_model_inkling2_loop model;
    for (uint32_t i = 0; i < 12; ++i) {
        model.loop_layers.push_back({fill(ctx.get(), 4, 500u + i)});
    }
    model.varying = mode == 1;
    if (mode == 2) { model.loop_layers[5] = model.loop_layers[4]; }
    llama_model_inkling2_loop::graph g({model, ctx.get(), tokens, mode == 3 ? 4 : 6});
    check(g.inputs.size() == 48 && g.views.size() == 96 && int(g.ops.size()) == expected, "schedule");
    int count = 0;
    for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
        auto * t = ggml_graph_node(g.gf, i);
        if (t->op == GGML_OP_CUSTOM) {
            check(g.ops.count(t) == 1 && t->ne[2] == (expected == 8 ? 12 : 4), "custom node");
            ++count;
        }
    }
    check(count == expected, "graph traversal");
    if (!execute) { return {}; }
    check(ggml_graph_compute_with_ctx(ctx.get(), g.gf, 1) == GGML_STATUS_SUCCESS, "CPU evaluation");
    std::vector<float> out;
    out.reserve(size_t(96)*tokens*2304);
    for (auto * v : g.views) {
        auto * p = static_cast<float *>(v->data);
        out.insert(out.end(), p, p + ggml_nelements(v));
    }
    return out;
}

int main() {
    try {
        ggml_cpu_init();
        size_t compared = 0;
        for (int tokens : {1, 4, 31, 32}) {
            const auto ref = run(tokens, nullptr, 24);
            const auto got = run(tokens, "1", 8);
            check(ref.size() == size_t(96)*tokens*2304 && ref.size() == got.size(), "length");
            for (float x : got) { check(std::isfinite(x), "nonfinite result"); }
            check(std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float)) == 0, "CPU bit parity");
            const size_t row = size_t(tokens)*2304;
            for (size_t i = 1; i < 96; ++i) {
                check(std::memcmp(got.data(), got.data() + i*row, row*sizeof(float)) != 0, "reused Q");
            }
            compared += got.size();
            std::printf("PASS tokens=%d visits=48 views=96 mix_nodes=24->8 values=%zu\n", tokens, got.size());
        }
        for (auto flag : {"", "0", "01", "true"}) { run(1, flag, 24, 0, false); }
        for (int mode : {1, 2, 3}) { run(4, "1", 24, mode, false); }
        run(33, "1", 24, 0, false);
        std::printf("PASS exact FP32 values=%zu fallback_schedules=8\n", compared);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
