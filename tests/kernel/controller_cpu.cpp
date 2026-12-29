// Exercise the built ggml-cpu scheduler directly. No registry, device or model.
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <vector>
#include "inkling_op.inc"

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #expr); std::exit(3); } } while (0)
using T = ggml_tensor *;
constexpr int width = 2304, rank = 64;
constexpr const char * flag = "LLAMA_INKLING2_CTRL_PAIR";

static void verify_loaded(const void *symbol, const char *expected) {
    Dl_info library{};
    REQUIRE(dladdr(symbol, &library) != 0 && library.dli_fname);
    REQUIRE(std::filesystem::equivalent(library.dli_fname, expected));
}

static bool op_is(T t, const char *id) {
    return t && ggml_internal_op_id(t) && !std::strcmp(ggml_internal_op_id(t),id);
}

struct Generator {
    uint32_t state;
    float sample() {
        state = 1664525u * state + 1013904223u;
        return (int(state >> 8) - 8388608) / 8388608.f;
    }
    T weights(ggml_context *ctx, int columns, int rows, float amplitude) {
        auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, columns, rows);
        std::vector<float> dense(columns*rows);
        for (float &a : dense) a=sample()*amplitude;
        // Distinct edge blocks and a null gate row, using the library quantizer.
        dense[0]=amplitude;
        dense[31]=-amplitude;
        if (columns==rank) std::fill_n(dense.begin()+columns, columns, 0.f);
        REQUIRE(ggml_quantize_chunk(GGML_TYPE_Q8_0, dense.data(), w->data, 0, rows, columns, nullptr)==ggml_nbytes(w));
        return w;
    }
};

static std::vector<uint8_t> snapshot(T t) {
    auto begin=static_cast<const uint8_t *>(t->data);
    return {begin, begin+ggml_nbytes(t)};
}

struct Graph {
    ggml_cgraph *g;
    T output;
    Graph(ggml_context *ctx,T result,bool paired):g(ggml_new_graph_custom(ctx,32,false)),output(result) {
        REQUIRE(op_is(result,paired ? "ggml_inkling2_ctrl_pair" : "ggml_inkling2_ctrl_gate"));
        if (!paired) REQUIRE(op_is(result->src[2],"ggml_inkling2_ctrl_down"));
        ggml_build_forward_expand(g,result);
        REQUIRE(ggml_graph_n_nodes(g)==(paired?1:2));
    }
    std::vector<float> execute(int workers) {
        const int n=ggml_nelements(output);
        void *saved=output->data;
        // Guard both ends. Poison every output and rank intermediate before each computation.
        constexpr uint32_t poison=0x7fc04321;
        std::vector<float> guard(n+32);
        for (float &v : guard) std::memcpy(&v,&poison,sizeof(v));
        output->data=guard.data()+16;
        if (ggml_graph_n_nodes(g)==2) {
            auto *down=ggml_graph_node(g,0);
            std::memset(down->data,0xff,ggml_nbytes(down));
        }
        auto plan=ggml_graph_plan(g,workers,nullptr);
        REQUIRE(plan.n_threads==workers);
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data=scratch.data();
        REQUIRE(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS);
        for (int i=0;i<16;++i) {
            REQUIRE(!std::memcmp(&guard[i],&poison,sizeof(float)));
            REQUIRE(!std::memcmp(&guard[n+16+i],&poison,sizeof(float)));
        }
        std::vector<float> data(n);
        std::memcpy(data.data(),output->data,n*sizeof(float));
        output->data=saved;
        for (float x : data) REQUIRE(std::isfinite(x));
        return data;
    }
};

static void equal(const std::vector<float>& reference, const std::vector<float>& result,
                  int tokens, int workers, float eps, const char *name) {
    REQUIRE(reference.size()==result.size());
    for (size_t i=0;i<reference.size();++i) if (std::memcmp(&result[i],&reference[i],sizeof(float))) {
        std::fprintf(stderr,"%s T=%d workers=%d epsilon=%g index=%zu reference=%a result=%a\n",
                     name,tokens,workers,eps,i,reference[i],result[i]);
        std::exit(4);
    }
}

int main(int argc,char **argv) {
    REQUIRE(argc==3);
    verify_loaded(reinterpret_cast<const void *>(&ggml_graph_compute),argv[1]);
    verify_loaded(reinterpret_cast<const void *>(&ggml_init),argv[2]);
    ggml_cpu_init();
    int aa_cases=0, pair_cases=0, fallback_cases=0, negative=0;
    int aa_words=0, pair_words=0, fallback_words=0, invalid_flags=0, adapter_controls=0;
    for (int n_tokens=1; n_tokens<=16; ++n_tokens) for (float eps : {1e-6f,1e-5f}) {
        auto *ctx0=ggml_init({8u<<20,nullptr,false});
        REQUIRE(ctx0);
        const int n_embd=width, ctrl=0;
        Generator gen{0x14c04231u+uint32_t(n_tokens)};
        struct { T ctrl_down[1],ctrl_gain[1],ctrl_forget[1]; }
            loop{{gen.weights(ctx0,2*width,rank,.013f)}, {gen.weights(ctx0,rank,width,.17f)},
                 {gen.weights(ctx0,rank,width,.21f)}};
        auto input=[&](int rows){return ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,width,rows);};
        T cur=input(n_tokens), message=input(n_tokens), norm=input(1);
        for (int i=0;i<width;++i) static_cast<float *>(norm->data)[i]=1.f+.75f*gen.sample();
        for (int t=0;t<n_tokens;++t) for (int i=0;i<width;++i) {
            float a=gen.sample(), b=gen.sample();
            switch (t%8) {
                case 0: a*=.001f; b*=.0007f; break; // both epsilons affect the output
                case 1: b=0.f; break;
                case 2: a=0.f; break;
                case 3: a=b=0.f; break;
                case 4: if (i!=0 && i!=width-1) a=b=0.f; break;
                case 5: b=-a; break;
                case 6: a*=256.f; b*=.000001f; break;
                default: break;
            }
            static_cast<float *>(cur->data)[t*width+i]=a;
            static_cast<float *>(message->data)[t*width+i]=b;
        }
        T inputs[]={cur,message,loop.ctrl_down[0],loop.ctrl_gain[0],loop.ctrl_forget[0],norm};
        std::vector<std::vector<uint8_t>> before;
        for (T input : inputs) before.push_back(snapshot(input));

        struct { float f_norm_rms_eps; } hparams{eps};
        std::vector<int> adapters;
        auto *loras=&adapters;
        auto choose = [&]() -> T {
#include "controller_route.inc"
            return nullptr; // the separate generic adapter path begins here
        };
        REQUIRE(unsetenv(flag)==0);
        Graph baseline(ctx0,choose(),false);
        std::vector<float> expected=baseline.execute(1);
        REQUIRE(std::any_of(expected.begin(),expected.end(),[](float x){return std::fabs(x)>.01f;}));
        for (const char *invalid : {"0","01","1 ","true","AA"}) {
            REQUIRE(setenv(flag,invalid,1)==0);
            REQUIRE(op_is(choose(),"ggml_inkling2_ctrl_gate"));
            ++invalid_flags;
        }
        REQUIRE(setenv(flag,"1",1)==0);
        adapters.push_back(1);
        REQUIRE(!choose());
        adapters.clear();
        ++adapter_controls;
        const bool eligible=n_tokens<16;
        Graph candidate(ctx0,choose(),eligible);
        for (int workers : {1,3,8}) {
            equal(expected,baseline.execute(workers),n_tokens,workers,eps,"split A/A");
            ++aa_cases;
            aa_words+=int(expected.size());
            equal(expected,candidate.execute(workers),n_tokens,workers,eps,eligible?"paired":"boundary split");
            if (eligible) {
                ++pair_cases;
                pair_words+=int(expected.size());
            } else {
                ++fallback_cases;
                fallback_words+=int(expected.size());
            }
        }
        if (eligible) {
            for (int k=0;k<2;++k) {
                const int slot=GGML_INTERNAL_OP_PARAMS+k;
                auto *out=candidate.output;
                const float original=ggml_get_op_params_f32(out,slot);
                REQUIRE(original==(k ? eps : 1e-6f));
                ggml_set_op_params_f32(out,slot,original*16.f);
                REQUIRE(candidate.execute(1)!=expected);
                ggml_set_op_params_f32(out,slot,original);
                ++negative;
            }
        }
        for (int i=0;i<6;++i) REQUIRE(snapshot(inputs[i])==before[i]);
        ggml_free(ctx0);
    }
    std::printf("{\"aa_cases\":%d,\"aa_words\":%d,\"pair_cases\":%d,\"pair_words\":%d,"
                "\"fallback_cases\":%d,\"fallback_words\":%d,\"epsilon_controls\":%d,"
                "\"invalid_flags\":%d,\"adapter_controls\":%d}\n",aa_cases,aa_words,pair_cases,
                pair_words,fallback_cases,fallback_words,negative,invalid_flags,adapter_controls);
}
