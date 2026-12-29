// CPU-only common sampler fixture. No context, model, backend registry or device.
#include "sampling.h"
#include "llama-sampler.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <vector>
#include "sampler_layout.inc"

#define CHECK(expr) do {if (!(expr)) {std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#expr); std::exit(3);}} while (0)

static void verify_loaded(const void *symbol,const char *expected) {
    Dl_info info{};
    CHECK(dladdr(symbol,&info) && info.dli_fname);
    CHECK(std::filesystem::equivalent(info.dli_fname,expected));
}

static common_sampler_ptr create(unsigned seed) {
    common_params_sampling params{};
    params.no_perf=true;
    auto cfg=llama_sampler_chain_default_params();
    cfg.no_perf=true;
    auto *chain=llama_sampler_chain_init(cfg);
    llama_sampler_chain_add(chain,llama_sampler_init_penalties(8,5,1.18f,.29f,.15f));
    llama_sampler_chain_add(chain,llama_sampler_init_dist(seed));
    return common_sampler_ptr(new common_sampler{params,nullptr,nullptr,chain,
        ring_buffer<llama_token>(16),{},{},std::mt19937(seed)});
}

static llama_token selected(common_sampler *s) {
    auto *view=common_sampler_get_candidates(s,false);
    CHECK(view->selected>=0 && size_t(view->selected)<view->size);
    return view->data[view->selected].id;
}

static llama_token sample_step(common_sampler *s,unsigned step) {
    s->cur.resize(8);
    for (int i=0;i<8;++i) s->cur[i]={i,.125f*float((step*5+i*3)%11),0.f};
    s->cur_p={s->cur.data(),s->cur.size(),-1,false};
    llama_sampler_apply(common_sampler_get(s),&s->cur_p);
    auto id=selected(s);
    common_sampler_accept(s,id,true);
    CHECK(common_sampler_last(s)==id);
    return id;
}

struct Context { unsigned capacity; };
static unsigned llama_n_rs_seq(const Context *ctx) { return ctx->capacity; }
struct Slot {
    common_sampler_ptr smpl;
    std::vector<llama_token> spec_draft;
    Slot(unsigned seed, size_t len):smpl(create(seed)),spec_draft(len,0){}
};
struct Counts { unsigned clones=0,restores=0; size_t rows=0; };
using Mode=common_context_seq_rm_type;
#include "control.inc"
#include "candidate.inc"

static void compare(common_sampler *a,common_sampler *b) {
    CHECK(a->prev.to_vector()==b->prev.to_vector() && a->rng==b->rng);
    CHECK(a->cur_p.size==b->cur_p.size && a->cur_p.selected==b->cur_p.selected &&
          a->cur_p.sorted==b->cur_p.sorted && selected(a)==selected(b));
    CHECK(a->cur_p.data==a->cur.data() && b->cur_p.data==b->cur.data());
    CHECK(a->cur.size()==a->cur_p.size && b->cur.size()==b->cur_p.size);
    for (size_t j=0;j<a->cur.size();++j) {
        const auto &x=a->cur[j], &y=b->cur[j];
        CHECK(x.id==y.id && x.logit==y.logit && x.p==y.p);
        CHECK(std::isfinite(x.logit) && std::isfinite(x.p));
    }
}

static void large_window() {
    Slot before(17,3), after(17,3);
    for (auto *slot : {&before,&after}) {
        auto *s=slot->smpl.get();
        s->cur.resize(200058);
        for (size_t i=0;i<s->cur.size();++i) s->cur[i]={int(i),float(i%256),0.f};
        s->cur_p={s->cur.data(),s->cur.size(),0,false};
    }
    Context ctx{3};
    Counts a,b;
    control(before,COMMON_CONTEXT_SEQ_RM_TYPE_RS,&ctx,2,a);
    candidate(after,COMMON_CONTEXT_SEQ_RM_TYPE_RS,&ctx,2,b);
    CHECK(a.clones==1 && a.rows==200058 && b.clones==0 && b.rows==0);
    CHECK(!a.restores && !b.restores);
    compare(before.smpl.get(),after.smpl.get());
}

// Report legacy candidate-view and counter behavior separately from clone skipping.
static int checkpoint_checks(bool &owned,bool &shifted,bool &timers,bool &restored) {
    auto src=create(77), dst=create(77);
    auto *s=src.get();
    s->cur={{11,2.f,.25f},{22,1.f,.7f},{33,-8.f,.05f}};
    s->cur_p={s->cur.data(),s->cur.size(),-1,false};
    auto *xtc=llama_sampler_init_xtc(1.f,.2f,1,42);
    llama_sampler_apply(xtc,&s->cur_p);
    llama_sampler_free(xtc);
    CHECK(s->cur_p.data==s->cur.data()+1 && s->cur_p.size==2);
    auto *greedy=llama_sampler_init_greedy();
    llama_sampler_apply(greedy,&s->cur_p);
    llama_sampler_free(greedy);
    CHECK(selected(s)==22);
    s->t_total_us=37000;
    auto *chain=static_cast<llama_sampler_chain *>(s->chain->ctx);
    chain->n_sample=7;
    chain->t_sample_us=12000;
    common_sampler_ptr snapshot(common_sampler_clone(s));
    CHECK(selected(snapshot.get())==22);
    owned=snapshot->cur_p.data==snapshot->cur.data() && snapshot->cur.size()==2 &&
          snapshot->cur_p.data!=s->cur_p.data;
    common_sampler_copy(snapshot.get(),dst.get());
    shifted=selected(dst.get())==22;
    auto *saved=static_cast<llama_sampler_chain *>(snapshot->chain->ctx);
    timers=snapshot->t_total_us==37000 && saved->t_sample_us==12000 && saved->n_sample==7;
    auto *copied=static_cast<llama_sampler_chain *>(dst->chain->ctx);
    restored=dst->t_total_us==37000 && copied->t_sample_us==12000 && copied->n_sample==7;
    return selected(dst.get());
}

// Exercise every nonempty view and every selected index, including offset views.
static int check_windows(unsigned &count) {
    auto src=create(59), dst=create(59);
    int mismatches=0;
    auto *s=src.get();
    for (int size=1;size<=9;++size) {
        s->cur.resize(size);
        for (int i=0;i<size;++i) s->cur[i]={i,float(i+1),float(i+1)/64.f};
        for (int first=0;first<size;++first) for (int length=1;length<=size-first;++length)
        for (int index=0;index<length;++index) {
            s->cur_p={s->cur.data()+first,size_t(length),index,false};
            common_sampler_ptr saved(common_sampler_clone(s));
            CHECK(selected(saved.get())==first+index);
            common_sampler_copy(saved.get(),dst.get());
            if (selected(dst.get())!=first+index) ++mismatches;
            ++count;
        }
    }
    return mismatches;
}

static bool independent_sort() {
    auto src=create(17);
    src->cur={{11,2.f,.25f},{22,1.f,.7f},{33,-8.f,.05f}};
    src->cur_p={src->cur.data(),src->cur.size(),0,false};
    common_sampler_ptr saved(common_sampler_clone(src.get()));
    common_sampler_get_candidates(saved.get(),true);
    CHECK(selected(saved.get())==11);
    return selected(src.get())==11;

}

int main(int argc,char **argv) {
    CHECK(argc==3 && std::getenv("GGML_DISABLE_VULKAN") && !std::strcmp(std::getenv("GGML_DISABLE_VULKAN"),"1"));
    verify_loaded(reinterpret_cast<const void *>(&common_sampler_clone),argv[1]);
    verify_loaded(reinterpret_cast<const void *>(&common_sampler_accept),argv[1]);
    verify_loaded(reinterpret_cast<const void *>(&common_sampler_copy),argv[1]);
    verify_loaded(reinterpret_cast<const void *>(&llama_sampler_apply),argv[2]);
    Counts old_stats,new_stats;
    unsigned cases=0,continuations=0;
    for (auto mode : {COMMON_CONTEXT_SEQ_RM_TYPE_FULL,COMMON_CONTEXT_SEQ_RM_TYPE_PART,COMMON_CONTEXT_SEQ_RM_TYPE_RS})
    for (unsigned depth=1;depth<=8;++depth) for (unsigned len=1;len<=8;++len)
    for (unsigned n=1;n<=len+1;++n) {
        Context ctx{depth};
        unsigned seed=31+cases;
        Slot x(seed,len), y(seed,len);
        auto oracle=create(seed);
        for (unsigned i=0;i<7;++i) {
            auto id=sample_step(oracle.get(),i);
            CHECK(sample_step(x.smpl.get(),i)==id && sample_step(y.smpl.get(),i)==id);
        }
        const bool save=mode==COMMON_CONTEXT_SEQ_RM_TYPE_FULL || (mode==COMMON_CONTEXT_SEQ_RM_TYPE_RS && len>depth);
        const bool revert=save && n<=len;
        const Counts a=old_stats,b=new_stats;
        control(x,mode,&ctx,n,old_stats);
        candidate(y,mode,&ctx,n,new_stats);
        CHECK(old_stats.clones-a.clones==1 && new_stats.clones-b.clones==unsigned(save));
        CHECK(old_stats.restores-a.restores==unsigned(revert) && new_stats.restores-b.restores==unsigned(revert));
        // Independent replay retains only committed steps. It never clones or restores.
        if (!revert) for (unsigned i=0;i<n;++i) sample_step(oracle.get(),i+8);
        compare(x.smpl.get(),oracle.get());
        compare(y.smpl.get(),oracle.get());
        for (unsigned k=0;k<8;++k) {
            auto id=sample_step(oracle.get(),27+k);
            CHECK(sample_step(x.smpl.get(),27+k)==id && sample_step(y.smpl.get(),27+k)==id);
            compare(x.smpl.get(),oracle.get());
            compare(y.smpl.get(),oracle.get());
            ++continuations;
        }
        ++cases;
    }
    large_window();
    bool owned,shifted,timers,restored;
    const int shifted_id=checkpoint_checks(owned,shifted,timers,restored);
    unsigned windows=0;
    const int errors=check_windows(windows);
    CHECK(windows==495);
    std::printf("{\"cases\":%u,\"control_clones\":%u,\"candidate_clones\":%u,\"restores_each\":%u,"
                "\"continuations\":%u,\"large_skipped_rows\":200058,\"item_bytes\":%zu,"
                "\"windows\":%u,\"window_incorrect\":%d,\"copied_xtc_id\":%d,"
                "\"independent_sort\":%s,\"restored_counters\":%s,"
                "\"owned_window\":%s,\"shifted_copy\":%s,\"cloned_counters\":%s}\n",
                cases,old_stats.clones,new_stats.clones,old_stats.restores,continuations,sizeof(llama_token_data),
                windows,errors,shifted_id,independent_sort()?"true":"false",restored?"true":"false",
                owned?"true":"false",shifted?"true":"false",timers?"true":"false");
}
