// Isolated host sampler. No grammar, backend graph, context, or model.
#include "sampling.h"
#include "llama-sampler.h"
#include "reasoning-budget.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#ifdef NDEBUG
#error Assertions are required
#endif
// These helpers must never run with the configured CPU-only samplers.
void ggml_abort(const char *,int,const char *,...) { std::abort(); }
int64_t ggml_time_us() { std::abort(); }
common_reasoning_budget_state common_reasoning_budget_get_state(const llama_sampler *) { std::abort(); }
const llama_tokens *common_reasoning_budget_get_end_match(const llama_sampler *) { std::abort(); }
#include "extracted.inc"
using saved = std::unique_ptr<common_sampler,decltype(&common_sampler_free)>;
static llama_sampler_chain * chain(common_sampler * s) {return static_cast<llama_sampler_chain *>(s->chain->ctx);}
static saved sampling(uint32_t seed) {
    common_params_sampling params{};
    params.no_perf=true;
    auto cfg=llama_sampler_chain_default_params();
    cfg.no_perf=true;
    auto * raw=llama_sampler_chain_init(cfg);
    llama_sampler_chain_add(raw,llama_sampler_init_penalties(8,5,1.18f,0.29f,0.15f));
    llama_sampler_chain_add(raw,llama_sampler_init_dist(seed));
    return saved(new common_sampler{params,nullptr,nullptr,raw,ring_buffer<llama_token>(16),{},{},std::mt19937(101)},common_sampler_free);
}
static int sample_step(common_sampler * s,int sequence) {
    s->cur.clear();
    for(int i=0;i<8;i++) s->cur.push_back({i,0.125f*float((sequence*5+i*3)%11),0.0f});
    s->cur_p={s->cur.data(),s->cur.size(),-1,false};
    llama_sampler_apply(s->chain,&s->cur_p);
    auto * v=common_sampler_get_candidates(s,false);
    assert(v->selected>=0 && size_t(v->selected)<v->size);
    int token=v->data[v->selected].id;
    common_sampler_accept(s,token,true);
    return token;
}
struct params_stub { unsigned depth; };
static unsigned llama_n_rs_seq(const params_stub * p) { return p->depth; }
struct slot_stub { saved smpl; };
struct counts { int saves=0, restores=0; uint64_t bytes=0; };
using input_type=common_context_seq_rm_type;
using run_fn=void(*)(slot_stub &,input_type,const params_stub *,size_t,unsigned,counts &,bool);
// Use the actual before and after server conditions. Only context depth, draft
// outcome and input logits are supplied by the fixture.
#include "original.inc"
#include "candidate.inc"
static bool need(input_type mode,int cap,int draft){
    return mode==COMMON_CONTEXT_SEQ_RM_TYPE_FULL || (mode==COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft>cap);
}
static llama_sampler_penalties *penalty(common_sampler *s) {
    return static_cast<llama_sampler_penalties *>(chain(s)->samplers.at(0).ptr->ctx);
}
static llama_sampler_dist *distribution(common_sampler *s) {
    return static_cast<llama_sampler_dist *>(chain(s)->samplers.at(1).ptr->ctx);
}
template <class T> static bool same_ring(const T &a,const T &b) {
    return a.data==b.data && a.sz==b.sz && a.pos==b.pos && a.first==b.first && a.capacity==b.capacity;
}
static bool same_state(common_sampler *a,common_sampler *b){
    if (a->cur.size()!=b->cur.size() || a->cur_p.size!=b->cur_p.size ||
        a->cur_p.selected!=b->cur_p.selected || a->cur_p.sorted!=b->cur_p.sorted ||
        a->cur_p.data!=a->cur.data() || b->cur_p.data!=b->cur.data()) return false;
    if (a->rng!=b->rng || !same_ring(a->prev,b->prev)) return false;
    auto x=penalty(a),y=penalty(b);
    if (!same_ring(x->prev,y->prev) || x->token_count!=y->token_count) return false;
    auto u=distribution(a),v=distribution(b);
    if (u->rng!=v->rng || u->seed_cur!=v->seed_cur || u->rng_backend!=v->rng_backend) return false;
    for(size_t k=0;k<a->cur.size();++k){
        const auto &m=a->cur[k], &n=b->cur[k];
        if (m.id!=n.id || memcmp(&m.logit,&n.logit,sizeof(float))!=0 || memcmp(&m.p,&n.p,sizeof(float))!=0) return false;
    }
    return true;
}
static int controls(){
    int failed=0;
    for(int fault=0;fault<10;fault++){
        slot_stub orig{sampling(61)},copy{sampling(61)};
        auto a=orig.smpl.get(),b=copy.smpl.get();
        for(int i=0;i<7;i++) assert(sample_step(a,i)==sample_step(b,i));
        params_stub ctx{3};
        counts c;
        candidate(copy,COMMON_CONTEXT_SEQ_RM_TYPE_RS,&ctx,4,2,c,true);
        assert(c.saves==1 && c.restores==1 && same_state(a,b));
        switch(fault) {
        case 0: b->cur_p.data=a->cur.data();break;
        case 1: b->cur_p.selected^=1;break;
        case 2: b->cur[0].logit+=1;break;
        case 3: b->cur[0].p+=1;break;
        case 4: b->cur[0].id+=1;break;
        case 5: b->rng.discard(1);break;
        case 6: distribution(b)->rng.discard(1);break;
        case 7: penalty(b)->token_count.clear();break;
        case 8: penalty(b)->prev.pos^=1;break;
        case 9: b->prev.pos^=1;break;
        }
        failed+=!same_state(a,b);
    }
    return failed;
}
using clock_type=std::chrono::steady_clock;
static int64_t measure(run_fn f,slot_stub & slot, int n, counts & c) {
    params_stub ctx{3};
    auto start=clock_type::now();
    for(int j=0;j<n;++j) f(slot,COMMON_CONTEXT_SEQ_RM_TYPE_RS,&ctx,3,4,c,false);
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-start).count();
}
int main(){
    assert(controls()==10);
    counts base,opt;
    int cases=0,steps=0,skip=0,rollback=0;
    const input_type modes[]={COMMON_CONTEXT_SEQ_RM_TYPE_FULL,COMMON_CONTEXT_SEQ_RM_TYPE_PART,COMMON_CONTEXT_SEQ_RM_TYPE_RS};
    for(input_type mode:modes) for(unsigned d=1;d<=8;d++){
        params_stub ctx{d};
        for(unsigned len=1;len<=8;len++) for(unsigned n=1;n<=len+1;n++){
            const unsigned seed=31+cases;
            slot_stub x{sampling(seed)}, y{sampling(seed)}, z{sampling(seed)};
            for(int i=0;i<7;i++) {int id=sample_step(z.smpl.get(),i); assert(sample_step(x.smpl.get(),i)==id && sample_step(y.smpl.get(),i)==id);}
            const bool checkpoint=need(mode,d,len),revert=checkpoint && n<=len;
            counts before=opt;
            original(x,mode,&ctx,len,n,base,true);
            candidate(y,mode,&ctx,len,n,opt,true);
            assert(opt.saves-before.saves==int(checkpoint) && opt.restores-before.restores==int(revert));
            skip+=!checkpoint;
            rollback+=revert;
            assert(same_state(x.smpl.get(),y.smpl.get()));
            if (!revert) for(unsigned j=0;j<n;j++) sample_step(z.smpl.get(),j+8);
            assert(same_state(y.smpl.get(),z.smpl.get()));
            for(int k=0;k<8;k++){
                int expected=sample_step(z.smpl.get(),27+k);
                assert(sample_step(x.smpl.get(),27+k)==expected && sample_step(y.smpl.get(),27+k)==expected);
                assert(same_state(y.smpl.get(),z.smpl.get()));
                assert(same_state(x.smpl.get(),y.smpl.get()));
                steps++;
            }
            cases++;
        }
    }
    assert(base.saves==cases && opt.saves+skip==cases && base.restores==rollback && opt.restores==rollback);
    printf("{\"rejected_controls\":10,\"cases\":%d,\"baseline_saves\":%d,\"candidate_saves\":%d,\"restores_each\":%d,\"continuations\":%d,\"item_bytes\":%zu,\"sizes\":[",cases,base.saves,opt.saves,rollback,steps,sizeof(llama_token_data));
    for(int rows:{8,200058}){
        slot_stub slot{sampling(91)};
        for(int i=0;i<8;i++) sample_step(slot.smpl.get(),i);
        auto * s=slot.smpl.get();
        s->cur.resize(rows);
        for(int i=0;i<rows;i++)s->cur[i]={i,float(i%256),0.f};
        s->cur_p={s->cur.data(),s->cur.size(),0,false};
        counts old_c,new_c,warm;
        measure(original,slot,8,warm);
        measure(candidate,slot,8,warm);
        const int batch=rows==8 ? 512 : 32;
        printf("%s{\"rows\":%d,\"batch\":%d,\"paired_batch_ns\":[",rows==8?"":",",rows,batch);
        for(int i=0;i<12;i++){
            int64_t a,b;
            if(i%2){b=measure(candidate,slot,batch,new_c);a=measure(original,slot,batch,old_c);}
            else {a=measure(original,slot,batch,old_c);b=measure(candidate,slot,batch,new_c);}
            printf("%s[%lld,%lld]",i?",":"",(long long)a,(long long)b);
        }
        assert(old_c.saves==batch*12 && new_c.saves==0 && new_c.bytes==0 && old_c.bytes==uint64_t(old_c.saves)*rows*sizeof(llama_token_data));
        printf("],\"saves\":[%d,%d],\"bytes_per_verification\":[%llu,0]}",old_c.saves,new_c.saves,(unsigned long long)(old_c.bytes/old_c.saves));
    }
    puts("]}");
}
