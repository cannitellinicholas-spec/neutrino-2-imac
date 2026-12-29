// No Vulkan runtime or headers. Check actual host decision and binding code with a recorder.
#include "ggml.h"
#include "ggml-impl.h"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>
#define TEST(x) do { if (!(x)) {fprintf(stderr,"failed line %d %s\n",__LINE__,#x);exit(3);} } while(0)
using vk_pipeline=int;
struct Limits {
    unsigned maxComputeWorkGroupInvocations=768,maxComputeWorkGroupSize[3]={768,1,1};
    unsigned maxComputeSharedMemorySize=19968,maxPushConstantsSize=24;
    unsigned maxPerStageDescriptorStorageBuffers=7,maxDescriptorSetStorageBuffers=7,maxPerStageResources=7;
    unsigned maxStorageBufferRange=313344,minStorageBufferOffsetAlignment=16,maxComputeWorkGroupCount[3]={15,1,1};
};
struct Device {
    struct {Limits limits;} properties;
    bool uma=false,subgroup_basic=true,subgroup_shuffle=true,subgroup_require_full_support=true;
    unsigned subgroup_size=32;
    vk_pipeline pipeline_inkling2_ctrl_pair=0;
};
using vk_device=Device *;
struct Context {vk_device device;};
struct Buffer {uint64_t size=1<<24;};
struct vk_subbuffer {Buffer *buffer;uint64_t offset,size;};
static Buffer memory;
static int sets=0,dispatches=0;
static uint32_t expected_wg;
static bool expected_sub;
static float expected_eps;
static uint32_t tokens;
static size_t vk_tensor_offset(const ggml_tensor *t) {
    return (size_t)(t->view_src ? t->view_src->data : t->data);
}
static constexpr int inkling2_ctrl_pair_len=1,inkling2_ctrl_pair_data=2;

static void ggml_vk_create_pipeline(vk_device, int &pipeline,const char *name,int len,int data,const char *main,
    int descriptors,int bytes,std::array<unsigned,3> div,std::array<unsigned,2> spec,int alignment,
    bool disabled,bool full=false,unsigned subgroup=0) {
    TEST(!strcmp(main,"main") && descriptors==7 && bytes==24 && disabled && alignment==1);
    TEST(!strcmp(name,expected_sub?"inkling2_ctrl_pair_sub":"inkling2_ctrl_pair"));
    TEST(len==(expected_sub?3:1) && data==len+1 && full==expected_sub && subgroup==(expected_sub?32:0));
    TEST(div[0]==1 && div[1]==1 && div[2]==1 && spec[0]==expected_wg && spec[1]==2304/expected_wg);
    pipeline=123;
}
static void ggml_pipeline_request_descriptor_sets(Context*,int pipe,int n) {TEST(pipe==123 && n==1);++sets;}
#include "functions.inc"
static void ggml_vk_dispatch_pipeline(Context *,int,int pipeline,std::array<vk_subbuffer,7> bindings,
                                    vk_op_inkling2_push_constants pc,std::array<unsigned,3> groups) {
    TEST(pipeline==123 && pc.n[0]==2304 && pc.n[1]==tokens && pc.n[2]==64 && !pc.n[3]);
    TEST(pc.f[0]==1e-6f && pc.f[1]==expected_eps && groups[0]==tokens && groups[1]==1 && groups[2]==1);
    unsigned sizes[]={9216*tokens,9216*tokens,313344,156672,156672,9216,9216*tokens};
    for(int i=0;i<7;i++) TEST(bindings[i].offset==uint64_t(i+1)*524288 && bindings[i].size==sizes[i]);
    ++dispatches;
}
static void submit(Context *ctx,ggml_tensor *dst) {
    int subctx=0;
    auto buf=[](const ggml_tensor *t){return vk_subbuffer{&memory,vk_tensor_offset(t)+t->view_offs,ggml_nbytes(t)};};
#include "dispatch.inc"
}
int main(int argc,char **argv) {
    TEST(argc==2);
    TEST(setenv("LLAMA_INKLING2_CTRL_PAIR",argv[1],1)==0);
    Device dev{};
    vk_device device=&dev;
    auto &lim=dev.properties.limits;
    if(strcmp(argv[1],"1")) {TEST(!ggml_vk_ctrl_pair_available(device,768));return 0;}
    int rejects=0,adapter_controls=0;
#define REJECT_CAP(mutation) do{Device prev=dev;mutation;TEST(!ggml_vk_ctrl_pair_available(device,768));dev=prev;++rejects;}while(0)
    REJECT_CAP(dev.uma=true);REJECT_CAP(lim.maxPerStageResources--);REJECT_CAP(lim.maxStorageBufferRange--);
    REJECT_CAP(lim.maxPushConstantsSize--);REJECT_CAP(lim.maxComputeSharedMemorySize--);
    REJECT_CAP(lim.maxComputeWorkGroupInvocations--);REJECT_CAP(lim.maxComputeWorkGroupSize[0]--);
    REJECT_CAP(lim.maxPerStageDescriptorStorageBuffers--);REJECT_CAP(lim.maxDescriptorSetStorageBuffers--);
    TEST(!ggml_vk_ctrl_pair_available(device,512));
    lim.maxComputeSharedMemorySize=19968;TEST(ggml_vk_ctrl_pair_available(device,768));
    lim.maxComputeSharedMemorySize--;TEST(!ggml_vk_ctrl_pair_available(device,768));
    lim.maxComputeSharedMemorySize=17920;TEST(ggml_vk_ctrl_pair_available(device,256));
    lim.maxComputeSharedMemorySize--;TEST(!ggml_vk_ctrl_pair_available(device,256));
    Context context{device};
    for(unsigned wg:{256u,768u}) {
        dev=Device{};
        expected_sub=false;
        lim.maxComputeWorkGroupSize[0]=expected_wg=wg;
#include "pipeline.inc"
        TEST(device->pipeline_inkling2_ctrl_pair==123);
        for(int n_tokens : {1,4,5,8,9,15,16}) for(float eps:{1e-6f,1e-5f}) {
            tokens=n_tokens;expected_eps=eps;
            auto *ctx0=ggml_init({1024*1024,nullptr,true});
            auto f=[&](int n,int rows){return ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n,rows);};
            auto q=[&](int n,int rows){return ggml_new_tensor_2d(ctx0,GGML_TYPE_Q8_0,n,rows);};
            auto *cur=f(2304,n_tokens),*message=f(2304,n_tokens),*norm=f(2304,1);
            struct {ggml_tensor *ctrl_down[1],*ctrl_gain[1],*ctrl_forget[1];}
                loop{{q(4608,64)},{q(64,2304)},{q(64,2304)}};
            int n_embd=2304,ctrl=0;
            std::vector<int> adapters;auto *loras=&adapters;
            struct {float f_norm_rms_eps;} hparams{eps};
            auto route=[&]() -> ggml_tensor * {
#include "route.inc"
                return nullptr;
            };
            adapters.push_back(1);
            TEST(!route());
            adapters.clear();
            ++adapter_controls;
            ggml_tensor *op=route();
            if(n_tokens==16){TEST(!strcmp(ggml_internal_op_id(op),"ggml_inkling2_ctrl_gate"));ggml_free(ctx0);continue;}
            auto ok=[&](){return ggml_vk_ctrl_pair_supported(device,op);};
            TEST(ok());
            for(int i=0;i<=6;i++){
                ggml_tensor *t=i==6?op:op->src[i];
                t->data=(void *)(uintptr_t)((i+1)*524288);
                t->buffer=reinterpret_cast<ggml_backend_buffer *>(&memory);
            }
            TEST(ok());
            submit(&context,op);
#define REJECT(expr,val) do{auto old=(expr);(expr)=(val);TEST(!ok());(expr)=old;++rejects;}while(0)
            REJECT(dev.pipeline_inkling2_ctrl_pair,0);REJECT(op->src[1],nullptr);REJECT(op->src[9],norm);
            REJECT(op->ne[1],0);REJECT(op->ne[1],16);REJECT(op->src[2]->ne[1],128);
            REJECT(op->src[3]->type,GGML_TYPE_F32);REJECT(op->src[1]->ne[2],2);
            REJECT(op->src[5]->view_offs,4);REJECT(op->view_src,cur);
            REJECT(lim.maxComputeWorkGroupCount[0],tokens-1);REJECT(lim.maxStorageBufferRange,313343);
            REJECT(op->data,cur->data);REJECT(op->data,(char *)cur->data+16);
            REJECT(cur->data,(char *)cur->data+4);REJECT(cur->nb[0],8);
            REJECT(op->op_params[GGML_INTERNAL_OP_PARAMS],0);REJECT(op->op_params[GGML_INTERNAL_OP_PARAMS+1],0);
            TEST(ok());ggml_free(ctx0);
        }
    }
    TEST(sets==24 && dispatches==24 && rejects==441 && adapter_controls==28);
    printf("PASS dispatches=%d rejected=%d adapter_controls=%d\n",dispatches,rejects,adapter_controls);
}
