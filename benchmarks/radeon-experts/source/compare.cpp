#include <chrono>
#include <functional>
// Separate synthetic Radeon comparison. No model access.
// Run under the Neutrino-2 operation owner in a reserved window.
#ifdef N2_SOFT
#include <openssl/sha.h>
#else
#include <CommonCrypto/CommonDigest.h>
#endif
#include <array>
#include <map>
#include <cstdint>
#include <vulkan/vulkan_core.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using u=uint32_t;
using Bytes=vector<uint8_t>;
#define CHECK(x) do { if(!(x)) throw runtime_error(#x); } while(0)
#define VK(x) CHECK((x)==VK_SUCCESS)
static string sha(const Bytes &b) {
    CHECK(!b.empty() && b.size() < 131072);
#ifdef N2_SOFT
    unsigned char out[SHA256_DIGEST_LENGTH];
    CHECK(SHA256(b.data(),b.size(),out)==out);
#else
    unsigned char out[CC_SHA256_DIGEST_LENGTH];
    CHECK(CC_SHA256(b.data(),static_cast<CC_LONG>(b.size()),out)==out);
#endif
    string result;
    for(unsigned char x:out) {result+="0123456789abcdef"[x>>4];result+="0123456789abcdef"[x&15];}
    return result;
}
static const map<string,pair<size_t,string>> pins={
#include "module-pins.inc"
};
Bytes load(string name) {
    const auto& pin=pins.at(name);
    auto base=getenv("N2_MODULE_DIR");
    CHECK(base && *base=='/');
    ifstream f(string(base)+"/"+name,ios::binary|ios::ate);
    CHECK(f && size_t(f.tellg())==pin.first);
    CHECK(f && f.tellg()>0);
    Bytes b(size_t(f.tellg()));
    f.seekg(0);
    CHECK(f.read(reinterpret_cast<char*>(b.data()),b.size()));
    CHECK(sha(b)==pin.second);
    return b;
}
struct Cpu {
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue queue;
    VkCommandPool cp;
    VkPhysicalDeviceMemoryProperties mem;
#include "timed.inc"
    Cpu() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion=VK_API_VERSION_1_2;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&ai; VK(vkCreateInstance(&ci,nullptr,&inst));
        u count=0;VK(vkEnumeratePhysicalDevices(inst,&count,nullptr));CHECK(count==1);
        VK(vkEnumeratePhysicalDevices(inst,&count,&pd));
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pd,&p);
#ifdef N2_SOFT
        CHECK(p.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU);
        CHECK(string(p.deviceName).find("llvmpipe")==0);
        cout<<"CPU driver "<<p.deviceName<<endl;
        limits=p.limits;
        VkPhysicalDeviceFeatures supported{}; vkGetPhysicalDeviceFeatures(pd,&supported);
        CHECK(supported.robustBufferAccess && supported.shaderInt16);
#else
        CHECK(p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && p.vendorID==0x1002);
        CHECK(string(p.deviceName)=="AMD Radeon Pro 5500 XT");
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(pd,&supported);
        CHECK(supported.shaderInt16 && supported.robustBufferAccess);
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        pp.pNext=&sg;
        vkGetPhysicalDeviceProperties2(pd,&pp);
        CHECK(sg.subgroupSize==32 && (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT));
        CHECK(sg.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT);
        CHECK(sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
        CHECK(sg.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT);
        CHECK(sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT);
        CHECK(p.limits.maxComputeWorkGroupInvocations>=576 && p.limits.maxComputeWorkGroupSize[0]>=576);
        CHECK(p.limits.maxPushConstantsSize >= 13*4);
        CHECK(p.limits.maxComputeSharedMemorySize >= 3*1024*4 + 2*4); // count_experts
        CHECK(p.limits.maxComputeWorkGroupCount[0]>=32 && p.limits.maxComputeWorkGroupCount[1]>=159);
        limits=p.limits;
        cout<<"N2_DEVICE "<<p.deviceName<<" vendor=4098 wave=32"<<endl;
#endif
        CHECK(limits.maxComputeWorkGroupInvocations>=256 && limits.maxComputeWorkGroupSize[0]>=256);
        CHECK(limits.maxComputeSharedMemorySize>=3*1024*4+2*4);
        CHECK(limits.maxPushConstantsSize>=52 && limits.maxComputeWorkGroupCount[1]>=159);
        CHECK(limits.maxPerStageDescriptorStorageBuffers>=8 && limits.maxDescriptorSetStorageBuffers>=8);
        vkGetPhysicalDeviceMemoryProperties(pd,&mem);
        vkGetPhysicalDeviceQueueFamilyProperties(pd,&count,nullptr);
        vector<VkQueueFamilyProperties> qp(count);
        vkGetPhysicalDeviceQueueFamilyProperties(pd,&count,qp.data());
        u family=0;
        while(family<count && !(qp[family].queueFlags&VK_QUEUE_COMPUTE_BIT)) ++family;
        CHECK(family<count);
        const float priority=0.5f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
        VkPhysicalDeviceFeatures feat{};feat.shaderInt16=VK_TRUE;feat.robustBufferAccess=VK_TRUE;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&qi;dc.pEnabledFeatures=&feat;
        VK(vkCreateDevice(pd,&dc,nullptr,&dev));vkGetDeviceQueue(dev,family,0,&queue);
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex=family;
        VK(vkCreateCommandPool(dev,&pc,nullptr,&cp));
    
        create(kernels[0],"count.spv",{},3,52);
        create(kernels[1],"tb.spv",{1,32,1,64,4,64},8,36);
        create(kernels[2],"tb.spv",{1,8,1,64,2,64},8,36);
    }
    ~Cpu(){
        vkDestroyCommandPool(dev,cp,nullptr);
        for(auto &k:kernels){
            vkDestroyPipeline(dev,k.pipe,nullptr);
            vkDestroyPipelineLayout(dev,k.layout,nullptr);
            vkDestroyDescriptorSetLayout(dev,k.dsl,nullptr);
        }
        vkDestroyDevice(dev,nullptr);vkDestroyInstance(inst,nullptr);
    }
    void create(Kernel &k,const string &path,vector<u> spec,u n,u size){
        k.n=n;k.size=size;
        auto code=load(path);CHECK(code.size()%4==0);
        VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mc.codeSize=code.size();mc.pCode=reinterpret_cast<const u*>(code.data());
        VkShaderModule module;VK(vkCreateShaderModule(dev,&mc,nullptr,&module));
        vector<VkDescriptorSetLayoutBinding> bindings(n);
        for(u i=0;i<n;++i) bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount=n;dl.pBindings=bindings.data();
        VkDescriptorSetLayout dsl;VK(vkCreateDescriptorSetLayout(dev,&dl,nullptr,&dsl));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,size};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount=1;li.pSetLayouts=&dsl;li.pushConstantRangeCount=1;li.pPushConstantRanges=&range;
        VkPipelineLayout layout;VK(vkCreatePipelineLayout(dev,&li,nullptr,&layout));
        vector<VkSpecializationMapEntry> entries(spec.size());
        for(u i=0;i<spec.size();++i)entries[i]={i,4*i,4};
        VkSpecializationInfo info{u(entries.size()),entries.data(),4*spec.size(),spec.data()};
        VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pc.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pc.stage.pName="main";pc.stage.module=module;
        pc.stage.pSpecializationInfo=spec.empty()?nullptr:&info;pc.layout=layout;
        VkPipeline pipe; VK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pc,nullptr,&pipe));

        k.dsl=dsl;k.layout=layout;k.pipe=pipe;
        vkDestroyShaderModule(dev,module,nullptr);
    }
    void run(u side,const vector<Bytes> &buffers,const vector<u> &spec,const vector<u> &pc,
             const vector<u> &count_pc,u G,function<void(const Bytes&,const Bytes&)> verify){
        CHECK(side<2 && buffers.size()==8 && pc.size()==9 && count_pc.size()==13);
        u nv=side?8:32;
        CHECK((spec==vector<u>{1,nv,1,64,side?2u:4u,64}));
        CHECK(pc[0]==2304 && limits.maxComputeWorkGroupCount[0]>=36 && pc[2]==8 && pc[3]==128 && count_pc[0]==8 && count_pc[8]==nv);
        CHECK(G && G<=limits.maxComputeWorkGroupCount[1] && pc[8]==1+2*G && count_pc[9]==pc[8]);
        CHECK(buffers[6].size()==2304*8*count_pc[1]*4+128);
        CHECK(buffers[7].size()==(pc[8]+G*nv)*4+128);
        for(auto &b:buffers) CHECK(!b.empty() && b.size()<=limits.maxStorageBufferRange);
        Arm &a=arms[side];CHECK(!a.inputs);a.inputs=&buffers;a.verify=verify;
        auto &buf=a.buf;auto &mapped=a.mapped;auto &alloc=a.alloc;
        const u n=8;
        for(u i=0;i<n;++i){
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size=buffers[i].size();bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            VK(vkCreateBuffer(dev,&bi,nullptr,&buf[i]));
            VkMemoryRequirements req;vkGetBufferMemoryRequirements(dev,buf[i],&req);
            u flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            u k=0;
            while(k<mem.memoryTypeCount && (!(req.memoryTypeBits&(1u<<k)) || (mem.memoryTypes[k].propertyFlags&flags)!=flags))++k;
            CHECK(k<mem.memoryTypeCount);
            VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ma.memoryTypeIndex=k;ma.allocationSize=req.size;
            VK(vkAllocateMemory(dev,&ma,nullptr,&alloc[i]));
            VK(vkBindBufferMemory(dev,buf[i],alloc[i],0));
            VK(vkMapMemory(dev,alloc[i],0,bi.size,0,&mapped[i]));
            memcpy(mapped[i],buffers[i].data(),bi.size);
        }
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,11};
        VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        di.maxSets=2;di.poolSizeCount=1;di.pPoolSizes=&ps;
        VK(vkCreateDescriptorPool(dev,&di,nullptr,&a.pool));
        VkDescriptorSetLayout dsl[]={kernels[0].dsl,kernels[1+side].dsl};
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool=a.pool;sa.descriptorSetCount=2;sa.pSetLayouts=dsl;
        VK(vkAllocateDescriptorSets(dev,&sa,a.sets));
        // Count writes into the same map and output allocations as the consumer.
        const u links[]={2,7,6};
        for(u step=0;step<2;++step){
            auto &k=kernels[step?side+1:0];
            for(u j=0;j<k.n;++j){
                const u i=step?j:links[j];
                VkDescriptorBufferInfo db{buf[i],0,buffers[i].size()};
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet=a.sets[step];w.dstBinding=j;w.descriptorCount=1;
                w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&db;
                vkUpdateDescriptorSets(dev,1,&w,0,nullptr);
            }
        }
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool=cp;ca.commandBufferCount=2;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VK(vkAllocateCommandBuffers(dev,&ca,a.cmds));
        for(u rep=0;rep<2;++rep){
            auto cmd=a.cmds[rep];
            VkCommandBufferBeginInfo start{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK(vkBeginCommandBuffer(cmd,&start));
            auto fence=[&](VkAccessFlags src,VkAccessFlags dst,VkPipelineStageFlags stage){
                VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                b.srcAccessMask=src;b.dstAccessMask=dst;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,stage,0,1,&b,0,nullptr,0,nullptr);
            };
            constexpr auto rw=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
            for(u iter=0;iter<(rep?repeats:1u);++iter){
                // Include the last consumer of the preceding submission.
                fence(rw,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                for(u step=0;step<2;++step){
                    auto &k=kernels[step?side+1:0];
                    auto &push=step?pc:count_pc;
                    CHECK(k.size==push.size()*sizeof(u));
                    if(step) fence(VK_ACCESS_SHADER_WRITE_BIT,rw,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,k.pipe);
                    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,k.layout,0,1,&a.sets[step],0,nullptr);
                    vkCmdPushConstants(cmd,k.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,k.size,push.data());
                    vkCmdDispatch(cmd,step?36:1,step?G:1,1);
                }
            }
            fence(VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT,VK_PIPELINE_STAGE_HOST_BIT);
            VK(vkEndCommandBuffer(cmd));
        }
    }
};
u raw(float x){u v;memcpy(&v,&x,4);return v;}
#include "tb.inc"
int main(int argc,char**) try{
    CHECK(argc==1 && getenv("N2_WAVE_COMPARE") && pins.size()==2);
#ifdef N2_SOFT
    CHECK(string(getenv("N2_WAVE_COMPARE"))=="soft-rows-v1");
#else
    CHECK(string(getenv("N2_WAVE_COMPARE"))=="guarded-rows-v1");
#endif
    for(const auto &entry:pins)load(entry.first);
    Cpu cpu;
    tb_test(cpu);
    CHECK(cpu.pairs==2);
#ifdef N2_SOFT
    CHECK(cpu.dispatches==16 && cpu.samples==0);
#else
    CHECK(cpu.dispatches==128 && cpu.samples==12);
#endif
    cout<<"paired="<<cpu.pairs<<" actual_dispatches="<<cpu.dispatches<<" samples="<<cpu.samples<<endl;
    cout<<"failures=0"<<endl;
    return 0;
}catch(const exception &e){cerr<<"FAIL "<<e.what()<<endl;return 1;}
