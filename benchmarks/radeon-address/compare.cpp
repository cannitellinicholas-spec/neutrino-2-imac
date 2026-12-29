#include <chrono>
#include <functional>
#include <unistd.h>
// MoltenVK, v12.0 vs v12.5 pinned SPIR-V modules. Run only under the reserved operation owner.
#include <cstddef>
#include <CommonCrypto/CommonDigest.h>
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
    unsigned char out[CC_SHA256_DIGEST_LENGTH];
    CHECK(CC_SHA256(b.data(),static_cast<CC_LONG>(b.size()),out)==out);
    string result;
    for(unsigned char x:out) {result+="0123456789abcdef"[x>>4];result+="0123456789abcdef"[x&15];}
    return result;
}
static const map<string,pair<size_t,string>> pins={
    {"base_mul_mat_id_tb.spv",{16548,"5f2a78d20da08a08628e3d2f4cff1b1b0fe5ad3673caad8d1de6d19497a668b0"}},
    {"base_mul_mat_id_tb_rot.spv",{5680,"72d8759a2adcb53e8470609633f1e368509b4e1c2672c088f69eb0d45c28b625"}},
    {"candidate_mul_mat_id_tb.spv",{16876,"b06bba8cc0fc3d4fe6dff40d3af2e9dac43092a9c625b24c4c3d3e714638caa2"}},
    {"candidate_mul_mat_id_tb_rot.spv",{6008,"48995d5576394582b557850ce9cbdb4458da5a69939c9fafe5b40cd428390bba"}},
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
    // Two pipelines per arm. Specializations are matched across each pair.
    struct Kernel {
        VkDescriptorSetLayout dsl{};
        VkPipelineLayout layout{};
        VkPipeline pipe{};
        u n=0, size=0;
    } kernels[4];
    struct Arm {
        VkDescriptorPool pool{};
        VkDescriptorSet sets[2]{};
        VkCommandBuffer cmds[2]{};
        VkBuffer buf[11]{};
        VkDeviceMemory alloc[11]{};
        void *mapped[11]{};
        bool owned[11]{};
        const vector<Bytes> *inputs=nullptr;
        function<void(const Bytes&,const Bytes&)> verify;
    } arms[2];
    static constexpr bool shared=true;
    VkPhysicalDeviceLimits limits{};
    u pairs=0, samples=0, dispatches=0, validations=0;
    static constexpr u repeats=1;
    VkDeviceSize allocated=0;
    int64_t submit(u side,u rep) {
        Arm &a=arms[side];
        CHECK(a.inputs && rep<2);
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        sub.commandBufferCount=1;sub.pCommandBuffers=&a.cmds[rep];
        auto start=chrono::steady_clock::now();
        VK(vkQueueSubmit(queue,1,&sub,VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(queue));
        auto stop=chrono::steady_clock::now();
        dispatches+=2*(rep?repeats:1);
        return chrono::duration_cast<chrono::nanoseconds>(stop-start).count();
    }
    void validate(u side){
        Arm &a=arms[side];
        const auto &buf=*a.inputs;
        for(u i=0;i<9;++i) CHECK(memcmp(buf[i].data(),a.mapped[i],buf[i].size())==0);
        auto bytes=[&](u i){
            auto *p=static_cast<const uint8_t*>(a.mapped[i]);
            return Bytes(p,p+buf[i].size());
        };
        a.verify(bytes(9),bytes(10));
        ++validations;
    }
    // Inject two valid address errors after all timing, one per pipeline.
    // The unmodified reference must reject each result. Restore inputs.
    void wrong_route(u input, u offset, u len, u output) {
        Arm & a=arms[1];
        auto *p=static_cast<uint8_t*>(a.mapped[input]);
        const auto & in=a.inputs->at(input);
        CHECK(len && len<=offset && offset+len<=in.size());
        auto *dst=static_cast<uint8_t*>(a.mapped[output]);
        const size_t out=a.inputs->at(output).size();
        Bytes good(dst,dst+out);
        swap_ranges(p,p+len,p+offset);
        submit(1,0);
        CHECK(memcmp(good.data(),dst,out)!=0);
        memcpy(p,in.data(),in.size());
    }
    void pair(const string &key, u pitch, u cols){
        CHECK(arms[0].inputs && arms[1].inputs);
        for (u i=0;i<9;++i) CHECK(arms[0].inputs->at(i)==arms[1].inputs->at(i));
        for (u s:{0u,1u}){
            // One isolated validation, then re-poison before repeating the chain.
            submit(s,0);
            validate(s);
            for(u i:{9u,10u})memset(arms[s].mapped[i],0xcd,arms[s].inputs->at(i).size());
            submit(s,1);
            validate(s);
        }
        // Both descriptor sets still exist here. Aliasing is legal only on equal immutable inputs.
        for (u i=0;i<11;++i) {
            CHECK(arms[0].owned[i]);
            CHECK(arms[1].owned[i]==(!shared || i>=9));
            for (u j=0;j<11;++j) {
                const bool alias=shared && i==j && i<9;
                CHECK((arms[0].alloc[i]==arms[1].alloc[j])==alias);
                CHECK((arms[0].buf[i]==arms[1].buf[j])==alias);
            }
        }
        // Re-poison before every submission, then verify every result after the timer.
        auto measure=[&](u side){
            for (u i:{9u,10u}) memset(arms[side].mapped[i],0xcd,arms[side].inputs->at(i).size());
            const auto ns=submit(side,1);
            validate(side);
            return ns;
        };
        for (u k=0;k<6;k++){
            u lead=k&1;
            int64_t durations[4];
            for(u j=0;j<4;++j) durations[j]=measure(lead^(j==1||j==2));
            ++samples;
            cout<<"SAMPLE "<<key<<" "<<repeats<<" "<<k<<" "<<lead;
            for(auto n:durations){CHECK(n>0);cout<<" "<<n;}
            cout<<endl;
        }
        if (key=="padded"){
            wrong_route(1,4,4,9);
            wrong_route(6,pitch*4,cols*4,10);
            submit(1,0);validate(1);
        }
        for(u s:{1u,0u}){
            Arm &a=arms[s];
            vkFreeCommandBuffers(dev,cp,2,a.cmds);
            vkDestroyDescriptorPool(dev,a.pool,nullptr);
            for(u i=0;i<11;i++){
                if(!a.owned[i]){
                    CHECK(shared && s==1 && i<9);
                    continue;
                }
                vkUnmapMemory(dev,a.alloc[i]);
                vkDestroyBuffer(dev,a.buf[i],nullptr);
                vkFreeMemory(dev,a.alloc[i],nullptr);
            }
            a=Arm{};
        }
        clear();
        cout<<"N2_BOUND "<<key<<" "<<allocated<<endl;
        allocated=0;
        ++pairs;
    }

    Cpu() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion=VK_API_VERSION_1_2;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&ai; VK(vkCreateInstance(&ci,nullptr,&inst));
        u count=0;VK(vkEnumeratePhysicalDevices(inst,&count,nullptr));CHECK(count==1);
        VK(vkEnumeratePhysicalDevices(inst,&count,&pd));
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pd,&p);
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

    }
    ~Cpu(){
        vkDestroyCommandPool(dev,cp,nullptr);
        clear();
        vkDestroyDevice(dev,nullptr);vkDestroyInstance(inst,nullptr);
    }
    void clear(){
        for(auto &k:kernels){
            vkDestroyPipeline(dev,k.pipe,nullptr);
            vkDestroyPipelineLayout(dev,k.layout,nullptr);
            vkDestroyDescriptorSetLayout(dev,k.dsl,nullptr);
            k=Kernel{};
        }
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
             const vector<u> &rot_spec,const vector<u> &rot_pc,u vectors,u G,
             function<void(const Bytes&,const Bytes&)> verify){
        CHECK(side<2 && buffers.size()==11 && pc.size()==9 && rot_pc.size()==5);
        CHECK(spec.size()==6 && rot_spec.size()==4);
        CHECK(pc[0]==2304 && limits.maxComputeWorkGroupCount[0]>=max(36u,vectors) && pc[2]==8 && pc[3]==128);
        CHECK(G && G<=limits.maxComputeWorkGroupCount[1]);
        const string prefix=string(side?"candidate":"base")+"_mul_mat_id_tb";
        create(kernels[2*side],prefix+"_rot.spv",rot_spec,4,20);
        create(kernels[2*side+1],prefix+".spv",spec,8,36);
        for(auto &b:buffers) CHECK(!b.empty() && b.size()<=limits.maxStorageBufferRange);
        Arm &a=arms[side];CHECK(!a.inputs);a.inputs=&buffers;a.verify=verify;
        auto &buf=a.buf;auto &mapped=a.mapped;auto &alloc=a.alloc;
        const u n=11;
        for(u i=0;i<n;++i){
            if(shared && side==1 && i<9){
                const auto &owner=arms[0];
                CHECK(owner.owned[i] && owner.inputs && buffers[i]==owner.inputs->at(i));
                CHECK(owner.buf[i] && owner.alloc[i] && owner.mapped[i]);
                buf[i]=owner.buf[i];alloc[i]=owner.alloc[i];mapped[i]=owner.mapped[i];
                continue;
            }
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
            CHECK(ma.allocationSize>=bi.size && req.alignment && !(req.alignment&(req.alignment-1)));
            constexpr VkDeviceSize cap=16u*1024u*1024u;
            CHECK(ma.allocationSize<=cap-allocated);
            allocated+=ma.allocationSize;
            VK(vkAllocateMemory(dev,&ma,nullptr,&alloc[i]));
            a.owned[i]=true;
            VK(vkBindBufferMemory(dev,buf[i],alloc[i],0));
            VK(vkMapMemory(dev,alloc[i],0,bi.size,0,&mapped[i]));
            memcpy(mapped[i],buffers[i].data(),bi.size);
        }
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,12};
        VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        di.maxSets=2;di.poolSizeCount=1;di.pPoolSizes=&ps;
        VK(vkCreateDescriptorPool(dev,&di,nullptr,&a.pool));
        VkDescriptorSetLayout dsl[]={kernels[2*side].dsl,kernels[2*side+1].dsl};
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool=a.pool;sa.descriptorSetCount=2;sa.pSetLayouts=dsl;
        VK(vkAllocateDescriptorSets(dev,&sa,a.sets));
        // Both stages bind Y (10). Each submission writes its own rotation.
        const u links[2][8]={{6,7,8,10},{0,10,1,2,3,4,9,5}};
        for(u step=0;step<2;++step){
            auto &k=kernels[2*side+step];
            for(u j=0;j<k.n;++j){
                const u i=links[step][j];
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
                    auto &k=kernels[2*side+step];
                    auto &push=step?pc:rot_pc;
                    CHECK(k.size==push.size()*sizeof(u));
                    if(step) fence(VK_ACCESS_SHADER_WRITE_BIT,rw,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,k.pipe);
                    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,k.layout,0,1,&a.sets[step],0,nullptr);
                    vkCmdPushConstants(cmd,k.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,k.size,push.data());
                    vkCmdDispatch(cmd,step?36:vectors,step?G:1,1);
                }
            }
            fence(VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT,VK_PIPELINE_STAGE_HOST_BIT);
            VK(vkEndCommandBuffer(cmd));
        }
    }
};
u raw(float x){u v;memcpy(&v,&x,4);return v;}
constexpr u poison = 0xcdcdcdcdu;
Bytes bytes(const vector<u>& w) {
    Bytes b(4*w.size());
    memcpy(b.data(),w.data(),b.size());
    return b;
}
void compare(const char* stage, const Bytes & b, const vector<u> & w) {
    CHECK(4*w.size() == b.size());
    for(size_t i=0;i<w.size();++i) {
        u got; memcpy(&got,b.data()+4*i,4);
        if(got!=w[i]) {
            cerr<<stage<<" wrong word "<<i<<": "<<hex<<got<<" expected "<<w[i]<<endl;
            throw runtime_error(stage);
        }
    }
}
// Compare the real rotation outputs, then feed each arm's own bytes into its
// multiply. Check a separately computed host result including all padding.
void trial(Cpu & cpu, string name, u n, u tokens, u nb, bool padded,
           bool permuted, bool grouped, u split) {
    constexpr u used=8, experts=8, rows=2304, ids_stride=128, head=16;
    CHECK((nb==1 || nb==used) && (n==576 || n==2304));
    CHECK(!permuted || nb==used);
    CHECK(!grouped || (tokens>1 && tokens<=4 && split==1));
    const u nh=n/9, tiles=n/576, vectors=nb*tokens, slots=used*tokens;
    const u pitch=n+(padded?13:0), ys=head+n+(padded?8:0);
    const u bu=nb==1 ? 0 : permuted ? tokens*pitch+5 : pitch;
    const u bt=permuted ? pitch : nb*pitch+(padded?7:0);
    const u du=rows+(padded?7:0), dt=used*du+(padded?11:0);
    const u div=nh==64?8:16;
    vector<u> b((tokens-1)*bt+(nb-1)*bu+n,poison), sign(n), q(81,0);
    vector<u> y(vectors*ys,poison), dst(tokens*dt,poison);
    vector<int> rotated(vectors*n);
    for(u i=0;i<n;++i) sign[i]=raw(i%3 ? -1.f : 1.f);
    // Reversed signed permutation Q. Three isolated dyadic inputs in each
    // block let us derive every output directly via Hadamard parity.
    for(u j=0;j<9;++j) q[(8-j)*9+j]=raw(j%2?-1.f:1.f);
    for(u g=0;g<vectors;++g) {
        const u offset=(g/nb)*bt+(g%nb)*bu;
        fill_n(b.begin()+offset,n,0);
        int sum=0;
        for(u j=0;j<9;++j) {
            const int a=1+int((g+2*j)%5), c=1+int((g*3+j)%4);
            const u loc=1+((g*11+j*7)%(nh-2));
            for(u k : {0u,loc,nh-1}) {
                const u i=j*nh+k;
                const int z=k==0 ? a : k==loc ? c : -1;
                b[offset+i]=raw(float(i%3 ? -z : z));
            }
            for(u k=0;k<nh;++k) {
                const int v=(a+(__builtin_parity(k&loc)?-c:c)+(__builtin_parity(k)?1:-1))*(j%2?-1:1);
                const u i=(8-j)*nh+k;
                rotated[g*n+i]=v;
                y[g*ys+head+i]=raw(float(v)/div);
                sum+=v;
            }
        }
        y[g*ys]=raw(128.f*sum/div);
    }
    vector<u> ids(tokens*ids_stride,poison), index, data, book(1024), scales(experts*rows);
    vector<vector<u>> route(experts);
    for(u t=0;t<tokens;++t) for(u s=0;s<used;++s) {
        const u e=(s*3+5*t+7)%experts;
        ids[t*ids_stride+s]=e;
        route[e].push_back((t<<16)|s);
    }
    const u map_rows=1+2*experts;
    vector<u> map(map_rows+4*experts,poison);
    map[0]=experts;
    for(u e=0;e<experts;++e) {
        map[1+2*e]=e; map[2+2*e]=tokens;
        if(grouped) copy(route[e].begin(),route[e].end(),map.begin()+map_rows+4*e);
    }
    u seed=0x86f31ab7u;
    auto rnd=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
    int cb[4096];
    for(u i=0;i<4096;++i) {
        cb[i]=int(rnd()%127)-63;
        book[i/4]|=u(static_cast<uint8_t>(cb[i]))<<(8*(i%4));
    }
    for(u e=0;e<experts;++e) {
        const u rate=4+e%5, nw=(144*rate+31)/32;
        index.push_back(u(data.size())); index.push_back(rate);
        for(u i=0;i<tiles*rows*nw;++i) data.push_back(rnd());
        for(u r=0;r<rows;++r) {
            const int scale=1+int((r+e)%4);
            scales[e*rows+r]=raw(float(scale)/128);
            vector<int> dots(tokens,0);
            for(u tile=0;tile<tiles;++tile) {
                const u base=index[2*e]+(r/32*tiles+tile)*32*nw+r%32;
                for(u step=0;step<144;++step) {
                    const u end=16*(rate&1)+(step+1)*rate;
                    const u k=(end-1)/32, prev=k?k-1:nw-1;
                    const uint64_t w=(uint64_t(data[base+32*prev])<<32)|data[base+32*k];
                    u m=u(w>>(32*(k+1)-end))&0xffffu;
                    m^=m>>8;m=(m*0x88b5u)&0xffffu;m^=m>>7;m=(m*0xdb2du)&0xffffu;m^=m>>9;
                    for(u j=0;j<4;++j) {
                        const int a=cb[4*(m&1023)+((j+(m>>14))&3)];
                        const int coeff=((m>>(10+j))&1)?-a:a;
                        for(u t=0;t<tokens;++t) {
                            const u slot=route[e][t]&65535;
                            const u vec=t*nb+(nb==1?0:slot);
                            dots[t]+=coeff*rotated[vec*n+tile*576+step*4+j];
                        }
                    }
                }
            }
            for(u t=0;t<tokens;++t)
                dst[t*dt+(route[e][t]&65535)*du+r]=raw(float(dots[t]*scale)/(128*div));
        }
    }
    vector<u> rot_spec{n,9,16,256}, rot_pc{nb,bu,bt,ys,raw(1.f/div)};
    vector<u> spec{split,grouped?4u:1u,u(grouped),64*split,grouped?2u:1u,64};
    vector<u> pc{rows,tiles,used,ids_stride,nb==1?0:ys/4,nb*ys/4,du,dt,grouped?map_rows:0};
    // Leave a 128-byte sentinel tail in addition to logical row padding.
    const u dst_words=dst.size(), rot_words=y.size();
    dst.resize(dst_words+32,poison);y.resize(rot_words+32,poison);
    vector<Bytes> inputs{bytes(data),bytes(ids),bytes(index),bytes(scales),bytes(book),
                         bytes(map),bytes(b),bytes(sign),bytes(q),Bytes(4*dst.size(),0xcd),Bytes(4*y.size(),0xcd)};
    for(u side=0;side<2;++side) {
        cpu.run(side,inputs,spec,pc,rot_spec,rot_pc,vectors,grouped?experts:slots,
            [&](const Bytes & d, const Bytes & r){compare("rotation",r,y);compare("multiply",d,dst);});
    }
    cpu.pair(name,bu,n);
    cout<<"PASS "<<name<<" columns="<<n<<" tokens="<<tokens<<" nb="<<nb
        <<" grouped="<<grouped<<" split="<<split<<" rot="<<vectors*(n+1)<<" dst="<<slots*rows
        <<" padding="<<rot_words+dst_words-vectors*(n+1)-slots*rows<<endl;
}
int main(int argc, char **) try {
    CHECK(argc==1 && getenv("N2_WAVE_COMPARE") && pins.size()==4);
    CHECK(string(getenv("N2_WAVE_COMPARE"))=="guarded-address125-v1");
    cout<<"N2_PID "<<getpid()<<endl;
    for(const auto &entry:pins) {
        load(entry.first);
        cout<<"N2_MODULE "<<entry.first<<" "<<entry.second.second<<endl;
    }
    Cpu cpu;
    trial(cpu,"broadcast",2304,1,1,false,false,false,4);
    trial(cpu,"packed",576,1,8,false,false,false,1);
    trial(cpu,"padded",576,3,8,true,false,false,1);
    trial(cpu,"permuted",576,3,8,true,true,true,1);
    trial(cpu,"zero_stride",2304,3,1,true,false,true,1);
    trial(cpu,"multi_packed",576,4,8,false,false,true,1);
    CHECK(cpu.pairs==6 && cpu.samples==36 && cpu.dispatches==342 && cpu.validations==169);
    cout<<"cases=6 dispatches=342 rejected_controls=2 failures=0"<<endl;
    return 0;
} catch(const exception& e) {
    cerr<<"FAIL "<<e.what()<<endl;
    return 1;
}
