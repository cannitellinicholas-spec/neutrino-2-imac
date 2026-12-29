    // One pipeline per specialization. Only sets and storage vary by case.
    struct Kernel {
        VkDescriptorSetLayout dsl{};
        VkPipelineLayout layout{};
        VkPipeline pipe{};
        u n=0, size=0;
    } kernels[3];
    struct Arm {
        VkDescriptorPool pool{};
        VkDescriptorSet sets[2]{};
        VkCommandBuffer cmds[2]{};
        VkBuffer buf[8]{};
        VkDeviceMemory alloc[8]{};
        void *mapped[8]{};
        const vector<Bytes> *inputs=nullptr;
        function<void(const Bytes&,const Bytes&)> verify;
    } arms[2];
    VkPhysicalDeviceLimits limits{};
    u pairs=0, samples=0, dispatches=0;
#ifdef N2_SOFT
    static constexpr u repeats=1;
#else
    static constexpr u repeats=1;
#endif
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
        for(u i=0;i<6;++i) CHECK(memcmp(buf[i].data(),a.mapped[i],buf[i].size())==0);
        auto bytes=[&](u i){
            auto *p=static_cast<const uint8_t*>(a.mapped[i]);
            return Bytes(p,p+buf[i].size());
        };
        a.verify(bytes(6),bytes(7));
    }
    void pair(const string &key){
        CHECK(arms[0].inputs && arms[1].inputs);
        for (u i=0;i<6;++i) CHECK(arms[0].inputs->at(i)==arms[1].inputs->at(i));
        for (u s:{0u,1u}){
            // One isolated validation, then re-poison before repeating the chain.
            submit(s,0);
            validate(s);
            for(u i:{6u,7u})memset(arms[s].mapped[i],0xcd,arms[s].inputs->at(i).size());
            submit(s,1);
            validate(s);
        }
#ifndef N2_SOFT
        for (u s:{0u,1u,1u,0u}) submit(s,1);
        for (u k=0;k<6;k++){
            u lead=k&1;
            int64_t durations[4];
            for(u j=0;j<4;++j) durations[j]=submit(lead^(j==1||j==2),1);
            ++samples;
            cout<<"SAMPLE "<<key<<" "<<repeats<<" "<<k<<" "<<lead;
            for(auto n:durations){CHECK(n>0);cout<<" "<<n;}
            cout<<endl;
        }
#endif
        for (u s:{0u,1u}){
            validate(s);
            Arm &a=arms[s];
            vkFreeCommandBuffers(dev,cp,2,a.cmds);
            vkDestroyDescriptorPool(dev,a.pool,nullptr);
            for (u i=0;i<8;i++){
                vkUnmapMemory(dev,a.alloc[i]);
                vkDestroyBuffer(dev,a.buf[i],nullptr);
                vkFreeMemory(dev,a.alloc[i],nullptr);
            }
            a=Arm{};
        }
        ++pairs;
    }
