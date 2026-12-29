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
        bool owned[8]{};
        const vector<Bytes> *inputs=nullptr;
        function<void(const Bytes&,const Bytes&)> verify;
    } arms[2];
    static constexpr bool shared=true;
    VkPhysicalDeviceLimits limits{};
    u pairs=0, samples=0, dispatches=0, validations=0;
    static constexpr u repeats=1;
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
        ++validations;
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
        // Both descriptor sets still exist here. Aliasing is legal only on equal immutable inputs.
        for (u i=0;i<8;++i) {
            CHECK(arms[0].owned[i]);
            CHECK(arms[1].owned[i]==(!shared || i>=6));
            for (u j=0;j<8;++j) {
                const bool alias=shared && i==j && i<6;
                CHECK((arms[0].alloc[i]==arms[1].alloc[j])==alias);
                CHECK((arms[0].buf[i]==arms[1].buf[j])==alias);
            }
        }
        // Re-poison before every submission, then verify every result after the timer.
        auto measure=[&](u side){
            for (u i:{6u,7u}) memset(arms[side].mapped[i],0xcd,arms[side].inputs->at(i).size());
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
        for(u s:{1u,0u}){
            Arm &a=arms[s];
            vkFreeCommandBuffers(dev,cp,2,a.cmds);
            vkDestroyDescriptorPool(dev,a.pool,nullptr);
            for(u i=0;i<8;i++){
                if(!a.owned[i]){
                    CHECK(shared && s==1 && i<6);
                    continue;
                }
                vkUnmapMemory(dev,a.alloc[i]);
                vkDestroyBuffer(dev,a.buf[i],nullptr);
                vkFreeMemory(dev,a.alloc[i],nullptr);
            }
            a=Arm{};
        }
        ++pairs;
    }
