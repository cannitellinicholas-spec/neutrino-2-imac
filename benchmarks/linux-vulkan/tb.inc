// T078. Count and grouped TB share a map in one command buffer per arm.
// Keep all reference data alive until the last verification in cpu.pair.
void tb_test(Cpu &cpu,const string &shape) {
    auto f32bits=[](float x) { u b; memcpy(&b,&x,4); return b; };
    constexpr u E = 128, U = 8, R = 2304, stride = 128, poison = 0xcdcdcdcdu;
    const u endian = 1;
    CHECK(sizeof(float) == 4 && *reinterpret_cast<const uint8_t *>(&endian) == 1);
    auto bytes = [](const vector<u> &v) {
        Bytes result(v.size()*sizeof(u));
        memcpy(result.data(), v.data(), result.size());
        return result;
    };
    u cases = 0, checked = 0, routes = 0;
    // Change only routing across matched cases. Compare every other input byte.
    vector<Bytes> prior;
    auto trial = [&](u T, u K, u tiles, bool skew) {
        const u N = T*U, cols = 576*tiles, nb = tiles == 4 ? 1u : U;
        const u ys = 16+cols;
        u seed = 0x635badecU ^ (T<<12) ^ tiles;
        auto rnd = [&]() -> u {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            return seed;
        };
        // Physically 128 words per token. Only the first eight are routed.
        // No -1 entries: count's skipped-row path would modify its third binding.
        vector<u> ids(size_t(T)*stride, 0xdeadbeefu), counts(E, 0);
        for (u t = 0; t < T; ++t) {
            for (u slot = 0; slot < U; ++slot) {
                const u ordinal = skew ? (slot<4 ? slot : 4+(4*t+slot-4)%12) : (t*U+slot)%K;
                const u e = (127 + 29*ordinal)%E;
                ids[t*stride+slot] = e;
                ++counts[e];
            }
        }
        CHECK(counts[127] && K>=U && K<=min(E,N));
        CHECK(count(counts.begin(),counts.end(),0u)==E-K);
        for (u i=0; i<K; ++i) {
            const u expected_count = skew ? (i<4 ? 32 : i<12 ? 11 : 10) : N/K;
            CHECK(counts[(127+29*i)%E]==expected_count);
        }
        for (u t=0;t<T;++t) for (u a=0;a<U;++a) for (u b=a+1;b<U;++b)
            CHECK(ids[t*stride+a]!=ids[t*stride+b]);
        vector<u> index, data, sc(E*R), book(1024);
        vector<int> scales(E*R);
        // Unused IDs get a legal alias to the first packed expert.
        // Their zero scales and strict count-map checks prevent credit for a stale route.
        CHECK((K==8 || K==16) && T==32 && (tiles==2 || tiles==4));
        for (u e = 0; e < E; ++e) {
            if (counts[e]==0) { index.push_back(0); index.push_back(4); continue; }
            const u rate = 4+e%5, nw = (144*rate+31)/32;
            index.push_back(u(data.size()));
            index.push_back(rate);
            for (u i = 0; i < tiles*R*nw; ++i) data.push_back(rnd());
            for (u r = 0; r < R; ++r) {
                scales[e*R+r] = 1+int((13*e+r)%8);
                sc[e*R+r] = f32bits(float(scales[e*R+r])/128);
            }
        }
        CHECK(data.size()==tiles*(K==8?470016:951552));
        CHECK(index.size()==2*E);
        for(u e=0;e<E;++e){
            CHECK(index[2*e]+tiles*R*((144*index[2*e+1]+31)/32)<=data.size());
        }
        // Signed, unmodified codebook. The shader adds the 128 bias internally.
        // -128 is excluded because the packed sign flip would carry across bytes.
        vector<int> cb(4096);
        for (u i = 0; i < cb.size(); ++i) {
            cb[i] = int(rnd()%255) - 127;
            book[i/4] |= u(static_cast<uint8_t>(cb[i])) << (8*(i%4));
        }
        // Synthetic post-rotation y vectors, in units of 1/16. Keep 16 header
        // floats per vector, word 0 = 128*sum(y). TB strides use vec4 units.
        vector<int16_t> inputs(size_t(T)*nb*cols);
        vector<u> y(size_t(T)*nb*ys, 0);
        for (u v = 0; v < T*nb; ++v) {
            int sum = 0;
            for (u i = 0; i < cols; ++i) {
                const int a = int(rnd()%11)-5;
                inputs[v*cols+i] = a;
                y[v*ys+16+i] = f32bits(float(a)/16);
                sum += a;
            }
            y[v*ys] = f32bits(float(128*sum)/16);
        }
        // Independent B3 CPU tile convention (ggml-cpu/ops.cpp:10082).
        // Form each step's 16-bit state directly from its end bit. The previous
        // word wraps on the first even-rate steps. Then rotate/sign signed bytes.
        // All integer sums, including the biased shader sum, fit exactly in f32:
        // 2304*255*5 < 2^24, and 2304*127*5*8 < 2^24 after scaling.
        vector<u> expected(size_t(N)*R);
        // Keep token-major slots independent of either count shader's map.
        vector<u> assignments[E];
        for (u p = 0; p < N; ++p) assignments[ids[(p/U)*stride+p%U]].push_back(p);
        vector<int16_t> row(cols);
        for (u e = 0; e < E; ++e) {
            if (assignments[e].empty()) continue;
            const u rate = index[2*e+1], nw = (144*rate+31)/32;
            for (u r = 0; r < R; ++r) {
                for (u tile = 0; tile < tiles; ++tile) {
                    const u base = index[2*e] + (r/32*tiles + tile)*32*nw + r%32;
                    for (u step = 0; step < 144; ++step) {
                        const u end = 16*(rate&1) + (step+1)*rate;
                        const u k = (end-1)/32;
                        const u prev = k ? k-1 : nw-1;
                        const uint64_t w = (uint64_t(data[base+32*prev])<<32) | data[base+32*k];
                        u m = u(w >> (32*(k+1)-end)) & 0xffffu;
                        m ^= m>>8;
                        m = (m*0x88b5u)&0xffffu;
                        m ^= m>>7;
                        m = (m*0xdb2du)&0xffffu;
                        m ^= m>>9;
                        for (u j = 0; j < 4; ++j) {
                            const int a = cb[4*(m&1023) + ((j+(m>>14))&3)];
                            const int coeff = ((m>>(10+j))&1) ? -a : a;
                            row[tile*576+4*step+j] = int16_t(coeff);
                        }
                    }
                }
                for (u p : assignments[e]) {
                    const u vec = (p/U)*nb + (nb == 1 ? 0 : p%U);
                    const int16_t * x = inputs.data() + vec*cols;
                    int dot = 0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                    for (u i = 0; i < cols; ++i) dot += int(row[i])*int(x[i]);
                    expected[p*R+r] = f32bits(float(dot*scales[e*R+r])/2048);
                }
            }
        }
        const Bytes packed_ids = bytes(ids);
        const size_t out_bytes = size_t(N)*R*4;
        const string key="T"+to_string(T)+"-K"+to_string(K)+"-C"+to_string(cols)+(skew?"-skew":"-even");
        vector<Bytes> buffers[2];
        vector<u> spec[2], pc[2], count_pc[2];
        function<void(const Bytes &, const Bytes &)> verify[2];
        u groups[2]={0,0};
        for (int side=0;side<2;++side) {
            const u nv=side==0 ? 32u : 8u, block=side==0 ? 4u : 2u;
            // G is the dispatch capacity, including groups that exit early.
            const u G=min(N,(N+nv-1)/nv+min(E,N)-1);
            const u offset=1+2*G, map_words=offset+G*nv;
            u used=0;
            for (u c:counts) used+=(c+nv-1)/nv;
            CHECK(used==(side==0 ? K : skew ? 40u : 32u) && used<=G);
            CHECK(G==(side==0 ? 135u : 159u));
            groups[side]=used;
            count_pc[side]={U,T,1,stride,0,E,1,3,nv,offset,R,R,R*U};
            spec[side]={1,nv,1,64,block,64};
            pc[side]={R,tiles,U,stride,nb==1?0u:ys/4,nb*ys/4,R,R*U,offset};
            buffers[side]={bytes(data),bytes(y),packed_ids,bytes(index),bytes(sc),bytes(book),
                           Bytes(out_bytes+128,0xcd),Bytes(size_t(map_words)*4+128,0xcd)};
            // Local counters only. Repeated validation allows the producer to
            // permute packed slots arbitrarily within each expert's tiles.
            verify[side]=[=,&counts,&ids,&expected](const Bytes &out,const Bytes &map) {
                const size_t map_bytes=size_t(map_words)*4;
                CHECK(out.size()==out_bytes+128 && map.size()==map_bytes+128);
                for (size_t j=0;j<128;++j) {
                    CHECK(out[out_bytes+j]==0xcd && map[map_bytes+j]==0xcd);
                }
                vector<u> m(map_words);
                memcpy(m.data(),map.data(),map_bytes);
                CHECK(m[0]==used);
                vector<u> seen(N,0);
                u tile=0;
                for (u e=0;e<E;++e) {
                    for (u start=0;start<counts[e];start+=nv,++tile) {
                        const u valid=min(nv,counts[e]-start);
                        CHECK(tile<used && m[1+2*tile]==e && m[2+2*tile]==valid);
                        for (u v=0;v<nv;++v) {
                            const u packed=m[offset+tile*nv+v];
                            if (v>=valid) {
                                CHECK(packed==poison);
                                continue;
                            }
                            const u t=packed>>16, slot=packed&0xffffu;
                            CHECK(t<T && slot<U && ids[t*stride+slot]==e);
                            CHECK(seen[t*U+slot]==0);
                            seen[t*U+slot]=1;
                        }
                    }
                }
                CHECK(tile==used && count(seen.begin(),seen.end(),1u)==N);
                for (u j=1+2*used;j<offset;++j) CHECK(m[j]==poison);
                for (u j=offset+used*nv;j<map_words;++j) CHECK(m[j]==poison);
                // Both outputs must match the same independent scalar bytes.
                for (u i=0;i<N*R;++i) {
                    u got;
                    memcpy(&got,out.data()+i*4,4);
                    if(got==poison || got!=expected[i]) { cerr<<"mismatch at "<<i<<" got "<<got<<" expected "<<expected[i]<<endl; CHECK(false); }
                }
            };
            cpu.run(side,buffers[side],spec[side],pc[side],count_pc[side],G,verify[side]);
        }
        if (K==8) { CHECK(!skew && prior.empty()); } else if (!skew) {
            CHECK(prior.empty());
            prior.assign(buffers[0].begin(),buffers[0].begin()+6);
        } else {
            CHECK(prior.size()==6);
            for(u i=0;i<6;++i) CHECK((prior[i]==buffers[0][i])==(i!=2));
            prior.clear();
        }
        cpu.pair(key);
        cout<<"CASE "<<key<<" groups32="<<groups[0]<<" groups8="<<groups[1]<<endl;
        routes+=2*N;
        checked+=N*R;
        ++cases;
    };
    if (shape=="eight") {
        trial(32,8,2,false);
        trial(32,8,4,false);
    } else {
        CHECK(shape=="down" || shape=="gate");
        const u tiles=(shape=="down"?2u:4u);
        trial(32,16,tiles,false);
        trial(32,16,tiles,true);
    }
    CHECK(prior.empty() && cases==2 && checked==1179648 && routes==1024);
    cout<<"T078 PASS cases="<<cases<<" mapped="<<routes<<" bit_equal_f32="<<checked<<endl;
}
