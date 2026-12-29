"""Inspect CMake's generated SPIR-V and byte arrays without opening a GPU."""
import argparse, hashlib, re, subprocess
from pathlib import Path

PINS={
    'inkling2_mix3':'1281bb9f526466e29ef05cb09cdefb99bf13f9c24794bbf1a7cb4a37eb51394a',
    'inkling2_mix3_sub':'698a7c36512861437f12686ae097a16666a125dc556e72d6e44240e58d229e4c',
    'inkling2_ctrl_pair':'63e1c3dd81df27f5076d7f47d60f7ff22e02561bc90e8212d64ab8c0e8d63931',
    'count_experts':'d184a3d71ad8da8bb65237a87327f3e295b5299e7cdae0710949a78e33c61165',
    'mul_mat_id_tb':'5f2a78d20da08a08628e3d2f4cff1b1b0fe5ad3673caad8d1de6d19497a668b0',
    'mul_mat_id_tb_rot':'72d8759a2adcb53e8470609633f1e368509b4e1c2672c088f69eb0d45c28b625'
}

def require(val, reason):
    if not val: raise ValueError(reason)

def check(name, vk):
    path=vk/'vulkan-shaders.spv'/(name+'.spv')
    raw=path.read_bytes()
    stem = 'inkling2_mix3' if name=='inkling2_mix3_sub' else name
    embedded=(vk/(stem+'.comp.cpp')).read_text()
    start=f'{name}_data[{len(raw)}] = {{\n'
    data=embedded.split(start,1)[1].split('};',1)[0]
    require(bytes(int(x,16) for x in re.findall(r'0x[0-9a-f]+',data))==raw,'embedding mismatch '+name)
    subprocess.run(['spirv-val','--target-env','vulkan1.2',path],check=True)
    digest=hashlib.sha256(raw).hexdigest()
    if name=='inkling2_ctrl_pair':
        dis=subprocess.check_output(['spirv-dis',path],text=True)
        require(sorted(map(int,re.findall(r'OpDecorate %\S+ Binding (\d+)',dis)))==list(range(7)),'bindings')
        require(set(re.findall(r'OpDecorate %\S+ SpecId (\d+)',dis))=={'0','1'},'specializations')
        require('OpGroupNonUniformShuffleXor' not in dis and dis.count('OpControlBarrier')==4,'barriers')
        require(re.findall(r'OpMemberDecorate %\S+ \d+ Offset (\d+)',dis).count('20')==1,'gate epsilon offset')
    require(digest==PINS[name],f'{name} differs from tested binary ({digest})')
    print('PASS',name,digest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path)
    vk=p.parse_args().build.resolve()/'ggml/src/ggml-vulkan'
    for name in PINS:check(name,vk)
