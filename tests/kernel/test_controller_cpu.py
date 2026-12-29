#!/usr/bin/env python3
"""Run N2-113 numerical checks. python3 test_controller_cpu.py SRC BUILD [--json receipt.json]"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def between(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def verify(src, build):
    """With synthetic data, run the real graph selector and both operators in the CPU library."""
    harness = Path(__file__).resolve().with_name('controller_cpu.cpp')
    model = src / 'src/models/inkling2.cpp'
    op_src = src / 'ggml/src/ggml-cpu/ops.cpp'
    lib_dir = build / 'bin'
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    cpu = (lib_dir / ('libggml-cpu' + suffix)).resolve(strict=True)
    base = (lib_dir / ('libggml-base' + suffix)).resolve(strict=True)
    paths = [cpu, base, model, op_src, harness, Path(__file__)]
    pins = {p.name:sha(p) for p in paths}
    text = model.read_text()
    op = between(text, 'static ggml_tensor * inkling2_op(', '\n}\n') + '\n}\n'
    prefix = between(text, 'ggml_tensor * llama_model_inkling2::graph::control(',
                     '// cur and message as two rows').split('{', 1)[1]
    env = {k:v for k,v in os.environ.items() if not k.startswith(
        ('LD_', 'DYLD_', 'LLAMA_', 'GGML_', 'VK_', 'MVK_', 'VULKAN_'))}
    with tempfile.TemporaryDirectory(prefix='n2-ctrlcpu-') as tmp:
        work = Path(tmp)
        (work / 'inkling_op.inc').write_text(op)
        (work / 'controller_route.inc').write_text(prefix)
        env['CLANG_MODULE_CACHE_PATH'] = str(work / 'clang-cache')
        program = work / 'test_ctrlcpu'
        command = [env.get('CXX','c++'), '-std=c++17', '-O1', '-I'+str(src / 'ggml/include'),
                   '-I'+str(src / 'ggml/src'), '-I'+str(work), str(harness), str(cpu), str(base),
                   '-Xlinker','-rpath','-Xlinker',str(lib_dir), '-o',str(program)]
        if sys.platform != 'darwin':
            command.append('-ldl')
        subprocess.run(command, env=env, cwd=work, timeout=60, check=True)
        out = subprocess.check_output([program, cpu, base], env=env, cwd=work, timeout=60, text=True)
        result = json.loads(out)
    expected = dict(aa_cases=96, aa_words=6*136*2304, pair_cases=90, pair_words=6*120*2304,
                    fallback_cases=6, fallback_words=6*16*2304, epsilon_controls=60,
                    invalid_flags=160, adapter_controls=32)
    if result != expected:
        raise RuntimeError(f'Unexpected coverage: {result!r}')
    if pins != {p.name:sha(p) for p in paths}:
        raise RuntimeError('Sources or linked libraries changed during test')
    return dict(result='PASS', test='N2-113', comparisons=result, threads=[1,3,8],
                gate_epsilon=[1e-6,1e-5], down_epsilon=1e-6,
                batches=[1,15], fallback_batch=16, loaded_paths_verified=True, sha256=pins)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('build', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    report = verify(args.src.resolve(), args.build.resolve())
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(json.dumps(report,sort_keys=True))
