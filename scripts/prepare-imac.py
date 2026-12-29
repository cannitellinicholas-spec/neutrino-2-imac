#!/usr/bin/env python3
"""Materialize or verify the precise upstream revision and ordered iMac patches."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = 'https://github.com/ggml-org/llama.cpp.git'
BASE = '1579b02545274244eb159d204218d8dfab37baf0'


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


def prepare(dest, upstream):
    manifest = json.loads((ROOT / 'patches/imac/series.json').read_text())
    require(manifest['base'] == BASE, 'Unexpected upstream revision')
    paths = []
    for row in manifest['patches']:
        path = ROOT / row['path']
        require(path.is_file() and not path.is_symlink() and
                (ROOT / 'patches') in path.resolve().parents, 'Invalid patch path')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'],
                'Changed patch ' + path.name)
        paths.append(path)
    require(len(set(paths)) == len(paths) > 0, 'Empty or duplicate patch list')
    dest = dest.absolute()
    require(not dest.is_symlink(), 'Choose a dedicated source directory')

    def git(*args):
        return subprocess.check_output(['git', '-C', str(dest), *args], text=True).strip()

    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if upstream:
            subprocess.run(['git', 'clone', '--no-hardlinks', '--no-checkout',
                            str(upstream.resolve()), str(dest)], check=True)
        else:
            dest.mkdir()
            git('init', '--quiet')
            git('remote', 'add', 'origin', UPSTREAM)
            git('fetch', '--depth=1', 'origin', BASE)
        git('checkout', '--quiet', '--detach', BASE)
    require((dest / '.git').exists() and Path(git('rev-parse', '--show-toplevel')).resolve() ==
            dest.resolve(), 'Expected a standalone llama.cpp checkout')
    require(git('rev-parse', 'HEAD') == BASE, 'Different upstream revision. Use a fresh source directory.')
    if not git('status', '--porcelain', '--untracked-files=all'):
        for path in paths:
            git('apply', '--index', '--whitespace=nowarn', '--check', str(path))
            git('apply', '--index', '--whitespace=nowarn', str(path))
    # Preserve user edits and refuse partially applied or older overlays.
    require(not git('diff', '--name-only') and not git('ls-files', '--others', '--exclude-standard')
            and git('write-tree') == manifest['tree'],
            'Unexpected source tree. Keep existing work and select a fresh LLAMA_CPP_SRC_DIR.')
    print('Verified', manifest['version'], manifest['tree'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--local-upstream', type=Path)
    args = parser.parse_args()
    prepare(args.directory, args.local_upstream)
