#!/usr/bin/env python3
"""Materialize or verify the precise upstream revision and ordered iMac patches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = 'https://github.com/ggml-org/llama.cpp.git'
BASE = '1579b02545274244eb159d204218d8dfab37baf0'


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


def prepare(dest, upstream, build_dir=None):
    choice = os.environ.get('LLAMA_IMAC_ADDRESS')
    series = {None: 'series.json', '0': 'series-baseline.json', '1': 'series-address.json'}
    require(choice in series, 'LLAMA_IMAC_ADDRESS must be 0, 1 or unset')
    name = series[choice]
    manifest = json.loads((ROOT / 'patches/imac' / name).read_text())
    require(manifest['base'] == BASE, 'Unexpected upstream revision')
    paths = []
    for row in manifest['patches']:
        path = ROOT / row['path']
        require(path.is_file() and not path.is_symlink() and
                (ROOT / 'patches') in path.resolve().parents, 'Invalid patch path')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'],
                'Changed patch ' + path.name)
        paths.append(path.resolve())
    require(len(set(paths)) == len(paths) > 0, 'Empty or duplicate patch list')
    address = (ROOT / 'patches/imac/05-address.patch').resolve() in paths
    require(choice is None or address == (choice == '1'), 'Wrong address patch selection in ' + name)
    dest = dest.absolute()
    require(not dest.is_symlink(), 'Choose a dedicated source directory')

    if build_dir is not None:
        build_dir = build_dir.resolve()
        require(dest.resolve() != build_dir and dest.resolve() not in build_dir.parents,
                'Choose a separate LLAMA_CPP_BUILD_DIR outside the source tree.')
        marker = build_dir / '.neutrino2-source-tree'
        if marker.exists() or marker.is_symlink():
            require(marker.is_file() and not marker.is_symlink() and
                    marker.read_text().strip() == manifest['tree'],
                    'Build tree mismatch. Choose a fresh LLAMA_CPP_BUILD_DIR.')
        elif choice is not None and build_dir.exists():
            require(build_dir.is_dir() and not any(build_dir.iterdir()),
                    'Unverified build tree. Choose a fresh LLAMA_CPP_BUILD_DIR.')

    def git(*args, env=None):
        return subprocess.check_output(['git', '-C', str(dest), *args], text=True, env=env).strip()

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
    error = 'Unexpected source tree. Keep existing work and select a fresh LLAMA_CPP_SRC_DIR.'
    require(not git('diff', '--name-only') and not git('ls-files', '--others'), error)
    # Both assume-unchanged and skip-worktree can hide local edits from git diff.
    require(all(row.startswith('H ') for row in git('ls-files', '-v').splitlines()),
            'Hidden index flags. Keep existing work and select a fresh LLAMA_CPP_SRC_DIR.')
    current = git('write-tree')
    if current != manifest['tree']:
        require(current == git('rev-parse', 'HEAD^{tree}'), error)
        # Verify the whole series in a disposable index before changing any tracked files.
        with tempfile.TemporaryDirectory(prefix='imac-prepare-') as tmp:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / 'index'))
            git('read-tree', 'HEAD', env=env)
            for path in paths:
                git('apply', '--cached', '--whitespace=nowarn', str(path), env=env)
            require(git('write-tree', env=env) == manifest['tree'], 'Manifest tree mismatch in ' + name)
        for path in paths:
            git('apply', '--index', '--whitespace=nowarn', str(path))
    require(not git('diff', '--name-only') and not git('ls-files', '--others')
            and git('write-tree') == manifest['tree'], error)
    if build_dir is not None:
        build_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(manifest['tree'] + '\n')
    print('Verified', manifest['version'], manifest['tree'], name, 'address=' + str(int(address)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--local-upstream', type=Path)
    parser.add_argument('--build-dir', type=Path, help='Reserve a separate build tree for this source variant')
    args = parser.parse_args()
    prepare(args.directory, args.local_upstream, args.build_dir)
