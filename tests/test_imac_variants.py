#!/usr/bin/env python3
"""Offline manifest, tree and build-directory checks. All writes use a disposable checkout."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
KEY = 'LLAMA_IMAC_ADDRESS'


class VariantTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='imac variants ')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.series = self.root / 'patches/imac'
        self.series.mkdir(parents=True)
        self.upstream = self.root / 'upstream'
        self.upstream.mkdir()
        self.env = dict(PATH=os.environ['PATH'], HOME=str(self.root), TMPDIR=str(self.root),
                        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1', GIT_ALLOW_PROTOCOL='file',
                        GIT_CEILING_DIRECTORIES=str(self.root), PYTHONDONTWRITEBYTECODE='1')
        self.git('init', '-q')
        file = self.upstream / 'test.txt'
        file.write_text('original\n')
        self.git('add', 'test.txt')
        self.git('-c','user.name=Test','-c','user.email=fixture@example.invalid','commit','-qm','fixture')
        self.base = self.git('rev-parse','HEAD')
        patches = []
        self.manifests = {}
        for choice, name, patch in [('0','baseline','01-core.patch'),('1','address','05-address.patch')]:
            file.write_text(name+'\n')
            path = self.series / patch
            path.write_text(self.git('diff')+'\n')
            self.git('add','test.txt')
            patches.append(dict(path=path.relative_to(self.root).as_posix(),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            manifest = dict(version='fixture', base=self.base, tree=self.git('write-tree'), patches=list(patches))
            self.manifests[choice] = manifest
            (self.series / ('series-'+name+'.json')).write_text(json.dumps(manifest))
        (self.series / 'series.json').write_text(json.dumps(self.manifests['0']))
        scripts = self.root / 'scripts'
        scripts.mkdir()
        # Keep the production pin immutable. Only the disposable fixture uses a tiny local base.
        self.prepare = scripts / 'prepare-imac.py'
        lines = (SCRIPTS / self.prepare.name).read_text().splitlines(True)
        self.prepare.write_text(''.join('BASE = '+repr(self.base)+'\n' if row.startswith('BASE = ') else row
                                        for row in lines))
        self.build = scripts / 'build-imac-vulkan.sh'
        shutil.copy(SCRIPTS / self.build.name, self.build)

    def git(self, *args, directory=None):
        return subprocess.check_output(['git','-C',directory or self.upstream,*args],
                                       text=True,env=self.env).strip()

    def invoke(self, choice, dest, build_dir=None, failure=None):
        env = self.env.copy()
        if choice is not None:
            env[KEY] = choice
        command = [sys.executable,'-B',self.prepare,dest,'--local-upstream',self.upstream]
        if build_dir is not None:
            command += ['--build-dir',build_dir]
        p = subprocess.run(command,env=env,cwd=self.root,capture_output=True,text=True,timeout=25)
        if failure is not None:
            self.assertNotEqual(p.returncode,0,p.stdout)
            self.assertIn(failure,p.stderr)
        else:
            self.assertEqual(p.returncode,0,p.stderr)
            tree = self.manifests[choice or '0']['tree']
            self.assertIn(tree,p.stdout)
            self.assertEqual(tree,self.git('write-tree',directory=dest))
        return p.stdout

    def test_manifest_selection_and_reuse(self):
        for choice, name in [(None,'series.json'),('0','series-baseline.json'),('1','series-address.json')]:
            dest = self.root / name
            self.assertIn(name,self.invoke(choice,dest))
            self.invoke(choice,dest)
            self.assertEqual((dest/'test.txt').read_text().strip(),'address' if choice=='1' else 'baseline')
            self.invoke('0' if choice=='1' else '1',dest,failure='Unexpected source tree')

    def test_errors_precede_application(self):
        dest = self.root / 'source'
        for value in ('','01','true','default',' 1'):
            self.invoke(value,dest,failure=KEY)
        self.assertFalse(dest.exists())
        path = self.series / 'series-address.json'
        path.write_text(json.dumps(self.manifests['0']))
        self.invoke('1',dest,failure='Wrong address patch selection')
        path.write_text(json.dumps(dict(self.manifests['1'], tree='0'*40)))
        self.invoke('1',dest,failure='Manifest tree mismatch')
        self.assertEqual(self.git('status','--porcelain',directory=dest),'')
        self.assertEqual((dest/'test.txt').read_text(),'original\n')
        (self.series / '05-address.patch').write_text('changed\n')
        self.invoke('1',dest,failure='Changed patch')

    def test_preserve_local_work(self):
        dest = self.root / 'source'
        self.invoke('0',dest)
        extra = dest / 'notes'
        extra.write_text('local\n')
        self.invoke('0',dest,failure='Unexpected source tree')
        self.assertEqual(extra.read_text(),'local\n')
        extra.unlink()
        file = dest / 'test.txt'
        file.write_text('local\n')
        self.invoke('0',dest,failure='Unexpected source tree')
        self.git('add','test.txt',directory=dest)
        self.invoke('1',dest,failure='Unexpected source tree')
        self.assertEqual(file.read_text(),'local\n')
        self.assertEqual(self.git('show',':test.txt',directory=dest),'local')

    def test_hidden_edits_cannot_pass_index_verification(self):
        dest = self.root / 'source'
        self.invoke('1',dest)
        file = dest / 'test.txt'
        for flag in ('assume-unchanged','skip-worktree'):
            self.git('update-index','--'+flag,'test.txt',directory=dest)
            file.write_text('hidden edit\n')
            self.assertEqual(self.git('diff','--name-only',directory=dest),'')
            self.invoke('1',dest,failure='Hidden index flags')
            self.assertEqual(file.read_text(),'hidden edit\n')
            file.write_text('address\n')
            self.git('update-index','--no-'+flag,'test.txt',directory=dest)

    def test_build_directory_selection(self):
        tools = self.root / 'bin'
        tools.mkdir()
        for name in ('cmake','ninja','glslc'):
            tool = tools / name
            tool.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$HOME/calls"\n')
            tool.chmod(0o755)
        for choice,suffix in [(None,''),('1','-address'),('0','-baseline')]:
            src = self.root / ('build/llama.cpp-src'+suffix)
            build = self.root / ('build/llama.cpp-vulkan'+suffix)
            self.invoke(choice,src)
            env = dict(self.env,PATH=str(tools)+os.pathsep+self.env['PATH'])
            if choice is not None:
                env[KEY] = choice
            calls = self.root / 'calls'
            calls.write_text('')
            proc = subprocess.run(['bash',self.build],env=env,cwd=self.root,text=True,capture_output=True,timeout=25)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(calls.read_text().splitlines()[:4],['-S',str(src),'-B',str(build)])
            self.assertIn('NEUTRINO2_ROUTE_A_BIN',proc.stdout)
            self.invoke('0' if choice=='1' else '1',self.root/'new',build,failure='Build tree mismatch')
            self.assertFalse((self.root/'new').exists())


if __name__ == '__main__':
    unittest.main()
