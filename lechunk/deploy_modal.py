"""python deploy_modal.py MODAL DEPLOY_CHUNKED.py ARGS... : run deploy_chunked.py with
SevenNet's deploy()/deploy_parallel() given modal=MODAL (needed for multi-modal checkpoints such as 7net-omni). The manifest records MODAL."""
import functools
import runpy
import sys

if len(sys.argv) < 4:
    sys.exit('usage: python deploy_modal.py MODAL DEPLOY_CHUNKED.py ARGS...')
modal, script = sys.argv[1], sys.argv[2]
import sevenn.scripts.deploy as d  # noqa: E402  deploy() looks up e3nn.util.jit.script at call time, so the patch in deploy_chunked still applies
d.deploy = functools.partial(d.deploy, modal=modal)
d.deploy_parallel = functools.partial(d.deploy_parallel, modal=modal)
sys.argv = sys.argv[2:]
runpy.run_path(script, init_globals={'MODAL': modal}, run_name='__main__')
