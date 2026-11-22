"""Deploy a SevenNet checkpoint for LAMMPS with the generated kernels, chunked (radial_chunk_patch.py) or not, and
write a manifest next to it: checkpoint, code and deployed-file hashes, versions, chunk sizes, and the exact list of
libraries LAMMPS must preload (in load order). Same model files as `sevenn get_model --enable_flash [--get_parallel]`.
CHECKPOINT: a checkpoint file or a SevenNet pretrained name (7net-0, 7net-omni, ...), as for sevenn get_model.
OUT: the model file (.pt is added if missing), or with --parallel a new or empty folder.
usage: python deploy_chunked.py CHECKPOINT OUT [--parallel [--emb-once]] [--plain | --whole-mlp [--local-out]] [--chunk N | --chunk-bytes B]
  --plain        generated kernels without chunking
  --whole-mlp    the whole radial network inside the operator (flashtp_gen::radial_mlp_tp), not only its last layer
  --local-out    with --whole-mlp --parallel: the operator writes only the local atoms' rows (radial_mlp_tp_out)
  --emb-once     with --parallel: segments 1.. without their own edge embedding (they take segment 0's), metadata
                 edge_embedding_once=yes; needs the pair style patched by patches/emb_once/apply_emb_once.py (a study
                 patch, not part of the LeChunk preview package)
  --chunk N      N edges per chunk in every convolution;  --chunk-bytes B  budget for one chunk's weights (default 2 GiB)
The manifest is OUT.manifest.json, written only after a successful deploy; `python deploy_chunked.py --preload
OUT.manifest.json [MODEL]` checks the deployed model files and the libraries against their hashes (and, with
MODEL, a file or the folder of a parallel deployment, that it is what the manifest describes; the model files may be
moved together with their manifest) and prints the LD_PRELOAD list (exit status 1 if anything is missing,
changed or not listed)."""
import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if len(sys.argv) in (3, 4) and sys.argv[1] == '--preload':
    try:
        with open(sys.argv[2]) as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f'deploy_chunked --preload: cannot read the manifest {sys.argv[2]}: {e}')
    here = os.path.dirname(os.path.abspath(sys.argv[2]))
    for d in m.get('deployed', []):     # model files are recorded relative to their manifest too (since 0.0.5)
        if 'rel' in d:
            d['path'] = os.path.join(here, d['rel'])
    if len(sys.argv) == 4:     # the model about to be run (a file, or a parallel deployment's folder) is this one
        mp, listed = os.path.realpath(sys.argv[3]), {os.path.realpath(d['path']): d['sha256'] for d in m.get('deployed', [])}
        if os.path.isdir(mp):
            run = {os.path.join(mp, f) for f in os.listdir(mp) if f.endswith('.pt')}
            same = bool(run) and run == set(listed)
        else:
            same = os.path.isfile(mp) and mp in listed
            run = {mp}
        if not same or any(sha(f) != listed[f] for f in run):
            sys.exit(f'deploy_chunked --preload: {sys.argv[3]} is not a model deployed with {sys.argv[2]}')
    for kind, items in (('model file', m.get('deployed', [])), ('library', m['libraries'])):
        for it in items:
            if not os.path.isfile(it['path']):
                sys.exit(f'{kind} missing since deployment: {it["path"]}')
            if sha(it['path']) != it['sha256']:
                sys.exit(f'{kind} changed since deployment (deploy again): {it["path"]}')
    print(':'.join(lib['path'] for lib in m['libraries']))
    sys.exit(0)

if os.environ.get('FLASHTP_BACKEND', 'codegen') != 'codegen':
    print(f'deploy_chunked: FLASHTP_BACKEND={os.environ["FLASHTP_BACKEND"]} ignored: this script deploys the generated '
          'kernels (FLASHTP_BACKEND=codegen); use sevenn get_model -flashTP for FlashTP\'s own kernels', file=sys.stderr)
os.environ['FLASHTP_BACKEND'] = 'codegen'
ap = argparse.ArgumentParser()
ap.add_argument('checkpoint'); ap.add_argument('out')
ap.add_argument('--parallel', action='store_true'); ap.add_argument('--plain', action='store_true')
ap.add_argument('--whole-mlp', action='store_true'); ap.add_argument('--local-out', action='store_true')
ap.add_argument('--emb-once', action='store_true')
ap.add_argument('--chunk', type=int, default=None); ap.add_argument('--chunk-bytes', type=int, default=None)
args = ap.parse_args()
_ext = os.environ.get('TORCH_EXTENSIONS_DIR', '')
if re.search(r'[\s:]', _ext):
    sys.exit(f'deploy_chunked: TORCH_EXTENSIONS_DIR={_ext!r} has a space or a colon: LD_PRELOAD cannot list libraries '
             'in such a folder')
if args.plain and (args.whole_mlp or args.local_out or args.chunk is not None or args.chunk_bytes is not None):
    sys.exit('deploy_chunked: --plain deploys without chunking; it takes none of --whole-mlp, --local-out, --chunk, '
             '--chunk-bytes')
if args.emb_once and not args.parallel:
    sys.exit('--emb-once needs --parallel')
if args.local_out and not (args.whole_mlp and args.parallel):
    sys.exit('deploy_chunked: --local-out needs --whole-mlp --parallel')
if args.parallel:
    if os.path.exists(args.out) and (not os.path.isdir(args.out) or os.listdir(args.out)):
        sys.exit(f'deploy_chunked: --parallel writes a folder of segments; {args.out} exists and is not an empty folder')
elif not args.out.endswith('.pt'):
    args.out += '.pt'                      # as SevenNet's deploy does
if os.path.isfile(args.checkpoint):
    ckpt_path = os.path.abspath(args.checkpoint)
else:                                      # a pretrained name: the file SevenNet's deploy would load (may download)
    from sevenn.util import pretrained_name_to_path
    ckpt_path = os.path.abspath(pretrained_name_to_path(args.checkpoint))
ckpt_sha = sha(ckpt_path)
_old = args.out.rstrip('/') + '.manifest.json'
if os.path.exists(_old):
    os.remove(_old)                        # a failed deploy must not leave the previous model's manifest in place

import e3nn  # noqa: E402
import e3nn.util.jit  # noqa: E402
import torch  # noqa: E402

import radial_chunk_patch  # noqa: E402

if args.emb_once:
    if not args.parallel:
        sys.exit('--emb-once needs --parallel')
    _save = torch.jit.save

    def _save_flag(m, f, _extra_files=None, **k):
        ef = dict(_extra_files or {}); ef['edge_embedding_once'] = 'yes'
        return _save(m, f, _extra_files=ef, **k)
    torch.jit.save = _save_flag

_script = e3nn.util.jit.script
chunks = []
dropped = []   # --emb-once: segments whose edge embedding was removed
layers = []   # one entry per converted convolution: class and chunk


def script(mod, *a, **k):
    if args.emb_once and 'edge_embedding' in mod._modules and 'one_hot_ghost' not in mod._modules:
        mod.delete_module_by_key('edge_embedding')   # a later segment: takes segment 0's edge_attr / edge_embedding
        dropped.append(len(dropped))
    if not args.plain:
        from sevenn.nn.convolution import IrrepsScatterGatterFusedConvolution
        total = sum(isinstance(m, IrrepsScatterGatterFusedConvolution) for m in mod.modules())
        n = radial_chunk_patch.convert(mod, args.chunk, args.chunk_bytes, args.whole_mlp,
                                   **({'local_out': True} if args.local_out else {}))   # older patch: no local_out
        conv = [m for m in mod.modules() if isinstance(m, radial_chunk_patch.ChunkedRadialConvolution)]
        if n != total or len(conv) != total:   # a parallel deploy scripts parts without convolutions too (total 0)
            sys.exit(f'deploy_chunked: converted {n} of {total} fused convolutions; refusing to deploy')
        layers.extend(dict(cls=type(m).__name__, chunk=int(m.radial_chunk)) for m in conv)
        chunks.extend(int(m.radial_chunk) for m in conv if m.radial_chunk not in chunks)
    return _script(mod, *a, **k)


e3nn.util.jit.script = script
import sevenn  # noqa: E402
from sevenn.scripts.deploy import deploy, deploy_parallel  # noqa: E402

import flashTP_e3nn  # noqa: E402
from flashTP_e3nn import codegen  # noqa: E402

(deploy_parallel if args.parallel else deploy)(ckpt_path, args.out, use_flash=True)
if len(codegen.loaded_libraries()) < 2:   # the op library and at least one layer library
    sys.exit('deploy_chunked: no generated kernel library was built; the model would not use the generated kernels')
files = sorted(os.path.join(args.out, f) for f in os.listdir(args.out)) if args.parallel else [args.out]
if args.emb_once and len(dropped) != sum(f.endswith('.pt') for f in files) - 1:
    sys.exit(f'--emb-once: removed the edge embedding from {len(dropped)} segments, expected all but the first')
if not args.plain and not layers:
    sys.exit('deploy_chunked: no convolution was converted')
manifest = dict(
    checkpoint=dict(arg=args.checkpoint, path=ckpt_path, sha256=ckpt_sha),
    deployed=[dict(path=os.path.abspath(f), sha256=sha(f),
                   rel=os.path.relpath(os.path.abspath(f), os.path.dirname(os.path.abspath(args.out.rstrip('/')))))
              for f in files if f.endswith('.pt')],
    modal=globals().get('MODAL'),               # set by deploy_modal.py
    mode='generated' if not layers else (
        'generated + chunked radial network'
        if all(L['cls'] == 'ChunkedRadialMLPConvolution' for L in layers) else 'generated + chunked radial weights'),
    layers=layers, chunks=sorted(set(chunks)), chunk_arg=args.chunk, chunk_bytes=args.chunk_bytes,
    local_out=bool(args.local_out),
    emb_once=bool(args.emb_once),
    patch={os.path.basename(f): sha(f) for f in (radial_chunk_patch.__file__, os.path.abspath(__file__))},
    codegen=dict(path=codegen.__file__, sha256=sha(codegen.__file__)),
    flashTP=os.path.dirname(flashTP_e3nn.__file__),
    versions=dict(torch=torch.__version__, cuda=torch.version.cuda, e3nn=e3nn.__version__, sevenn=sevenn.__version__),
    torch_cuda_arch_list=os.environ.get('TORCH_CUDA_ARCH_LIST'),
    libraries=[dict(path=p, sha256=sha(p)) for p in codegen.loaded_libraries()],
)
mpath = args.out.rstrip('/') + '.manifest.json'
with open(mpath + '.part', 'w') as f:
    json.dump(manifest, f, indent=1)
os.replace(mpath + '.part', mpath)         # the manifest appears only complete
print('deployed', args.out, manifest['mode'], 'chunks', manifest['chunks'], 'converted', len(layers))
print('libraries:', ':'.join(lib['path'] for lib in manifest['libraries']))
