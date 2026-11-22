#!/bin/bash
# FlashTP's tests of the new code, on the GPU (a few minutes; the first run compiles test layers).
#   test_codegen.py                      generated operators (tp, radial_tp, radial_mlp_tp, the fallback) against e3nn
#   test_streams.py, FlashTP's kernels   the stream and device fix: a side stream, CUDA graphs, torch.compile, a
#                                        second GPU (skipped with one GPU)
#   test_streams.py, generated kernels   the same tests through the generated kernels
# Exit status 0 only if all three pass.
set -u
cd "${LECHUNK_HOME:?source examples/env.sh first}/flashtp/tests" || exit 1
fail=0
python test_codegen.py || { echo "FAILED: test_codegen.py"; fail=1; }
FLASHTP_BACKEND=flashtp python -u test_streams.py all --strict || { echo "FAILED: test_streams.py (FlashTP's kernels)"; fail=1; }
FLASHTP_BACKEND=codegen python -u test_streams.py all --strict || { echo "FAILED: test_streams.py (generated kernels)"; fail=1; }
skip=
ngpu=$(python -c 'import torch; print(torch.cuda.device_count())' 2> /dev/null | tail -1)
case "$ngpu" in
  ''|*[!0-9]*|0|1) skip=" (SKIPPED: the two-GPU device test)"
     echo "SKIPPED: the device test of test_streams.py needs two GPUs (${ngpu:-none} visible): not checked here" ;;
esac
[ $fail = 0 ] && echo "ALL TESTS PASSED$skip" || echo "SOME TESTS FAILED$skip"
exit $fail
