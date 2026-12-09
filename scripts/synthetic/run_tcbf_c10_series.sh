#!/bin/bash
# Round 8: tcBF C10 recovery series (t, tilt_y, tilt_x, true entrance C10) on simulated Si [110]; was acbf_sim/run.sh + run2.sh
source ~/miniforge3/etc/profile.d/conda.sh
cd /home/cl2696/scratch/bott-bench/r8/acbf_sim
for spec in 250:0:0:50 250:10:0:50 250:20:0:50 250:0:0:-100 250:20:0:-100 500:0:0:50 500:10:0:50 500:20:0:50 100:0:0:-200 100:0:0:-100 100:0:0:0 100:0:0:100 100:0:0:200 250:0:0:-200 250:0:0:0 250:0:0:100 250:0:0:200; do
  IFS=: read t ty tx c10 <<< "$spec"
  f=sim_t${t}_ty${ty}_tx${tx}_c${c10}_df10.hdf5
  echo "== $spec $(date -Is)"
  conda activate bott
  PYTHONPATH=/home/cl2696/scratch/bott-bench/r8/code/71adeae python /home/cl2696/scratch/bott-bench/r8/code/71adeae/scripts/synthetic/sim_4dstem.py --out $f --thickness $t --tilt $ty $tx --c10 $c10 2>&1 | grep -v Warn
  conda activate fast-acbf
  python -c "
import sys; sys.path.insert(0, '/home/cl2696/altas/workspace/ptyrad_work/scripts')
from preparation.acbf import main
main(['$f', '--out', '.', '--box', '$t', '--device', 'cuda'])
" 2>&1 | grep -E "line search|AD:"
done
echo "end $(date -Is)"
