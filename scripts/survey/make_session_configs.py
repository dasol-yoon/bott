"""One BOTT config per 4D data set of a session, with probe-current drift interpolated from the vacuum references.

    python scripts/survey/make_session_configs.py \
        --data-dir /home/fs01/cl2696/workspace/+data/20260909_CHL_Andromeda_AWS_JJ02/fix \
        --base ../../si_1758.yaml --out-dir configs/altas/session_20260909 \
        --results /home/fs01/cl2696/bott-runs/results/session_20260909 --algo TS

File names start with the acquisition time HHMM (e.g. 1758_300kv_..._df10.hdf5); files whose names contain
"_vacuum" are vacuum references. Only files whose name (after HHMM) matches --match are used: by default the
14.5Mx / df10 set; the _LM overview scans (other magnifications and defoci, inhomogeneous fields) are skipped.
Each config: pattern = the data set; vacuum (shape reference: calibration, blur, centre) = the vacuum nearest in time;
experiment.dose = all vacuum references, so the counts are interpolated to the pattern's time.
Writes <out-dir>/<HHMM>.yaml and <out-dir>/joblist.txt (lines for scripts/slurm/bott_array.sub).
"""
import argparse
import re
from pathlib import Path

import yaml

NAME = re.compile(r"^(\d{4})_(.*)\.hdf5$")


def hhmm(t):
    return f"{t[:2]}:{t[2:]}"


def minutes(t):
    return int(t[:2]) * 60 + int(t[2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--base", required=True, help="config to extend, relative to --out-dir or absolute")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--match", default="300kv_30mrad_300mm_14.5Mx_df10")
    ap.add_argument("--algo", default="TS")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--n-init", type=int, default=12)
    ap.add_argument("--trial", type=int, default=0, help="trial index in the job list (results sit side by side per trial)")
    ap.add_argument("--thickness", type=float, nargs=2, default=[20.0, 600.0])
    ap.add_argument("--every", type=int, default=2,
                    help="keep every n-th exit plane: 2 halves GPU memory and time at 600 A (fits a 20 GB MIG slice) "
                         "and left the Si 1758 optimum and its loss unchanged")
    ap.add_argument("--tilt", type=float, default=30.0,
                    help="outer tilt bound (mrad); with --tilt-init auto only data sets with Laue arcs search beyond "
                         "--tilt-fallback (abTEM tilts the Fresnel propagator, recommended to about 1 degree)")
    ap.add_argument("--tilt-init", default="auto", help="bo.tilt_init: none | laue | symmetry | auto")
    ap.add_argument("--tilt-halfwidth", type=float, default=6.0, help="bo.tilt_init_halfwidth_mrad")
    ap.add_argument("--tilt-fallback", type=float, default=17.0, help="bo.tilt_init_fallback_mrad (auto, no arcs)")
    ap.add_argument("--engine", default="cupy", help="simulation.engine")
    ap.add_argument("--theta", type=float, nargs=2, default=[84.0, 104.0])
    ap.add_argument("--list-from", help="read file names from this text file instead of listing --data-dir")
    a = ap.parse_args()
    names = (Path(a.list_from).read_text().split() if a.list_from else
             [p.name for p in Path(a.data_dir).iterdir()])
    data, vac = [], []
    for n in sorted(names):
        m = NAME.match(n)
        if not m or not m.group(2).startswith(a.match):
            continue
        (vac if m.group(2).endswith("_vacuum") else data).append((m.group(1), n))
    if not vac:
        raise SystemExit("no vacuum references found")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    refs = [{"time": hhmm(t), "path": f"{a.data_dir}/{n}"} for t, n in vac]
    lines = []
    for t, n in data:
        near = min(vac, key=lambda v: (abs(minutes(v[0]) - minutes(t)), v[0]))
        cfg = {
            "extends": a.base,
            "name": f"s{t}",
            "experiment": {"pattern": {"path": f"{a.data_dir}/{n}"},
                           "vacuum": {"path": f"{a.data_dir}/{near[1]}"},
                           "dose": {"time": hhmm(t), "references": refs}},
            "simulation": {"engine": a.engine, "thickness": {"max_A": float(a.thickness[1]), "every_n_slices": a.every}},
            "bo": {"algo": a.algo, "thickness_mode": "profile", "max_iter": a.max_iter, "n_init": a.n_init,
                   "params": {"thickness_A": list(a.thickness), "tilt_y_mrad": [-a.tilt, a.tilt],
                              "tilt_x_mrad": [-a.tilt, a.tilt], "inplane_rotation_deg": list(a.theta)},
                   "tilt_init": a.tilt_init, "tilt_init_halfwidth_mrad": a.tilt_halfwidth,
                   "tilt_init_fallback_mrad": a.tilt_fallback},
            "output": {"dir": a.results, "save_patterns": True},
        }
        f = out / f"{t}.yaml"
        f.write_text(f"# Session survey: data set {n}; shape vacuum {near[1]}.\n"
                     + yaml.safe_dump(cfg, sort_keys=False))
        lines.append(f"-m bott.cli run --config {f} --set bo.trial={a.trial}")
    (out / "joblist.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(data)} data sets, {len(vac)} vacuum references -> {out}")


if __name__ == "__main__":
    main()
