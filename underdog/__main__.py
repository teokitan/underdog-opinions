"""Command line for reproducing the experiments."""
import argparse
import json
import tempfile
from pathlib import Path

from .experiment import Design, exact_examples, run, scenarios
from .model import Dynamics, block_graph, facebook_graph


def save(directory, name, result):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
        json.dump(result, f, indent=1, allow_nan=False)
        f.write("\n")
    path = directory / (name + ".json")
    Path(f.name).replace(path)
    print(path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "study", "tiny"])
    p.add_argument("--facebook", type=Path, help="Full SNAP .txt or .txt.gz (run mode)")
    p.add_argument("--compiled", action="store_true", help="Use Numba for training scores")
    p.add_argument("--out", type=Path, default=Path("results"))
    for field, default in vars(Design()).items():
        p.add_argument("--" + field.replace("_", "-"), type=type(default), default=default)
    for field, default in vars(Dynamics()).items():
        p.add_argument("--" + field, type=type(default), default=default)
    args = p.parse_args()
    if args.facebook and args.mode != "run":
        p.error("--facebook requires run mode")
    if args.mode == "tiny":
        save(args.out, "tiny", exact_examples())
        return
    d = Design(**{key: getattr(args, key) for key in vars(Design())})
    dyn = Dynamics(**{key: getattr(args, key) for key in vars(Dynamics())})
    experiments = scenarios(d, dyn) if args.mode == "study" else [("reference", d, dyn)]
    for name, design, dynamics in experiments:
        if args.facebook:
            graph = facebook_graph(args.facebook)
            name = "facebook"
        else:
            graph = block_graph(design.block_size, design.mixing, design.seed)
        save(args.out, name, run(graph, design, dynamics, compiled=args.compiled))


if __name__ == "__main__":
    main()
