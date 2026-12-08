"""Check the layout of a prepared GIF-TTE city bundle."""

import argparse
from pathlib import Path


REQUIRED = (
    "graph.npz",
    "graph/edge_list.txt",
    "graph/subgraphs.pth",
    "graph/graphsaint_gcn_embeddings.pth",
    "graph/trip_distances.npz",
    "trips/trips.npz",
    "trips/schema.json",
    "visual/regnet_embeddings.npy",
    "visual/regnet_embeddings_point_ids.npy",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    bundle = parser.parse_args().bundle
    missing = [name for name in REQUIRED if not (bundle / name).is_file()]
    if missing:
        parser.exit(1, f"Missing files in {bundle.name}: {', '.join(missing)}\n")
    print(f"[check] {bundle.name}: all {len(REQUIRED)} input files present")


if __name__ == "__main__":
    main()
