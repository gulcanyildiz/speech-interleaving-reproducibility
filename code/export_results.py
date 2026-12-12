"""Create a small result bundle, excluding audio corpora and intermediate bit arrays."""
import argparse
from pathlib import Path
import zipfile


def export_results(results, data, destination):
    results, data, destination = Path(results), Path(data), Path(destination)
    if not (results / "trials.csv").exists():
        raise FileNotFoundError(results / "trials.csv")
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(results.rglob("*")):
            if path.is_file():
                z.write(path, "results/" + str(path.relative_to(results)))
        for name in ["manifest.csv", "dataset_info.json"]:
            path = data / name
            if path.exists():
                z.write(path,"data/"+name)
    print("Result bundle:",destination.resolve())
    return destination


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",default="results/pilot")
    p.add_argument("--data",default="data")
    p.add_argument("--out",default="OMUJEST_Pilot_Sonuclar_v0_1.zip")
    a = p.parse_args()
    export_results(a.results,a.data,a.out)
