"""Bundle a project notebook with a snapshot of src/dialect_msa into a private Kaggle kernel folder.

input:  notebooks/05_smoke_test.ipynb, slug "madar-sft-smoke-test", title "MADAR SFT Smoke Test"
output: kaggle/madar-sft-smoke-test/madar-sft-smoke-test.ipynb + kernel-metadata.json
        (first code cell writes the package files, so the kernel needs no GitHub access)
"""

import argparse
import json
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = PROJECT_ROOT / "src" / "dialect_msa"
KAGGLE_USER = "joox1113"
DATASET = "joox1113/madar-dialect-msa-processed"


def snapshot_cell() -> dict:
    files = {}
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        files["dialect_msa/" + path.name] = path.read_text(encoding="utf-8")

    source = (
        "import sys\n"
        "from pathlib import Path\n\n"
        f"SOURCE_FILES = {json.dumps(files, ensure_ascii=False, indent=1)}\n\n"
        'SRC_ROOT = Path("/tmp/src")\n'
        "for relative_path, text in SOURCE_FILES.items():\n"
        "    path = SRC_ROOT / relative_path\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        '    path.write_text(text, encoding="utf-8")\n\n'
        "sys.path.insert(0, str(SRC_ROOT))\n"
        'print("Package files:", list(SOURCE_FILES))\n'
    )
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "execution_count": None,
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("slug")
    parser.add_argument("title")
    parser.add_argument("--extra-dataset", action="append", default=[],
                        help="another private dataset to mount, e.g. joox1113/madar-e2-adapter-epoch1")
    args = parser.parse_args()

    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    notebook["cells"].insert(1, snapshot_cell())

    kernel_dir = PROJECT_ROOT / "kaggle" / args.slug
    kernel_dir.mkdir(parents=True, exist_ok=True)
    code_file = args.slug + ".ipynb"
    (kernel_dir / code_file).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")

    metadata = {
        "id": KAGGLE_USER + "/" + args.slug,
        "title": args.title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET] + args.extra_dataset,
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Wrote", kernel_dir)


if __name__ == "__main__":
    main()
