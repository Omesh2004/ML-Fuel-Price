"""Apply these reviewed replacement files to a local ML-Fuel-Price checkout."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
DEST = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else Path.cwd().resolve()
FILES = ["src/validation.py", "src/price_stage.py", "configs/config.yaml", "docs/IMPROVEMENT_PATCH_NOTES.md", "tests/test_validation_benchmarks.py"]
if not (DEST / "run.py").exists() or not (DEST / "src").is_dir():
    raise SystemExit(f"Target does not look like ML-Fuel-Price checkout: {DEST}")
for rel in FILES:
    src, dst = ROOT / rel, DEST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        backup = dst.with_suffix(dst.suffix + ".pre_improvement.bak")
        shutil.copy2(dst, backup)
        print(f"Backed up {dst} -> {backup}")
    shutil.copy2(src, dst)
    print(f"Replaced {dst}")
print("Done. Run: python -m pytest -q && python run.py")
