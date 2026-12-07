"""Checks that everything Inkspection needs is installed, and says how to fix what isn't.

    python scripts/check_env.py
"""
import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REQUIRED = [("numpy", "numpy"), ("cv2", "opencv-python-headless"), ("PIL", "pillow"), ("sklearn", "scikit-learn"),
            ("scipy", "scipy"), ("yaml", "pyyaml"), ("starlette", "starlette"), ("uvicorn", "uvicorn"),
            ("multipart", "python-multipart"), ("pytesseract", "pytesseract")]
OPTIONAL = [("fitz", "pymupdf", "PDF uploads"), ("paddleocr", "paddleocr + paddlepaddle", "better OCR"),
            ("easyocr", "easyocr", "alternative OCR")]


def main() -> int:
    ok = True
    print(f"Python {platform.python_version()} on {platform.system()}")
    if sys.version_info < (3, 10):
        print("  ✗ Python 3.10 or newer is required (3.11 recommended)")
        ok = False
    print("\nRequired packages")
    for mod, pkg in REQUIRED:
        try:
            m = importlib.import_module(mod)
            print(f"  ✓ {pkg} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"  ✗ {pkg} missing: pip install {pkg}")
            ok = False
    print("\nOptional packages")
    for mod, pkg, why in OPTIONAL:
        try:
            importlib.import_module(mod)
            print(f"  ✓ {pkg} ({why})")
        except ImportError:
            print(f"  – {pkg} not installed ({why})")
    print("\nOCR engines")
    from inkspection.ocr.engines import available_engines, tesseract_binary
    engines = available_engines()
    for name, status in engines.items():
        print(f"  {'✓' if status == 'ok' else '–'} {name}: {status}")
    if engines.get("tesseract") == "ok":
        print(f"    tesseract at {tesseract_binary()}")
    if not any(v == "ok" for v in engines.values()):
        ok = False
        print("\n  No OCR engine is usable. Easiest fix:")
        if platform.system() == "Windows":
            print("    Install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki (default folder is detected),")
        elif platform.system() == "Darwin":
            print("    brew install tesseract")
        else:
            print("    sudo apt install tesseract-ocr")
        print("    or: pip install paddlepaddle paddleocr")
    from inkspection.agents.adjudicator import load_model
    m = load_model()
    print("\nScoring model")
    if m is None:
        print("  – none yet: scores are uncalibrated until you run the benchmark (see README)")
    else:
        print(f"  ✓ {m.meta.get('name')}" + ("  [trained on SYNTHETIC data]" if m.meta.get("synthetic") else ""))
    print("\n" + ("Ready." if ok else "Fix the items marked ✗ above."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
