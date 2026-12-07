"""python -m inkspection.api [--host 127.0.0.1] [--port 8000]"""
import argparse
import webbrowser

import uvicorn

from ..ocr.engines import available_engines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the browser")
    a = ap.parse_args()
    engines = available_engines()
    if not any(v == "ok" for v in engines.values()):
        print("WARNING: no OCR engine is installed; uploads will fail at the OCR step.")
        for k, v in engines.items():
            print(f"  {k}: {v}")
    url = f"http://{a.host}:{a.port}"
    print(f"Inkspection running at {url}")
    if a.open:
        webbrowser.open(url)
    uvicorn.run("inkspection.api.app:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
