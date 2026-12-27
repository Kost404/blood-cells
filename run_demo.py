"""Загрузка весов и прогон примера в том же процессе, который обслуживает Streamlit."""
import sys
from service.streamlit_runtime import runtime


def main():
    from streamlit.web import cli
    _, sample = runtime()
    r = sample.result
    print(f"READY {r['model']} | {sample.filename} | {r['label']} {r['confidence']:.4f}",flush=True)
    sys.argv = ["streamlit", "run", "streamlit_app.py", *sys.argv[1:]]
    cli.main()


if __name__ == "__main__":
    main()
