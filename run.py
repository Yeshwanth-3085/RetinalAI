"""
RetinalAI — Server Launcher
Starts uvicorn and opens the default browser once the server is ready.
"""
import webbrowser
import threading
import time
import urllib.request
import uvicorn

URL = "http://127.0.0.1:8000"


def open_when_ready():
    """Poll the server until it responds, then open browser."""
    for _ in range(30):
        time.sleep(0.5)
        try:
            urllib.request.urlopen(URL, timeout=1)
            webbrowser.open(URL)
            return
        except Exception:
            continue


if __name__ == "__main__":
    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("backend:app", host="127.0.0.1", port=8000, reload=False)