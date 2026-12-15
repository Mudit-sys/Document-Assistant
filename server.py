"""Compatibility entrypoint.

The application now lives in app.main; this module remains so existing
commands (`python server.py`, `uvicorn server:app`) keep working.
"""

from app.main import app
from app.state import brain

__all__ = ["app", "brain"]

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)