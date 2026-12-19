"""Demo mode dependency.

Prevents mutation endpoints from operating when DEMO_MODE is enabled.
"""

from fastapi import HTTPException, Request

from app import config


def demo_mode(request: Request) -> None:
    """FastAPI dependency that raises 403 when DEMO_MODE is true.
    
    Apply this to endpoints that should be read-only in demo environments.
    """
    if config.DEMO_MODE:
        raise HTTPException(
            status_code=403,
            detail="This action is disabled in demo mode.",
        )
    # If DEMO_MODE is false, this dependency does nothing.