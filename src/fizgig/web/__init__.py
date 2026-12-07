"""Fizgig Web Package."""
def main(*args, **kwargs):
    """Keep the desktop host independent of the server and its ML imports."""
    from fizgig.web.server import main as serve
    return serve(*args, **kwargs)

__all__ = ["main"]
