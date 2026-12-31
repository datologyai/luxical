from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("luxical")
except PackageNotFoundError:
    __version__ = "3.0.0rc2"
