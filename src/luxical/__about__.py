from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("luxical")
except PackageNotFoundError:
    __version__ = "2.1.0.dev0"
