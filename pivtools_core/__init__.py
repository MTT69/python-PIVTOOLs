"""
PIVTOOLs Core - Shared utilities for PIVTOOLs packages
"""

# The version a source tree reports when the package is not installed: it names
# no release, so it cannot say which code is running.
UNKNOWN_VERSION = "0.0.0+unknown"

try:
    from importlib.metadata import version

    __version__ = version("pivtools")
except Exception:
    __version__ = UNKNOWN_VERSION  # not installed (running from source checkout)
