import json
import sys
from importlib import import_module
from importlib.metadata import version


def environment() -> dict[str, object]:
    packages = ("IPython", "numpy", "scipy", "sympy", "mpmath", "matplotlib", "z3")
    import_module("sage.all")
    for package in packages:
        import_module(package)
    versions = {
        pkg: version(pkg) for pkg in (*packages[:-1], "z3-solver", "sagemath-standard", "pip")
    }
    return {"executable": sys.executable, "python": sys.version, "packages": versions}


if __name__ == "__main__":
    print(json.dumps(environment()))
