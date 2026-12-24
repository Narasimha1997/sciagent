import os
import stat
import sys
import types
from typing import Any

import numpy as np

DIRECTORIES = ("inputs", "scripts", "data", "outputs", "plots", "tmp")
EXPORTS = ("outputs", "plots")
LIMIT = 256


def library_name(name: str, value: Any, library: dict[str, Any]) -> bool:
    """Recognize names from sage.all, including lazy imports resolved after the import."""
    if name not in library:
        return False
    module = type.__getattribute__(type(value), "__module__")
    return library[name] is value or module == "sage.misc.lazy_import"


def add_files(items: list[dict[str, Any]], directories: tuple[str, ...]) -> bool:
    """Append regular files and report whether the item limit was reached."""
    for directory in directories:
        path = f"/workspace/{directory}"
        try:
            fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            with os.scandir(fd) as entries:
                for entry in entries:
                    try:
                        data = entry.stat(follow_symlinks=False)
                        entry.name.encode("utf-8")
                    except (OSError, UnicodeError):
                        continue
                    if not stat.S_ISREG(data.st_mode) or data.st_nlink != 1:
                        continue
                    if len(items) >= LIMIT:
                        return True
                    items.append(
                        {
                            "name": f"{path}/{entry.name}",
                            "type_name": "file",
                            "kind": {"plots": "plot", "data": "dataset"}.get(directory, "file"),
                            "length": data.st_size,
                            "version": f"{data.st_ino}-{data.st_mtime_ns}",
                        }
                    )
        finally:
            os.close(fd)
    return False


def inventory(namespace: dict[str, Any], hidden: set[str]) -> tuple[list[dict[str, Any]], bool]:
    items: list[dict[str, Any]] = []
    # List exported files first so a crowded namespace cannot hide new artifacts.
    if add_files(items, EXPORTS):
        return items, True
    sage = sys.modules.get("sage.all")
    library = vars(sage) if sage is not None else {}
    for name, value in list(namespace.items()):
        if (
            type(name) is not str
            or not name.isidentifier()
            or name.startswith("_")
            or name in hidden
            or library_name(name, value, library)
        ):
            continue
        if len(items) >= LIMIT:
            return items, True
        cls = type(value)
        info: dict[str, Any] = {
            "name": name[:256],
            "kind": "variable",
            "type_name": type.__getattribute__(cls, "__name__")[:128],
            "version": str(id(value)),
        }
        if cls is types.ModuleType:
            info["kind"] = "module"
        elif cls is types.FunctionType or cls is types.BuiltinFunctionType:
            info["kind"] = "function"
        elif cls is np.ndarray:
            info["shape"] = value.shape
        elif any(cls is t for t in (dict, list, set, tuple, bytes, str)):
            info["length"] = len(value)
            if cls is str:
                info["preview"] = value[:80]
        elif cls is bool or cls is float or (cls is int and value.bit_length() < 256):
            info["preview"] = str(value)
        items.append(info)
    return items, add_files(items, tuple(d for d in DIRECTORIES if d not in EXPORTS))
