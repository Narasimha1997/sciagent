import os
import stat
import types
from typing import Any

import numpy as np

DIRECTORIES = ("inputs", "scripts", "data", "outputs", "plots", "tmp")
LIMIT = 256


def inventory(namespace: dict[str, Any], hidden: set[str]) -> tuple[list[dict[str, Any]], bool]:
    items: list[dict[str, Any]] = []
    for name, value in list(namespace.items()):
        if (
            type(name) is not str
            or not name.isidentifier()
            or name.startswith("_")
            or name in hidden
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
    for directory in DIRECTORIES:
        path = f"/workspace/{directory}"
        try:
            fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            with os.scandir(fd) as entries:
                for entry in entries:
                    if len(items) >= LIMIT:
                        return items, True
                    try:
                        data = entry.stat(follow_symlinks=False)
                        entry.name.encode("utf-8")
                    except (OSError, UnicodeError):
                        continue
                    if not stat.S_ISREG(data.st_mode) or data.st_nlink != 1:
                        continue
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
    return items, False
