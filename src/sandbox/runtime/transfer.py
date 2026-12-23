import os
import stat
import sys
import uuid


def read_file(directory: int, name: str, limit: int) -> None:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("Invalid file")
        data = stream.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("File changed")
        sys.stdout.buffer.write(b"OK\0" + data)


def write_file(directory: int, name: str, size: int) -> None:
    tmp = uuid.uuid4().hex
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as stream:
        while size:
            chunk = sys.stdin.buffer.read(min(size, 65536))
            if not chunk:
                raise ValueError("Short transfer")
            stream.write(chunk)
            size -= len(chunk)
    os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)


if __name__ == "__main__":
    op, path, count = sys.argv[1:]
    parent, filename = os.path.split(path)
    handle = os.open(parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if op == "read":
            read_file(handle, filename, int(count))
        elif op == "write":
            write_file(handle, filename, int(count))
    finally:
        os.close(handle)
