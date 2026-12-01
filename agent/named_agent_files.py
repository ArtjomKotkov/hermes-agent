"""Open Markdown definitions below a pinned directory, never through a link."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib import import_module
import os
from pathlib import Path
import stat
from typing import cast


@dataclass(frozen=True)
class _PosixDirectory:
    fd: int

    def names(self) -> list[str]:
        return os.listdir(self.fd)

    def read(self, name: str, limit: int) -> bytes:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK  # windows-footgun: ok — POSIX directory backend
        fd = os.open(name, flags, dir_fd=self.fd)
        with os.fdopen(fd, 'rb') as stream:
            # On case-insensitive filesystems the name may have changed case between enumeration and open.
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or name not in self.names():
                raise OSError('Definition must be an exact-name regular file, not a symlink.')
            current = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
            if not os.path.samestat(info, current):
                raise OSError('Definition was replaced while opening it.')
            return stream.read(limit)

    def write_new(self, name: str, payload: bytes) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW  # windows-footgun: ok — POSIX directory backend
        fd = os.open(name, flags, 0o600, dir_fd=self.fd)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)


@contextmanager
def _posix_directory(path: Path, create: bool):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW  # windows-footgun: ok — POSIX directory backend
    fd = os.open(path.anchor, flags)
    try:
        for name in path.parts[1:]:
            if create:
                try:
                    os.mkdir(name, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child_fd = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child_fd
        yield _PosixDirectory(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class _WindowsDirectory:
    path: Path

    def names(self) -> list[str]:
        return os.listdir(self.path)

    def read(self, name: str, limit: int) -> bytes:
        import win32con
        import win32file

        with _windows_open(self.path / name, win32con.GENERIC_READ, win32con.OPEN_EXISTING, directory=False) as handle:
            if name not in self.names():
                raise OSError('Definition must have the exact requested name.')
            return cast(bytes, win32file.ReadFile(handle, limit)[1])

    def write_new(self, name: str, payload: bytes) -> None:
        import win32con
        import win32file

        with _windows_open(self.path / name, win32con.GENERIC_WRITE, win32con.CREATE_NEW, directory=False) as handle:
            win32file.WriteFile(handle, payload)


@contextmanager
def _windows_open(path: Path, access: int, creation: int, *, directory: bool):
    import pywintypes
    import win32con
    import win32file

    # Do not share WRITE/DELETE. Holding each ancestor prevents junction swaps
    # and renames while a child path is opened, like openat on POSIX.
    flags = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
    if directory:
        flags |= win32con.FILE_FLAG_BACKUP_SEMANTICS
    try:
        handle = win32file.CreateFile(str(path), access, win32con.FILE_SHARE_READ, None, creation, flags, None)
    except pywintypes.error as exc:
        if exc.winerror in (2, 3):
            raise FileNotFoundError(str(path)) from exc
        if exc.winerror in (80, 183):
            raise FileExistsError(str(path)) from exc
        raise OSError('Could not open a named-agent file safely.') from exc
    try:
        attrs = win32file.GetFileInformationByHandle(int(handle))[0]
        if attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT or bool(attrs & stat.FILE_ATTRIBUTE_DIRECTORY) != directory:
            raise OSError('Named-agent directories and files must not be reparse points.')
        if not directory and win32file.GetFileType(int(handle)) != win32con.FILE_TYPE_DISK:
            raise OSError('Definition must be a regular file.')
        yield int(handle)
    finally:
        handle.Close()


@contextmanager
def _windows_directory(path: Path, create: bool):
    import ntsecuritycon
    import win32con

    with ExitStack() as stack:
        for folder in (*reversed(path.parents), path):
            if folder.parent == folder:
                continue  # The volume root itself is not a replaceable entry.
            if create:
                try:
                    folder.mkdir(mode=0o700)
                except FileExistsError:
                    pass
            stack.enter_context(_windows_open(folder, ntsecuritycon.FILE_READ_ATTRIBUTES, win32con.OPEN_EXISTING, directory=True))
        yield _WindowsDirectory(path)


@contextmanager
def definition_directory(path: Path, *, create: bool = False):
    if not path.is_absolute() or '..' in path.parts:
        raise OSError('Named-agent directories must be absolute and normalized.')
    if os.name == 'nt':
        try:
            import_module('win32file')  # Missing native support must fail closed.
        except ImportError as exc:
            raise OSError('Secure Windows file access for named agents requires the Hermes Windows runtime.') from exc
        backend = _windows_directory
    else:
        backend = _posix_directory
    with backend(path, create) as directory:
        yield directory
