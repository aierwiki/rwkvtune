"""Read a checksum-bound image directly from a mounted ZIP archive."""

from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
from urllib.parse import parse_qs, quote, unquote, urlsplit
from urllib.request import url2pathname
from zipfile import ZipFile


MAX_IMAGE_BYTES = 32 << 20


def archive_image_path(archive, member, size, checksum):
    archive_uri = Path(archive).absolute().as_uri().removeprefix("file:")
    return f"zip:{archive_uri}?size={size}&sha256={checksum}#{quote(member)}"


def read_archive_image(reference):
    parsed = urlsplit(reference)
    query = parse_qs(parsed.query, strict_parsing=True, max_num_fields=2)
    member = unquote(parsed.fragment)
    target = PurePosixPath(member)
    path = Path(url2pathname(parsed.path))
    if (parsed.scheme != "zip" or parsed.netloc or not path.is_absolute()
            or not target.parts or target.is_absolute() or ".." in target.parts
            or target.as_posix() != member or set(query) != {"size", "sha256"}
            or any(len(values) != 1 for values in query.values())):
        raise ValueError("Invalid mounted ZIP image reference")
    size, checksum = query["size"][0], query["sha256"][0]
    if not re.fullmatch(r"[0-9]{1,8}", size) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid registered image size or SHA-256")
    length = int(size)
    if not 0 < length <= MAX_IMAGE_BYTES:
        raise ValueError("The registered ZIP image size is out of bounds")
    with ZipFile(path) as archive:
        entry = archive.getinfo(member)
        if entry.is_dir() or entry.file_size != length:
            raise ValueError(f"The registered ZIP image length changed: {member}")
        payload = archive.read(entry)
    if len(payload) != length or sha256(payload).hexdigest() != checksum:
        raise ValueError(f"The registered ZIP image bytes changed: {member}")
    return payload
