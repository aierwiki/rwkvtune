"""Writing safetensors files."""

import os
import stat


def save_safetensors(tensors, path, metadata=None):
    """``safetensors.torch.save_file`` with ordinary file permissions.

    safetensors (0.8) writes to a temporary file that only its owner may read and renames it, so weights saved by
    one user (root in a container, for example) cannot be opened by another. The file gets the permissions of any
    other new file here, or keeps those of the file it replaces.
    """
    from safetensors.torch import save_file

    path = str(path)
    new = not os.path.exists(path)
    with open(path, 'ab') as f:
        mode = stat.S_IMODE(os.fstat(f.fileno()).st_mode)
    try:
        save_file(tensors, path, metadata=metadata)
    except BaseException:
        if new and os.path.exists(path) and os.path.getsize(path) == 0:
            os.remove(path)
        raise
    os.chmod(path, mode)
