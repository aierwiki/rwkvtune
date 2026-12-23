"""An official RWKV-7 release is one .pth file: its path is enough to train from. The tokenizer files beside the file are used when they are there, else
the World vocabulary that comes with the package (12-24: AutoModel took the bare file, AutoTokenizer asked for a directory)."""
import shutil

import pytest

from rwkvtune.data.tokenizers import AutoTokenizer, get_vocab_path

TEXT = "User: 你好, how are you?\n\nAssistant: <think"


def test_the_vocabulary(tmp_path):
    directory, bare = tmp_path / "directory", tmp_path / "bare"
    for d in (directory, bare):
        d.mkdir()
        (d / "rwkv7-g1.pth").write_bytes(b"")
    shutil.copy(get_vocab_path(), directory)
    a, b, c = (AutoTokenizer.from_pretrained(str(p)) for p in (directory, directory / "rwkv7-g1.pth", bare / "rwkv7-g1.pth"))
    assert a.encode(TEXT) == b.encode(TEXT) == c.encode(TEXT) and c.decode(c.encode(TEXT)) == TEXT
    assert a.eos_token == b.eos_token == c.eos_token == "\n\n" and a.eos_token_id == b.eos_token_id == c.eos_token_id


def test_files_beside_the_weights_come_first(tmp_path):
    (tmp_path / "m.pth").write_bytes(b"")
    (tmp_path / "vocab.txt").write_text("".join(f"{i + 1} {bytes([i])!r} 1\n" for i in range(256)))
    (tmp_path / "tokenizer_config.json").write_text('{"eos_token": "!", "model_max_length": 77}')
    tokenizer = AutoTokenizer.from_pretrained(str(tmp_path / "m.pth"))
    assert tokenizer.encode("hi!") == [105, 106, 34] and tokenizer.model_max_length == 77


def test_a_directory_still_needs_its_vocabulary(tmp_path):
    with pytest.raises(FileNotFoundError, match="Vocabulary file not found"):
        AutoTokenizer.from_pretrained(str(tmp_path))
    with pytest.raises(ValueError, match="Directory does not exist"):
        AutoTokenizer.from_pretrained(str(tmp_path / "none.pth"))
