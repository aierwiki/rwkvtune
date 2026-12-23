"""Pictures saved without a background: the alpha channel used to be dropped, and black writing came out on black."""
import io
import random

import pytest

Image = pytest.importorskip("PIL.Image")

from rwkvtune.vision.processing import rgb_on_ground   # noqa: E402


def see_through(ink, share=0.2, mode="RGBA", under=(0, 0, 0)):
    """A drawing (a bar of colour ink over a share of the width) saved without a background."""
    image = Image.new("RGBA", (50, 20), under + (0,))
    image.paste(ink + (255,), (0, 0, int(50 * share), 20))
    return image.convert(mode) if mode != "RGBA" else image


@pytest.mark.parametrize("ink, share, ground", [((0, 0, 0), 0.2, (255, 255, 255)), ((250, 250, 250), 0.2, (0, 0, 0)), ((250, 250, 250), 0.9, (255, 255, 255))])
def test_clear_parts_get_a_ground(ink, share, ground):
    shown = rgb_on_ground(see_through(ink, share))
    assert shown.mode == "RGB" and shown.getpixel((1, 5)) == ink and shown.getpixel((48, 5)) == ground


def test_a_picture_without_clear_parts_is_converted_as_ever():
    noise = Image.effect_noise((40, 30), 80)
    for image in (noise, noise.convert("RGB"), noise.convert("RGBA"), noise.convert("P"), noise.convert("CMYK")):
        assert rgb_on_ground(image).tobytes() == image.convert("RGB").tobytes()


def test_the_reader_trains_on_the_picture_with_its_ground():
    from rwkvtune.vision.reader.data import SampleFormat
    buffer = io.BytesIO()
    see_through((0, 0, 0)).save(buffer, "PNG")
    item = SampleFormat()(dict(image=buffer.getvalue(), question="What is drawn?", answer="a bar", kind="short"), random.Random(0))
    assert item["image"].getpixel((1, 5)) == (0, 0, 0) and item["image"].getpixel((48, 5)) == (255, 255, 255)
