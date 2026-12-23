"""Photos: format handling, privacy, limits and automatic diagnosis."""
import io

import enhance_cli
import numpy as np
import pytest
from PIL import Image

from video_enhancer import ImageError, Photo, diagnose, encode_photo, enhance_photo, read_photo
from video_enhancer.synthetic import Degradation, HarbourScene


def save(image: Image.Image, fmt: str, **options) -> bytes:
    out = io.BytesIO()
    image.save(out, fmt, **options)
    return out.getvalue()


def gradient(size=(120, 80)) -> Image.Image:
    x = np.linspace(40, 200, size[0], dtype=np.uint8)
    return Image.fromarray(np.dstack([np.tile(x, (size[1], 1))] * 3))


@pytest.mark.parametrize("fmt,expected", [("JPEG", "JPEG"), ("PNG", "PNG"), ("WEBP", "WEBP"),
                                          ("BMP", "PNG"), ("TIFF", "PNG")])
def test_formats_round_trip(fmt, expected):
    result = enhance_photo(read_photo(save(gradient(), fmt)))
    assert result.format == expected
    again = Image.open(io.BytesIO(encode_photo(result)))
    assert again.format == expected and again.size == (120, 80)


def test_multi_picture_phone_jpegs_open():
    data = save(gradient(), "MPO", save_all=True, append_images=[gradient((60, 40))])
    photo = read_photo(data)
    assert photo.format == "JPEG" and photo.image.shape == (80, 120, 3)


def test_transparency_is_kept():
    image = gradient().convert("RGBA")
    image.putalpha(Image.fromarray(np.tile(np.arange(120, dtype=np.uint8), (80, 1))))
    out = Image.open(io.BytesIO(encode_photo(enhance_photo(read_photo(save(image, "PNG"))))))
    np.testing.assert_array_equal(np.asarray(out)[..., 3], np.asarray(image)[..., 3])


def test_rotation_is_applied_and_location_is_removed():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    exif.get_ifd(0x8825)[1] = "N"  # GPS
    photo = read_photo(save(gradient(), "JPEG", exif=exif))
    assert photo.image.shape[:2] == (120, 80)
    assert not Image.open(io.BytesIO(encode_photo(photo))).getexif()


def test_large_rotated_photo_is_shrunk_upright():
    exif = Image.Exif()
    exif[0x0112] = 6
    photo = read_photo(save(gradient((600, 400)), "JPEG", exif=exif), shrink_to=60_000)
    h, w = photo.image.shape[:2]
    assert photo.shrunk and h > w and h * w == pytest.approx(60_000, rel=0.02)


def test_color_profile_is_kept():
    from PIL import ImageCms
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    out = encode_photo(enhance_photo(read_photo(save(gradient(), "JPEG", icc_profile=icc))))
    assert Image.open(io.BytesIO(out)).info["icc_profile"] == icc


@pytest.mark.parametrize("mode", ["L", "P", "1", "CMYK", "LA"])
def test_unusual_color_modes(mode):
    photo = read_photo(save(gradient().convert(mode), "TIFF"))
    assert photo.image.shape == (80, 120, 3)


def test_sixteen_bit_photos_keep_their_range():
    wide = np.tile(np.linspace(0, 65535, 200).astype(np.uint16), (50, 1))
    image = read_photo(save(Image.fromarray(wide), "PNG")).image
    assert image.min() == 0 and image.max() == 255 and abs(int(image[0, 100, 0]) - 128) <= 1


def test_size_limits():
    data = save(gradient((400, 300)), "PNG")
    with pytest.raises(ImageError, match="megapixels"):
        read_photo(data, max_pixels=100_000)
    small = read_photo(data, shrink_to=30_000)
    assert small.shrunk and small.image.shape[0] * small.image.shape[1] == pytest.approx(30_000, rel=0.02)
    assert not read_photo(data, shrink_to=200_000).shrunk


@pytest.mark.parametrize("data", [b"", b"not a photo", b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 9 9\n"])
def test_bad_files_give_a_clear_error(data):
    with pytest.raises(ImageError, match="could not be opened"):
        read_photo(data)


def test_truncated_photo_is_refused():
    data = save(gradient((600, 400)), "PNG")
    with pytest.raises(ImageError):
        read_photo(data[: len(data) // 2])


# -- diagnosis --------------------------------------------------------------
DAMAGE = [(Degradation(""), "balanced"), (Degradation("", salt_pepper=0.01), "impulse_noise"),
          (Degradation("", salt_pepper=0.05), "impulse_noise"), (Degradation("", gaussian_sigma=10), "grainy"),
          (Degradation("", gamma=0.45, gaussian_sigma=3), "low_light")]


@pytest.mark.parametrize("damage,preset", DAMAGE)
def test_diagnosis_on_the_demo_scene(rng, damage, preset):
    assert diagnose(damage.apply(HarbourScene().frame(1.0), rng)).preset == preset


@pytest.mark.parametrize("name", ["astronaut", "coffee", "chelsea", "camera", "coins", "page", "gravel"])
@pytest.mark.parametrize("damage,preset", DAMAGE[:4])
def test_diagnosis_on_photographs(rng, name, damage, preset):
    data = pytest.importorskip("skimage.data")
    image = np.asarray(Image.fromarray(getattr(data, name)()).convert("RGB"))[..., ::-1].copy()
    assert diagnose(damage.apply(image, rng)).preset == preset


def test_diagnosis_explains_itself_and_handles_tiny_input():
    assert diagnose(np.zeros((4, 4, 3), np.uint8)).preset == "low_light"
    assert "flickers" in diagnose(np.full((64, 64, 3), 128, np.uint8), flicker=9.0).summary
    with pytest.raises(ValueError):
        diagnose([])


# -- command line -----------------------------------------------------------
def test_cli_enhances_photos(tmp_path, clean, rng, capsys):
    dark = Photo(Degradation("", gamma=0.45).apply(clean, rng), format="PNG")
    (tmp_path / "in.png").write_bytes(encode_photo(dark))
    assert enhance_cli.main([str(tmp_path / "in.png"), "-o", str(tmp_path / "out.jpg")]) == 0
    result = read_photo(tmp_path / "out.jpg")
    assert result.format == "JPEG" and result.image.mean() > dark.image.mean() + 10
    assert "low_light" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # a photo cannot become a video
        enhance_cli.main([str(tmp_path / "in.png"), "-o", str(tmp_path / "out.mp4")])
