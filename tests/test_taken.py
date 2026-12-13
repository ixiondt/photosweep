"""Capture times for compilations: names first, then EXIF unless a year
folder contradicts it, then a bare date, then the YYYY/MM folders."""
import pytest
from PIL import Image

from photosweep import db, taken


@pytest.mark.parametrize("name, want", [
    ("20220929_103751.jpg", ("2022-09-29 10:37:51", True)),
    ("2014-07-27 01.32.02.jpg", ("2014-07-27 01:32:02", True)),
    ("PXL_20240304_153012345.jpg", ("2024-03-04 15:30:12", True)),
    ("Screenshot_2024-03-04-15-30-12.png", ("2024-03-04 15:30:12", True)),
    ("IMG-20210709-WA0001.jpg", ("2021-07-09", False)),       # a date, the counter is no time
    ("IMG_1234.jpg", (None, False)),
    ("20241399_101010.jpg", (None, False)),                    # month 13
    ("20240230_101010.jpg", (None, False)),                    # 30 February
    ("2016-10-2--14-04-38.png", (None, False)),                # a one-digit day is not read
])
def test_of_name(name, want):
    assert taken.of_name(name) == want


@pytest.mark.parametrize("rel, want", [
    ("2019/04/IMAG0335.jpg", "2019-04"),
    ("Pics/2019/04/x.jpg", "2019-04"),
    ("2019/x.jpg", None),
    ("2019/13/x.jpg", None),
    ("misc/04/x.jpg", None),
])
def test_of_folders(rel, want):
    assert taken.of_folders(rel) == want


def _jpeg(path, when):
    img = Image.new("RGB", (8, 8))
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = when
    img.save(path, exif=exif)


def test_resolve_order(tmp_path):
    _jpeg(tmp_path / "a.jpg", "2016:05:04 10:11:12")
    Image.new("RGB", (8, 8)).save(tmp_path / "plain.jpg")
    a, plain = str(tmp_path / "a.jpg"), str(tmp_path / "plain.jpg")
    # the name's time wins and the file is not even opened
    assert taken.resolve("2016/05/20160504_090000.jpg", a) == "2016-05-04 09:00:00"
    # the EXIF time when the name has none
    assert taken.resolve("2016/05/DSC_0001.jpg", a) == "2016-05-04 10:11:12"
    # an EXIF year far from the folder's is a camera with no clock: the folder month
    assert taken.resolve("2019/04/DSC_0001.jpg", a) == "2019-04"
    # a bare date in the name beats the folder
    assert taken.resolve("2019/04/IMG-20190402-WA0001.jpg", plain) == "2019-04-02"
    assert taken.resolve("2019/04/plain.jpg", plain) == "2019-04"
    assert taken.resolve("misc/plain.jpg", plain) == ""


def test_backfill_sets_each_row_once(tmp_path):
    root = tmp_path / "pics"
    (root / "2016" / "05").mkdir(parents=True)
    _jpeg(root / "2016" / "05" / "DSC_1.jpg", "2016:05:04 10:11:12")
    conn = db.connect(str(tmp_path / "t.db"))
    conn.execute("INSERT INTO files (rel, size, mtime, status) VALUES ('2016/05/DSC_1.jpg', 1, 'x', 'done')")
    conn.execute("INSERT INTO files (rel, size, mtime, status) VALUES ('2016/05/gone.jpg', 1, 'x', 'gone')")
    conn.execute("INSERT INTO files (rel, size, mtime, status) VALUES ('../escape.jpg', 1, 'x', 'done')")
    assert taken.backfill(conn, str(root), lambda: False) == 2
    got = dict(conn.execute("SELECT rel, taken FROM files").fetchall())
    assert got == {"2016/05/DSC_1.jpg": "2016-05-04 10:11:12", "2016/05/gone.jpg": None, "../escape.jpg": ""}
    assert taken.backfill(conn, str(root), lambda: False) == 0
