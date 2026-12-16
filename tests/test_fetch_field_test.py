import hashlib
from io import BytesIO
import zipfile
import pytest
from scripts.fetch_field_test import checked, extract_member


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_extract_metadata_and_identity(compression):
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as archive:
        archive.writestr("data/fixture.mp4", b"test frame data")
    with zipfile.ZipFile(buf) as archive:
        raw = buf.getvalue()[:archive.start_dir]
        i = archive.infolist()[0]
        spec = dict(start=0, stop=len(raw), size=i.file_size, compressed=i.compress_size)
    assert extract_member(raw, "fixture.mp4", spec) == b"test frame data"
    with pytest.raises(ValueError, match="entry"):
        extract_member(raw, "other.mp4", spec)
    with pytest.raises(ValueError, match="range"):
        extract_member(raw[:-1], "fixture.mp4", spec)


def test_verify_before_writing_or_reusing(tmp_path):
    path = tmp_path/"clip"
    digest = hashlib.sha256(b"expected").hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        checked(path, digest, lambda: b"bad")
    assert not path.exists()
    checked(path, digest, lambda: b"expected")
    checked(path, digest, lambda: pytest.fail("unexpected second download"))
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="existing"):
        checked(path, digest, lambda: b"expected")
    assert path.read_bytes() == b"modified"
