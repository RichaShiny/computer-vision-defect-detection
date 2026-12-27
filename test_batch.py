import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from inspect_batch import check_split, files, report


class BatchTests(unittest.TestCase):
    def test_threshold_is_strict_and_filenames_are_escaped(self):
        out = io.StringIO()
        report(
            [0.2, 0.3], [(Path("=formula.png"), 0.3), (Path("part,2.png"), 0.4)], out
        )
        self.assertEqual(
            out.getvalue().splitlines()[1:],
            ["'=formula.png,0.3,0.3,no", '"part,2.png",0.4,0.3,yes'],
        )

    def test_copied_images_cannot_leak_across_groups(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            for p in (a, b):
                p.write_bytes(b"identical")
            with self.assertRaisesRegex(ValueError, "more than one"):
                check_split([a], [], [b])

    def test_empty_directory(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            files(Path(tmp))
