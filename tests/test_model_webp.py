"""Direct WebP publication, mixed-format retention, and forecast resumption."""
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from pipeline import model_webp as webp, swath, unified_scheduler as scheduler
from pipeline.raster import write_frame
from web import meteogram


class ModelWebpTests(TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / 'gfs' / '2026121512'
        self.folder = self.run_dir / 'temp_2m'
        self.folder.mkdir(parents=True)
        self.image = Image.new('RGBA', (80, 80), (241, 36, 7, 151))
        self.image.putpixel((2, 2), (8, 10, 23, 0))

    def test_fast_lossless_is_the_only_raster(self) -> None:
        frame = self.folder / 'f00.webp'
        write_frame(self.image, frame)
        self.assertEqual(list(self.folder.iterdir()), [frame])
        with Image.open(frame) as result:
            self.assertEqual(result.format, 'WEBP')
            self.assertEqual(result.size, self.image.size)
            self.assertEqual(result.convert('RGBA').tobytes(), self.image.tobytes())
        self.assertEqual(webp.available_copies(self.run_dir), {'temp_2m': {'f00': 'webp'}})

    def test_reject_changed_pixels_before_replacement(self) -> None:
        path = self.folder / 'f00.webp'
        write_frame(self.image, path)
        data = path.read_bytes()
        other = BytesIO()
        Image.new('RGBA', self.image.size).save(other, 'WEBP', lossless=True)
        with patch.object(self.image, 'save', side_effect=lambda out, *args, **kw: out.write(other.getvalue())):
            with self.assertRaises(ValueError):
                write_frame(self.image, path)
        self.assertEqual(path.read_bytes(), data)

    def test_mixed_run_resumes_without_duplicates_or_lossy_previews(self) -> None:
        for name in ('f00.png', 'f01.png', 'f01.webp', 'f02.webp', 'f03.loop.webp',
                     'f04.webp.tmp', 'f05_15min.webp'):
            (self.folder / name).write_bytes(b'sample')
        self.assertEqual(set(webp.frame_files(self.folder)), {'f00', 'f01', 'f02', 'f05_15min'})
        self.assertEqual(set(meteogram._frames(self.folder)), {0, 1, 2})
        model = SimpleNamespace(snow_products=False, rendered_params=['temp_2m'], get_fxx=lambda hour: range(5))
        self.assertEqual(scheduler._get_completed_fxx_for_run(self.run_dir, model), {0, 1, 2})
        with patch.object(scheduler, 'RENDERED_DIR', self.root):
            self.assertTrue(scheduler._is_run_actually_complete('gfs', self.run_dir.name, [0, 1, 2]))
            self.assertFalse(scheduler._is_run_actually_complete('gfs', self.run_dir.name, [0, 1, 2, 3]))
        stamp = (self.folder / 'f01.webp').stat().st_mtime_ns + 1000000
        os.utime(self.folder / 'f01.png', ns=(stamp, stamp))
        self.assertEqual(webp.frame_files(self.folder)['f01'].suffix, '.png')
        self.assertEqual(webp.available_copies(self.run_dir)['temp_2m'],
                         {'f02': 'webp', 'f05_15min': 'webp'})

    def test_running_swath_reads_both_formats_and_publishes_webp(self) -> None:
        self.image.save(self.folder / 'f01.png')
        write_frame(Image.new('RGBA', self.image.size, (0, 12, 3, 20)), self.folder / 'f02.webp')
        swath.finalize_swath(self.run_dir, 'temp_2m', 'swath')
        with Image.open(self.run_dir / 'swath' / 'f02.webp') as result:
            self.assertEqual(result.getpixel((0, 0)), (241, 36, 7, 151))
            self.assertEqual(result.getpixel((2, 2)), (0, 12, 3, 20))
        self.assertFalse(list((self.run_dir / 'swath').glob('*.png')))
