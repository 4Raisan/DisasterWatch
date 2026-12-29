import unittest

from src.disasterwatch.common import peak_rss_bytes, rss_bytes


class MemoryTests(unittest.TestCase):
    def test_peak_covers_current_resident_memory(self):
        current = rss_bytes()
        self.assertGreater(current, 0)
        self.assertGreaterEqual(peak_rss_bytes(), current)
