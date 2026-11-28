import importlib.util
import io
from pathlib import Path
import random
import re
import tempfile
from threading import Barrier, Lock
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('nyu_download',Path(__file__).resolve().parents[2]/'maintenance/download_nyu_test.py')
download=importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


class DownloaderTest(unittest.TestCase):
    def test_parallel_prefetch_extracts_zip_member_in_order(self):
        contents = random.Random(42).randbytes(3200)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('bathroom_0050/r-1.ppm', contents)
        payload = buffer.getvalue()
        first_window = Barrier(4)
        lock = Lock()
        requests = []

        class Response(io.BytesIO):
            status = 206

        def opener(request, timeout):
            start, end = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', request.get_header('Range')).groups())
            with lock:
                requests.append(start)
            if start < 1024:
                first_window.wait(timeout=5)
            response = Response(payload[start:end+1])
            response.headers = {'Content-Range': f'bytes {start}-{end}/{len(payload)}'}
            return response

        with download.RangeReader('https://test', len(payload), block_size=256, opener=opener,
                                  workers=4) as reader:
            with zipfile.ZipFile(reader) as archive, tempfile.TemporaryDirectory() as tmp:
                member = archive.infolist()[0]
                reader.prefetch_through(member.header_offset + member.compress_size)
                target = Path(tmp) / 'frame.ppm'
                download.extract_member(archive, member, target)
                self.assertEqual(target.read_bytes(), contents)
                self.assertEqual(download.crc(target), member.CRC)
        self.assertEqual(sorted(start for start in requests if start < 1024), [0, 256, 512, 768])

    def test_range_reader_zip_and_crc_extraction(self):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as f:
            f.writestr('bathroom_0050/r-1.ppm',b'RGB payload'*1000)
        payload=buffer.getvalue()
        class Response(io.BytesIO):
            status=206
        def opener(request,timeout):
            start,end=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',request.get_header('Range')).groups())
            response=Response(payload[start:end+1])
            response.headers={'Content-Range':f'bytes {start}-{end}/{len(payload)}'}
            return response
        reader=download.RangeReader('https://test',len(payload),block_size=37,opener=opener)
        with zipfile.ZipFile(reader) as f, tempfile.TemporaryDirectory() as tmp:
            member=f.infolist()[0];p=Path(tmp)/'r.ppm'
            download.extract_member(f,member,p)
            self.assertEqual(p.read_bytes(),b'RGB payload'*1000)
            self.assertEqual(download.crc(p),member.CRC)

    def test_physical_room_and_exact_recording_selection(self):
        member=zipfile.ZipInfo('data/kitchen_0029a/r-1.ppm')
        self.assertEqual(download.selected_path(member,{'kitchen_0029'})[1],'kitchen_0029')
        self.assertIsNone(download.selected_path(member,{'kitchen_0029'},{'kitchen_0029b'}))
        self.assertIsNotNone(download.selected_path(member,{'kitchen_0029'},{'kitchen_0029a'}))
        self.assertIsNone(download.selected_path(member,{'bedroom_0001'}))
        alias=zipfile.ZipInfo('bookstore_0001f/r-1.ppm')
        self.assertIsNone(download.selected_path(alias,{'bookstore_0001'},excluded={'bookstore_0001f'}))

    def test_unsafe_archive_path_rejected(self):
        with self.assertRaises(ValueError):
            download.selected_path(zipfile.ZipInfo('../bedroom_0001/r-1.ppm'),{'bedroom_0001'})


if __name__=='__main__':unittest.main()
