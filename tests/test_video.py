"""Real encode/decode tests using tiny lossless clips made in a temp directory."""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

try:
    import av
    from PIL import Image
except ImportError:
    av = None

if av is not None:
    from watch_wisely.video import VideoReader, resize_frame


@unittest.skipIf(av is None, "install watch-wisely[video] to run decoder tests")
class VideoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"fixture.mkv"

    def make_clip(self, pts=(0, 1, 2, 3)):
        colors = [(255,0,0),(0,255,0),(0,0,255),(255,255,0)]
        with av.open(str(self.path), "w") as out:
            stream = out.add_stream("ffv1", rate=4)
            stream.width, stream.height = 64, 32
            stream.pix_fmt = "bgr0"
            stream.codec_context.time_base = Fraction(1,4)
            for stamp, color in zip(pts, colors):
                frame = av.VideoFrame.from_image(Image.new("RGB", (64,32), color))
                frame.pts, frame.time_base = stamp, Fraction(1,4)
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)

    def test_exact_mapping_pixels_and_order(self):
        self.make_clip()
        reader = VideoReader(self.path)
        self.assertEqual(reader.timestamps, (0, .25, .5, .75))
        self.assertEqual(reader.duration_s, 1)
        frames = reader.read([.99, 0, .25, .5])
        self.assertEqual([f.frame_id for f in frames], [3,0,1,2])
        self.assertEqual(frames[0].image.size, (448,224))
        self.assertEqual(frames[2].image.getpixel((0,0)), (0,255,0))
        self.assertEqual(frames[0].timestamp_s, .75)
        self.assertEqual(frames[0].requested_s, .99)

    def test_variable_spacing_and_nonzero_start(self):
        self.make_clip((4,5,8,10))
        reader = VideoReader(self.path)
        self.assertEqual(reader.timestamps, (0,.25,1,1.5))
        self.assertEqual([f.frame_id for f in reader.read([.9,1,1.5])], [1,2,3])

    def test_collisions_and_bounds(self):
        self.make_clip()
        reader = VideoReader(self.path)
        for times in [[], [0,.1], [-.1], [1], [float("nan")], [float("inf")], [True]]:
            with self.assertRaises(ValueError):
                reader.read(times)
        with self.assertRaises(ValueError):
            reader.read([.26], seen_frame_ids={1})
        # Failed batches have not consumed frames.
        self.assertEqual(reader.read([.26])[0].frame_id, 1)

    def test_single_frame_clip(self):
        self.make_clip((0,))
        reader = VideoReader(self.path)
        self.assertEqual(reader.read([0])[0].frame_id, 0)
        with self.assertRaises(ValueError):
            reader.read([0,.1])

    def test_changed_file(self):
        self.make_clip()
        reader = VideoReader(self.path)
        with self.path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            reader.read([0])

    def test_real_reader_session_uses_decoded_evidence(self):
        from watch_wisely.actions import Decision
        from watch_wisely.controller import Answer
        from watch_wisely.session import ObservationSession
        with av.open(str(self.path), "w") as out:
            stream = out.add_stream("ffv1", rate=4)
            stream.width, stream.height = 64, 32
            stream.pix_fmt = "bgr0"
            for _ in range(33):
                frame = av.VideoFrame.from_image(Image.new("RGB", (64,32), "red"))
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        session = ObservationSession(VideoReader(self.path))
        first = session.frames[0]
        self.assertNotEqual(first.requested_s, first.timestamp_s)
        result = session.apply(Decision(Answer("A", (first.timestamp_s,), "", .9), None))
        self.assertEqual(result["unique_frames"], 8)
        self.assertEqual(result["evidence"], [first.timestamp_s])
        from watch_wisely.baselines import observe_uniform
        for count in (8, 16, 24):
            observation = observe_uniform(VideoReader(self.path), count)
            self.assertEqual(len(observation.frames), count)
            self.assertEqual(len({f.frame_id for f in observation.frames}), count)
            for frame in observation.frames:
                self.assertEqual(frame.image.size, (448, 224))
                self.assertEqual(frame.image.getpixel((0, 0)), (255, 0, 0))
                self.assertLessEqual(frame.timestamp_s, frame.requested_s)

    def make_h264(self, frames=240, fps=24, gop=48, bframes=2):
        """Inter-coded clip with B-frames; frame i is a unique grey level."""
        path = Path(self.tmp.name)/"inter.mp4"
        with av.open(str(path), "w") as out:
            stream = out.add_stream("libx264", rate=fps)
            stream.width, stream.height = 64, 48
            stream.pix_fmt = "yuv420p"
            stream.options = {"g": str(gop), "bf": str(bframes), "crf": "0", "preset": "ultrafast"}
            for i in range(frames):
                frame = av.VideoFrame.from_image(Image.new("RGB", (64,48), (i, i, i)))
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        return path

    def test_seek_path_matches_full_scan_on_inter_coded_video(self):
        path = self.make_h264()
        reader = VideoReader(path)
        self.assertIsNotNone(reader._pts, "packet index should be usable for this clip")
        self.assertEqual(len(reader.timestamps), 240)
        # Timestamps from packets equal those from a full decode.
        decoded_times, decoded_end = reader._index_by_decoding()
        self.assertEqual(reader.timestamps, tuple(t-decoded_times[0] for t in decoded_times))
        self.assertAlmostEqual(reader.duration_s, decoded_end-decoded_times[0])
        requested = [0.0, 0.01, 1.3, 1.31, 4.99, 9.9, 7.2, 2.0]
        requested = [t for t in requested if t < reader.duration_s]
        calls = []
        original = reader._read_by_scanning
        reader._read_by_scanning = lambda ids: calls.append(ids) or original(ids)
        fast = reader.read([0, 1.3, 4.99, 9.9, 7.2, 2.0])
        self.assertEqual(calls, [], "seek path should not fall back to a full scan")
        slow_ids = tuple(f.frame_id for f in fast)
        slow = original(slow_ids)
        for frame in fast:
            self.assertEqual(frame.image.tobytes(), slow[frame.frame_id].tobytes())
            # Grey level encodes the frame index (allow tiny codec error at crf 0).
            self.assertLessEqual(abs(frame.image.getpixel((5, 5))[0]-frame.frame_id), 2)

    def test_resize_portrait_square_and_rgb(self):
        for size, expected in [((30,60),(224,448)), ((12,12),(448,448)),
                               ((1000,333),(448,149))]:
            result = resize_frame(Image.new("L",size))
            self.assertEqual(result.size, expected)
            self.assertEqual(result.mode, "RGB")

