from copy import deepcopy
import base64
from hashlib import sha256
import json
import unittest
import zlib

from pinexp.v3 import demoview as demo


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = demo.OUT/"results"
        cls.items = demo.load_json(cls.root/"manifest.json")

    def test_asof_never_chooses_future_or_preview(self):
        rows = [{"time_s":s} for s in (1.,1.02,1.04)]
        self.assertIs(demo.before(rows,1.039,1), rows[1])
        self.assertIs(demo.before(rows,1.04,1), rows[2])
        for t,start in ((.99,0),(1.03,1.021),(1.1,1)):
            with self.assertRaises(ValueError):
                demo.before(rows,t,start)

    def test_five_independent_recordings_no_resets_assumed(self):
        self.assertEqual(len({e["meta"]["episode_id"] for e in self.items}),5)
        index = (demo.OUT/"index.html").read_text()
        for e in self.items:
            m,s=e["meta"],e["source"]
            self.assertIn("results/"+e["page"],index)
            self.assertIsNone(s["reset_batch"])
            self.assertFalse(m["transition"] or m["eligible_for_rl"] or m["autonomous"])
            self.assertEqual(demo.digest(s), m["source_sha256"])
            folder = demo.CODES/s["folder"]
            raw = demo.asof.packet_rows(folder)
            window = [p for p in raw if s["open_seq"]<=p["seq"]<s["close_seq"]]
            self.assertEqual(max(window,key=lambda v:v["state"][7])["seq"],m["seq"])
            self.assertEqual(demo.before(raw,m["cutoff_s"],s["formal_start_s"])["state"],s["state56"])
            cams=demo.asof.read_cameras(folder)
            path=self.root/e["page"]
            self.assertEqual(demo.checksum(path),e["page_sha256"])
            data=json.loads(path.read_text().split('id="payload" type="application/json">')[1].split("</script>")[0])
            self.assertEqual(m,data["meta"])
            for k in demo.ROLES:
                frame=demo.before(cams[k],m["cutoff_s"],s["formal_start_s"])
                self.assertEqual(frame["frame"],m["frame_seq"][k])
                self.assertEqual(frame["time_s"],m["frame_s"][k])
                a=base64.b64decode(data["images"][k].split(",")[1])
                i=a.index(b"IDAT")
                raw_rgb=zlib.decompress(a[i+4:i+4+int.from_bytes(a[i-4:i],"big")])
                w,h=m["size_wh"][k]
                stride=3*w+1
                self.assertEqual(len(raw_rgb),h*stride)
                rgb=b"".join(raw_rgb[j+1:j+stride] for j in range(0,len(raw_rgb),stride))
                self.assertEqual(sha256(rgb).hexdigest(),s["frames"][k]["rgb_sha256"])

    def test_abstain_and_reject_wrong_identity(self):
        item=self.items[0]
        blank=dict.fromkeys(demo.ROLES)
        labels=dict(item["meta"],status="abstained",target=None,centers=blank,axes=blank,
                    reason="uncertain_axis",same_point_confirmed=False)
        self.assertFalse(demo.check(item,labels))
        for wrong in (self.items[1],deepcopy(item)):
            if wrong==item:
                wrong["source"]["feedback_seq"] += 1
            with self.assertRaises(ValueError):
                demo.check(wrong,labels)
        with self.assertRaises(ValueError):
            demo.check(item,dict(labels,transition=True))
