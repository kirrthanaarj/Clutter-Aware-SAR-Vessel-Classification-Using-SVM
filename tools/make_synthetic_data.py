"""SMOKE-TEST ONLY: fabricates a tiny SSDD-like VOC dataset so the code path can be tested without
the real data. Results obtained on this data mean NOTHING and must never be reported."""
import sys
from pathlib import Path
import cv2, numpy as np

out = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 80
(out / "JPEGImages").mkdir(parents=True, exist_ok=True); (out / "Annotations").mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(0)
for i in range(n):
    H, W = int(rng.randint(250, 400)), int(rng.randint(250, 500))
    img = rng.gamma(2.0, 12.0, (H, W)).astype(np.float32)
    for _ in range(rng.randint(2, 6)):                      # bright clutter blobs
        cv2.circle(img, (int(rng.randint(W)), int(rng.randint(H))), int(rng.randint(5, 25)), float(rng.randint(60, 140)), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0) * rng.gamma(4, 0.25, (H, W))
    objs = []
    for _ in range(rng.randint(1, 5)):
        w, h = int(rng.randint(8, 30)), int(rng.randint(5, 12)); x, y = int(rng.randint(5, W - w - 5)), int(rng.randint(5, H - h - 5))
        cv2.ellipse(img, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, float(rng.randint(150, 250)), -1)
        objs.append((x, y, x + w, y + h))
    cv2.imwrite(str(out / "JPEGImages" / f"{i:06d}.jpg"), np.clip(img, 0, 255).astype(np.uint8))
    xml = f"<annotation><size><width>{W}</width><height>{H}</height></size>" + "".join(
        f"<object><name>ship</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>" for a, b, c, d in objs) + "</annotation>"
    (out / "Annotations" / f"{i:06d}.xml").write_text(xml)
