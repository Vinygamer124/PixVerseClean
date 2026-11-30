"""Bản tham chiếu Python của WatermarkDetector.kt (dùng để chỉnh thông số trước khi sửa Kotlin).
Chạy:  python3 reference_mask.py input.mp4 out_mask.mp4
"""
import sys, subprocess, cv2, numpy as np

BAND_X, BAND_H = 0.52, 0.14

def odd(v):
    i = int(round(v)); return i + 1 if i % 2 == 0 else i

def band(w, h):
    x = int(w * BAND_X); return x, 0, w, int(h * BAND_H)

def detect_band(bgr):
    h, w = bgr.shape[:2]; s = max(1.0, w / 768.0)
    x0, y0, x1, y1 = band(w, h); roi = bgr[y0:y1, x0:x1]
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY); sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[..., 1]
    gs = cv2.resize(g, None, fx=0.25 / s, fy=0.25 / s, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(gs, 31), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
    d = g.astype(np.int16) - bg.astype(np.int16)
    sat_low = sat < 80
    strong = ((d > 26) & sat_low & (g > 70)).astype(np.uint8) * 255
    k29 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(29 * s),) * 2)
    reach = cv2.dilate(strong, k29)
    k3 = np.ones((3, 3), np.uint8)
    weak = (((d > 8) & sat_low & (reach > 0)).astype(np.uint8) * 255)
    weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, k3); weak = cv2.max(weak, strong)
    rec = strong.copy()                       # geodesic reconstruction: chỉ giữ phần viền mờ dính với lõi sáng
    for _ in range(int(16 * s)): rec = cv2.bitwise_and(cv2.dilate(rec, k3), weak)
    rec = cv2.morphologyEx(rec, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(9 * s),) * 2))
    cnt, _ = cv2.findContours(rec.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(rec); cv2.drawContours(out, cnt, -1, 255, -1)
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(7 * s),) * 2), iterations=2)

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); w = int(cap.get(3)); h = int(cap.get(4))
    p = subprocess.Popen(f"ffmpeg -v error -y -f rawvideo -pix_fmt gray -s {w}x{h} -r {fps} -i - -c:v libx264 -pix_fmt yuv420p {dst}".split(), stdin=subprocess.PIPE)
    while True:
        ok, f = cap.read()
        if not ok: break
        m = np.zeros((h, w), np.uint8); x0, y0, x1, y1 = band(w, h); m[y0:y1, x0:x1] = detect_band(f)
        p.stdin.write(m.tobytes())
    p.stdin.close(); p.wait()
