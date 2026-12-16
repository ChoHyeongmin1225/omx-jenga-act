"""베이스를 돌리며 비스듬히 내려다보는 사진을 찍는다. 사용: python3 scan.py OUTDIR"""
import sys, os, time, math, cv2, numpy as np
from dxl_util import Arm
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
TILTS = {"near": (-0.4, 0.2, 1.0), "far": (-0.4, 0.2, 0.6)}   # (j2,j3,j4), 그리퍼 pitch 합 0.8 / 0.4 rad
YAWS = [round(x, 2) for x in np.arange(-2.4, 2.41, 0.6)]
cam = cv2.VideoCapture(0, cv2.CAP_V4L2)
cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); cam.set(3, 1280); cam.set(4, 720)
for _ in range(20): cam.read()
a = Arm(); shots = []
try:
    for tname, (j2, j3, j4) in TILTS.items():
        yaws = YAWS if tname == "near" else YAWS[::-1]
        for k, y in enumerate(yaws):
            a.move({11: y, 12: j2, 13: j3, 14: j4}, 2500 if k == 0 else 1500)
            time.sleep(0.4)
            for _ in range(6): ok, f = cam.read()     # 버퍼 비우기
            fn = f"{out}/{tname}_yaw{y:+.2f}.jpg"; cv2.imwrite(fn, f); shots.append(fn)
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            print(f"{tname} yaw={y:+.2f} ({math.degrees(y):+.0f}deg) sharp={cv2.Laplacian(g, cv2.CV_64F).var():.0f}", flush=True)
finally:
    a.close(); cam.release()
