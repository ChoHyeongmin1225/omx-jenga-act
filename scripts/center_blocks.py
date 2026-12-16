"""손목 카메라로 블록을 찾아 하나씩 화면 중앙에 맞추고 관절값을 기록한다.
그리퍼는 수직 아래(pitch=pi/2), 손목 높이 Z 고정. 화면 오른쪽 = yaw 감소 쪽, 화면 아래 = 베이스 쪽(어제 확인)."""
import sys, os, time, math, json, cv2, numpy as np
from dxl_util import Arm
from kin import ik_wrist
from cam import open_cam, grab

OUT = sys.argv[1] if len(sys.argv) > 1 else '/tmp/center_out'; os.makedirs(OUT, exist_ok=True)
Z = 0.20                  # 손목(joint4) 높이 [m]. 0.215에서는 r=0.22에 닿지 않음
# 실측 이미지 야코비안 (12-16, r=0.20, Z=0.20, 640x480 기준): yaw +0.1rad → x +150px, r -0.02m → y -59px
PX_PER_YAW_AT_020 = 1500.0   # px/rad, r에 비례한다고 가정
PX_PER_M_R = 2950.0          # px/m
DARK = 45
MIN_AREA = 1500           # 640x480 기준 픽셀

def detect(img):
    s = cv2.resize(img, (640, 480)); g = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    _, m = cv2.threshold(g, DARK, 255, cv2.THRESH_BINARY_INV)      # 고정 임계값: 블록 6~31, 판 그림자 57~70 (12-16 측정)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < MIN_AREA: continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        x, y, bw, bh = cv2.boundingRect(c)
        edge = x <= 2 or y <= 2 or x + bw >= 638 or y + bh >= 478
        out.append(dict(c=(cx, cy), size=(w, h), ang=ang, area=cv2.contourArea(c), edge=edge, cnt=c))
    return s, out

def pose(a, yaw, r, ms=1500):
    j2, j3, j4 = ik_wrist(r, Z, math.pi / 2)
    a.move({11: yaw, 12: j2, 13: j3, 14: j4}, ms)
    return dict(j1=yaw, j2=j2, j3=j3, j4=j4)

def step(yaw, r, cx, cy, gain=1.0):
    """화면 (cx,cy)의 물체를 중앙에 오게 하는 (yaw, r)."""
    ex, ey = cx - 320, cy - 240
    return yaw - gain * ex / (PX_PER_YAW_AT_020 * r / 0.20), r - gain * ey / PX_PER_M_R
def to_world(yaw, r, cx, cy): return step(yaw, r, cx, cy)

cam = open_cam(); a = Arm(); results = []
for _ in range(20): cam.read()   # 노출 안정화
try:
    # 1) 탐색
    cands = []
    if os.environ.get('SCAN_ONLY'): pass
    for k, yaw in enumerate(np.arange(-0.6, 1.21, 0.3)):
        for r in (0.14, 0.20):
            pose(a, float(yaw), r, 2500 if not cands and k == 0 else 1500); time.sleep(0.3)
            s, ds = detect(grab(cam))
            for d in ds:
                cands.append((*to_world(float(yaw), r, *d['c']), float(yaw), r, d['area'], d['edge'])); cv2.drawContours(s, [d['cnt']], -1, (0, 0, 255), 3)
            cv2.putText(s, f"yaw{yaw:+.1f} r{r:.2f} n={len(ds)}", (5, 30), 0, 0.9, (0, 255, 255), 2)
            cv2.imwrite(f"{OUT}/scan_y{yaw:+.1f}_r{r:.2f}.jpg", s)
            print(f"scan yaw={yaw:+.2f} r={r:.2f}: {len(ds)} blobs", flush=True)
    if os.environ.get('SCAN_ONLY'): raise SystemExit
    # 군집 (5cm 이내 같은 블록)
    clusters = []
    for y_, r_, sy, sr, area, edge in cands:
        p = np.array([r_ * math.cos(y_), r_ * math.sin(y_)]); src = (sy, sr, area - (1e6 if edge else 0))
        for cl in clusters:
            if np.linalg.norm(cl['p'] / cl['n'] - p) < 0.05:
                cl['p'] += p; cl['n'] += 1
                if src[2] > cl['src'][2]: cl['src'] = src
                break
        else: clusters.append(dict(p=p.copy(), n=1, src=src))
    clusters = [cl for cl in clusters if cl['n'] >= 2]
    print("clusters:", [(round(math.atan2(c['p'][1], c['p'][0]), 2), round(float(np.linalg.norm(c['p'] / c['n'])), 3), c['n']) for c in clusters])
    # 2) 각 후보를 중앙으로
    for bi, cl in enumerate(clusters):
        yaw, r = cl['src'][0], cl['src'][1]          # 블록이 가장 크게(가장자리에 안 걸리게) 보였던 탐색 자세에서 시작
        d = None
        for it in range(10):
            r = min(max(r, 0.09), 0.21); jp = pose(a, yaw, r); time.sleep(0.4)
            s, ds = detect(grab(cam))
            if not ds: print(f"block{bi} it{it}: lost"); d = None; break
            d = min(ds, key=lambda d: (d['c'][0] - 320) ** 2 + (d['c'][1] - 240) ** 2)
            ex, ey = d['c'][0] / 640 - 0.5, d['c'][1] / 480 - 0.5
            print(f"block{bi} it{it}: yaw={yaw:+.3f} r={r:.3f} err=({ex:+.3f},{ey:+.3f}) ang={d['ang']:.0f} size={d['size'][0]:.0f}x{d['size'][1]:.0f} edge={d['edge']}", flush=True)
            if abs(ex) < 0.025 and abs(ey) < 0.025: break
            yaw, r = step(yaw, r, *d['c'], gain=0.8)
        if d is None: continue
        cv2.drawContours(s, [d['cnt']], -1, (0, 0, 255), 2); cv2.drawMarker(s, (320, 240), (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
        cv2.imwrite(f"{OUT}/block{bi}.jpg", s)
        results.append(dict(block=bi, yaw=yaw, r=r, Z=Z, joints=jp, err=(ex, ey), img_angle_deg=d['ang'], size_px=d['size'], touches_edge=d['edge']))
    json.dump(results, open(f"{OUT}/centered.json", "w"), indent=1, default=float)
    print(json.dumps(results, indent=1, default=float))
except Exception as ex:
    print("ABORT (torque kept)", ex)
finally:
    a.close(); cam.release()
