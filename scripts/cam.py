"""C270 캡처 헬퍼. 4:3 전체 시야(1280x960), 노출·화이트밸런스 수동 고정(12-16 판 조명 기준)."""
import subprocess, cv2
EXPOSURE = 300          # exposure_time_absolute (100us 단위). 250에서 판 p50≈78
WB = 4600
def set_manual(exposure=EXPOSURE, wb=WB):
    subprocess.run(['v4l2-ctl', '-d', '/dev/video0',
                    '--set-ctrl=white_balance_automatic=0', f'--set-ctrl=white_balance_temperature={wb}',
                    '--set-ctrl=exposure_dynamic_framerate=0', '--set-ctrl=auto_exposure=1',
                    f'--set-ctrl=exposure_time_absolute={exposure}', '--set-ctrl=gain=8'], check=True)
def open_cam(w=1280, h=960, manual=True):
    c = cv2.VideoCapture(0, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); c.set(3, w); c.set(4, h)
    if manual: set_manual()
    for _ in range(15): c.read()
    return c
def grab(c, flush=8):
    for _ in range(flush): ok, f = c.read()     # 버퍼에 오래된 프레임 4장이 있음(12-16 측정) → 8장 버림
    assert ok; return f
def boost(f, target=110):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()
    return cv2.convertScaleAbs(f, alpha=min(4, target / max(g, 1)))
