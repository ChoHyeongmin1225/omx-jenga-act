"""손으로 가르치기(kinesthetic teaching) 녹화 도구 — ACT 학습용 원본 데이터.

실행 (Jetson 모니터 앞 터미널에서):
    cd ~/omx_jenga/scripts && python3 record_demo.py
키 (카메라 창이 선택된 상태에서):
    t       팔(ID11~14) 토크 켜기/끄기. 끄면 손으로 움직일 수 있음 — 끄기 전에 팔을 손으로 받칠 것!
    Space   녹화 시작 / 끝내고 저장
    x       지금 녹화 버리기
    a / d   그리퍼 조금 열기 / 조금 닫기   (A / D = 크게)
    o / c   그리퍼 완전히 열기 / 닫기(블록에 닿으면 낮은 전류로 쥐고 멈춤)
    q, Esc  종료 (팔 토크를 켜서 그 자리에 고정한 뒤 종료)

저장: ~/omx_jenga/data/raw/ep_NNNN.npz
    ts (T,)           시각 [s]
    q (T,5)           관절 1~4 + 그리퍼 모터 각도 [rad]  (관측 state)
    g_goal (T,)       그 시점의 그리퍼 목표 [rad]       (그리퍼 action)
    jpg (T,) object   640x480 JPEG 바이트 (손목 카메라)
팔 action은 변환 단계에서 q[t+1]로 만든다(리더 암이 없으므로).
"""
import os, sys, time, json, glob
import cv2, numpy as np
from dynamixel_sdk import GroupSyncRead
from dxl_util import Arm, ARM, A_TORQUE, A_POS, A_GOAL, pos2rad, G_OPEN, G_CLOSE, gripper
from cam import set_manual

FPS = 30
WIN = 'OMX teach (wrist cam)'
def _win():
    """크게, 항상 맨 위, 화면 가운데 (3440x1440 모니터에서 작은 창이 다른 창에 가려졌음 — 12-16)"""
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1280, 960); cv2.moveWindow(WIN, 1080, 200)
    try: cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception: pass
OUT = os.path.expanduser('~/omx_jenga/data/selftest' if '--selftest' in sys.argv else '~/omx_jenga/data/raw'); os.makedirs(OUT, exist_ok=True)
IDS = ARM + [15]
STEP, BIG = 40, 160                      # 그리퍼 한 번 누를 때 이동량 (tick)
SELFTEST = '--selftest' in sys.argv      # 창·키 없이 2초 녹화해 파이프라인만 확인

def next_index():
    ns = [int(os.path.basename(f)[3:7]) for f in glob.glob(f'{OUT}/ep_*.npz')]
    return max(ns, default=-1) + 1

def main():
    a = Arm()
    sr = GroupSyncRead(a.p, a.h, A_POS, 4)
    for i in IDS: sr.addParam(i)
    def read_q():
        if sr.txRxPacket() != 0: return None
        v = [sr.getData(i, A_POS, 4) for i in IDS]
        return np.array([pos2rad(x - (1 << 32) if x >= 1 << 31 else x) for x in v])

    cam = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); cam.set(3, 640); cam.set(4, 480); cam.set(cv2.CAP_PROP_FPS, FPS)
    set_manual()
    for _ in range(10): cam.read()
    if not SELFTEST: _win()

    g_goal = a.pos(15); gripper(a, g_goal, wait=0.1)        # 그리퍼는 키보드로만 움직임 (토크 ON 유지)
    arm_free = False
    rec, buf = False, None
    ep = next_index()
    print(f"[record] 저장 위치 {OUT}, 다음 에피소드 번호 {ep}. 팔은 지금 토크 ON(고정).", flush=True)
    t_self = time.time()
    try:
        while True:
            ok, frame = cam.read()                           # 카메라가 30fps로 루프 속도를 정함
            if not ok: print("camera read failed"); break
            q = read_q()
            if q is None: continue
            if rec:
                buf['ts'].append(time.time()); buf['q'].append(q); buf['g'].append(pos2rad(g_goal))
                buf['jpg'].append(cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())

            if SELFTEST:
                key = -1
                el = time.time() - t_self
                if el > 3.0: key = ord('q')
                elif el > 2.5 and rec: key = ord(' ')
                elif 0.3 < el < 2.5 and not rec: key = ord(' ')
            else:
                v = frame.copy()
                msg = [f"ep {ep}  " + (f"REC {len(buf['ts'])/FPS:5.1f}s" if rec else "idle"),
                       f"ARM: {'FREE (hand)' if arm_free else 'HOLD'}   gripper {g_goal}",
                       "t:arm free/hold  space:rec/save  x:discard  a/d o/c:grip  q:quit"]
                for k, m in enumerate(msg):
                    cv2.putText(v, m, (8, 24 + 24 * k), 0, 0.6, (0, 0, 255) if rec and k == 0 else (0, 255, 255), 2)
                if rec: cv2.circle(v, (620, 20), 10, (0, 0, 255), -1)
                cv2.imshow(WIN, v)
                key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            elif key == ord('t'):
                arm_free = not arm_free
                for i in ARM:
                    if arm_free: a.wr(i, A_TORQUE, 0, 1)
                    else:
                        a.wr(i, A_GOAL, a.pos(i), 4); a.wr(i, A_TORQUE, 1, 1)   # 지금 자세 그대로 고정
                print(f"[record] arm {'FREE' if arm_free else 'HOLD'}", flush=True)
            elif key in (ord('a'), ord('d'), ord('A'), ord('D')):
                s = BIG if key in (ord('A'), ord('D')) else STEP
                g_goal = int(np.clip(g_goal + (-s if key in (ord('a'), ord('A')) else s), G_OPEN, G_CLOSE))
                a.h.write4ByteTxRx(a.p, 15, A_GOAL, g_goal)
            elif key in (ord('o'), ord('c')):
                g_goal = G_OPEN if key == ord('o') else G_CLOSE
                a.h.write4ByteTxRx(a.p, 15, A_GOAL, g_goal)
            elif key == ord(' '):
                if not rec:
                    rec, buf = True, dict(ts=[], q=[], g=[], jpg=[])
                    print(f"[record] ep {ep} 녹화 시작", flush=True)
                else:
                    rec = False
                    n = len(buf['ts'])
                    if n < FPS:
                        print(f"[record] {n}프레임뿐이라 버림", flush=True)
                    else:
                        fn = f"{OUT}/ep_{ep:04d}.npz"
                        np.savez(fn, ts=np.array(buf['ts']), q=np.array(buf['q']), g_goal=np.array(buf['g']),
                                 jpg=np.array(buf['jpg'], dtype=object),
                                 meta=json.dumps(dict(fps=FPS, joints=['joint1', 'joint2', 'joint3', 'joint4', 'gripper_motor'],
                                                      camera='C270 wrist 640x480', selftest=SELFTEST,
                                                      date=time.strftime('%Y-%m-%d %H:%M:%S'))))
                        print(f"[record] 저장 {fn}  ({n}프레임, {n/FPS:.1f}s, 실제 {n/(buf['ts'][-1]-buf['ts'][0]):.1f}fps)", flush=True)
                        ep += 1
            elif key == ord('x') and rec:
                rec = False; print(f"[record] ep {ep} 버림", flush=True)
    finally:
        for i in ARM:                                        # 종료 시 팔을 지금 자세로 고정
            try: a.wr(i, A_GOAL, a.pos(i), 4); a.wr(i, A_TORQUE, 1, 1)
            except Exception: pass
        cam.release(); a.close(); cv2.destroyAllWindows()
        print("[record] 종료 — 팔은 토크 ON(고정) 상태", flush=True)

if __name__ == '__main__':
    main()
