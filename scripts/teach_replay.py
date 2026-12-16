"""두 자세만 가르치면 로봇이 집기→쌓기를 스스로 재생하며 녹화하는 도구 (ACT 학습 데이터용).

실행 (Jetson 모니터 앞 터미널):
    cd ~/omx_jenga/scripts && python3 teach_replay.py
키 (카메라 창 선택 상태):
    t       팔 토크 끄기/켜기 (끄기 전에 팔을 손으로 받칠 것)
    1       지금 자세 = 집기 자세 (벌린 손가락이 블록 A를 감싼 자세)
    2       지금 자세 = 기준 자세 (같은 방식으로 블록 B를 감싼 자세. B는 쥐지 않음)
    h       지금 자세 = 시작 자세 (기본값: 공식 홈 자세)
    g       시작 자세로 이동
    p       경로 계산 → 검사 → 재생하며 녹화 (= 시도 1회)
    (재생 후) s 성공 / f 잡기 실패 / m 놓기 실패(어긋남·넘어짐) / x 기록 안 함
            → ~/omx_jenga/data/trials.csv 에 한 줄 추가, 영상·관절은 ep_NNNN.npz
가르친 자세는 ~/omx_jenga/data/taught.json 에 저장되고 다음 실행 때 불러온다(블록 위치 고정 실험).
    o c a d 그리퍼 열기 / 닫기 / 조금 열기 / 조금 닫기
    q, Esc  종료 (팔 토크 ON 유지)

경로: 시작 → A 앞(접근 방향으로 APP 뒤) → A → 쥐기 → 들기(B윗면+여유 높이) → B 위 → B기준+H+GAP 로 내리기
      → 놓기 → 접근 방향으로 물러나기 → 조금 위로 → 시작
저장: ~/omx_jenga/data/raw/ep_NNNN.npz  (record_demo.py와 같은 키 + action(T,5) = 명령한 관절 4 + 그리퍼 목표 [rad])
"""
import os, sys, time, json, glob, math
import cv2, numpy as np
from dynamixel_sdk import GroupSyncRead, GroupSyncWrite
from dxl_util import (Arm, ARM, HOME, LIMITS, CUR_ABORT, A_TORQUE, A_POS, A_GOAL, A_VEL, A_ACC, A_CUR,
                      pos2rad, rad2pos, G_OPEN, G_CLOSE, gripper)
from kin import fk_wrist, ik_wrist
from cam import set_manual

FPS = 30
GRIP_CUR = 450   # 집기 전류 한계 (기본 250은 블록이 미끄러짐, 12-16 시도 1). 단위 2.69mA, 모터 한계 1193
WIN = 'OMX teach & replay (wrist cam)'
def _win():
    """크게, 항상 맨 위, 화면 가운데 (3440x1440 모니터에서 작은 창이 다른 창에 가려졌음 — 12-16)"""
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1280, 960); cv2.moveWindow(WIN, 1080, 200)
    try: cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception: pass
H = 0.075          # 블록 높이 [m] (사용자 실측 7.5cm)
GAP = 0.003        # 내려놓을 때 B 윗면 위 여유
CLEAR = 0.025      # 옮길 때 들고 있는 블록 바닥과 B 윗면 사이 여유
APP = 0.04         # 접근/후퇴 거리 (그리퍼가 향하는 방향 기준)
V_LIN, V_ANG = 0.06, 0.6     # 구간 시간 계산용 속도 [m/s], [rad/s]
RANDOM = '--random' in sys.argv     # ACT 데이터 수집: 매 시도 블록 위치를 무작위로 정해 알려 주고, 그 위치에 맞춰 경로 계산
TAG = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else ('act' if RANDOM else '')   # 예: --tag tol → 허용 오차 실험별 파일 분리
OFFS = [0, 5, 10, 15, 20]          # 무작위 배치 후보 [mm] (테이프 모서리 기준)
OUT = os.path.expanduser('~/omx_jenga/data/raw' + (f'_{TAG}' if TAG else '')); os.makedirs(OUT, exist_ok=True)
TAUGHT = os.path.expanduser('~/omx_jenga/data/taught.json')
if RANDOM:   # 기준 자세는 실험 1과 같게 복사해서 쓰고, 시작(관찰) 자세 h는 ACT용 파일에만 저장
    _t = os.path.expanduser('~/omx_jenga/data/taught_act.json')
    if not os.path.exists(_t): import shutil; shutil.copy(TAUGHT, _t)
    TAUGHT = _t
TRIALS = os.path.expanduser('~/omx_jenga/data/trials' + (f'_{TAG}' if TAG else '') + '.csv')
L4 = 0.126
def reach(tp): return tp[1] + L4 * math.cos(tp[3])          # 베이스 축 ~ 손끝(end_effector) 수평 거리
def describe(tp):
    w = f"yaw {tp[0]:+.3f}({math.degrees(tp[0]):+.0f}deg) 손목 r {tp[1]:.3f} z {tp[2]:.3f} pitch {tp[3]:+.2f} 손끝까지 {reach(tp)*100:.1f}cm"
    if tp[1] > 0.235: w += "  [경고: 팔을 거의 다 폄]"
    return w

def task(q4):
    """관절 4개 → (yaw, r, z, pitch). r,z는 손목(joint4) 위치."""
    r, z = fk_wrist(q4[1], q4[2]); return np.array([q4[0], r, z, q4[1] + q4[2] + q4[3]])

def joints(tp):
    j2, j3, j4 = ik_wrist(tp[1], tp[2], tp[3]); return np.array([tp[0], j2, j3, j4])

def shift(tp, d, along_pitch=None, dz=0.0):
    """그리퍼가 향하는 방향(along_pitch)으로 d만큼, 그리고 위로 dz만큼 옮긴 자세."""
    p = tp.copy()
    if along_pitch is not None:
        p[1] += d * math.cos(along_pitch); p[2] -= d * math.sin(along_pitch)
    p[2] += dz; return p

def tip(tp):   # 손목 자세 -> 손끝 자세 (yaw, r, z, pitch)
    return np.array([tp[0], tp[1] + L4 * math.cos(tp[3]), tp[2] - L4 * math.sin(tp[3]), tp[3]])
def wrist(tq):
    return np.array([tq[0], tq[1] - L4 * math.cos(tq[3]), tq[2] + L4 * math.sin(tq[3]), tq[3]])

def plan(start, pick, bref):
    """keyframe 목록: (이름, 작업공간 자세(손목), 그리퍼 명령 'open'/'close'/None, 머무는 시간[s]).
    높이 계산은 손끝 기준(12-16 수정: 예전엔 손목 z를 썼는데 A·B pitch가 다르면 놓는 높이가 틀어졌음).
    - 쥔 블록이 기울지 않게 들고 나서는 pitch를 집을 때 값으로 유지
    - 놓는 손끝 높이 = A 집은 손끝 높이 + H + GAP (A·B 모두 판 위에 서 있으므로 B 쪽 높이는 안 씀)
    - 놓는 수평 위치 = B를 감쌌을 때의 손끝 위치"""
    pa, pb = tip(pick), tip(bref)
    z_carry = pa[2] + H + CLEAR
    lift = pa.copy(); lift[2] = z_carry
    above_b = pa.copy(); above_b[0], above_b[1] = pb[0], pb[1]; above_b[2] = z_carry
    place = above_b.copy(); place[2] = pa[2] + H + GAP
    lift, above_b, place = wrist(lift), wrist(above_b), wrist(place)
    retreat = shift(place, -APP, place[3])
    return [('start', start, 'open', 0.5),
            ('pre_pick', shift(pick, -APP, pick[3]), None, 0.2),
            ('pick', pick, 'close', 1.0),
            ('lift', lift, None, 0.2),
            ('above_b', above_b, None, 0.3),
            ('place', place, 'open', 0.8),
            ('retreat', retreat, None, 0.2),
            ('retreat_up', shift(retreat, 0, dz=0.03), None, 0.2),
            ('end', start, None, 0.3)]

def plate_axes(pick, bref):
    """판 좌표 단위벡터 (베이스 xy 기준). edge: A→B (테이프 가장자리 방향), inward: 그에 수직, 베이스 쪽."""
    xy = lambda t: np.array([t[1] * math.cos(t[0]), t[1] * math.sin(t[0])])
    a, b = xy(tip(pick)), xy(tip(bref)); e = (b - a) / np.linalg.norm(b - a)
    n = np.array([-e[1], e[0]]); n = n if n @ (-a) > 0 else -n
    return a, b, e, n

def moved(tp, d_xy):
    """손목 자세 tp의 손끝을 수평으로 d_xy [m] 옮긴 손목 자세 (높이·pitch 유지)."""
    t = tip(tp); x = t[1] * math.cos(t[0]) + d_xy[0]; y = t[1] * math.sin(t[0]) + d_xy[1]
    t[0], t[1] = math.atan2(y, x), math.hypot(x, y); return wrist(t)

def layout_poses(pick, bref, L):
    """L = (A_edge, A_in, B_edge, B_in) [mm]. A_edge: B 쪽으로, B_edge: A 쪽으로, *_in: 판 안쪽(베이스 쪽)으로."""
    _, _, e, n = plate_axes(pick, bref)
    return moved(pick, (L[0] * e + L[1] * n) / 1000), moved(bref, (-L[2] * e + L[3] * n) / 1000)

def seg_time(a, b):
    pa = np.array([a[1] * math.cos(a[0]), a[1] * math.sin(a[0]), a[2]])
    pb = np.array([b[1] * math.cos(b[0]), b[1] * math.sin(b[0]), b[2]])
    return max(1.2, np.linalg.norm(pb - pa) / V_LIN, abs(b[3] - a[3]) / V_ANG, abs(b[0] - a[0]) / V_ANG)

def trajectory(kf):
    """30Hz 프레임 목록: (작업공간 자세, 관절 4, 그리퍼 명령 이벤트 또는 None, keyframe 이름)."""
    out = []
    for k in range(len(kf)):
        name, tp, gcmd, dwell = kf[k]
        if k > 0:
            a = kf[k - 1][1]; T = seg_time(a, tp); n = max(2, int(round(T * FPS)))
            for i in range(1, n + 1):
                s = i / n; s = 10 * s**3 - 15 * s**4 + 6 * s**5          # min-jerk
                p = a + (tp - a) * s
                out.append((p, joints(p), None, name))
        for i in range(max(1, int(round(dwell * FPS)))):
            out.append((tp, joints(tp), gcmd if i == 0 else None, name))
    return out

def check(traj):
    """모든 프레임이 관절 한계 안인지, 프레임 사이 점프가 없는지."""
    prev = None
    for p, j, _, name in traj:
        for idx, i in enumerate(ARM):
            lo, hi = LIMITS[i]
            if not lo <= j[idx] <= hi: return f"{name}: joint{idx+1}={j[idx]:.2f} 한계 {LIMITS[i]} 밖"
        if prev is not None and np.max(np.abs(j - prev)) > 0.15: return f"{name}: 프레임 사이 점프 {np.max(np.abs(j-prev)):.2f} rad"
        prev = j
    return None

def main():
    a = Arm()
    sr = GroupSyncRead(a.p, a.h, A_CUR, 10)          # 126 전류(2) + 128 속도(4) + 132 위치(4)
    for i in ARM + [15]: sr.addParam(i)
    sw = GroupSyncWrite(a.p, a.h, A_GOAL, 4)
    def read():
        if sr.txRxPacket() != 0: return None, None
        cur, q = [], []
        for i in ARM + [15]:
            c = sr.getData(i, A_CUR, 2); c = c - 65536 if c >= 32768 else c
            p = sr.getData(i, A_POS, 4); p = p - (1 << 32) if p >= 1 << 31 else p
            cur.append(c); q.append(pos2rad(p))
        return np.array(q), np.array(cur)
    def write_goals(j4):
        sw.clearParam()
        for idx, i in enumerate(ARM):
            v = rad2pos(j4[idx]) & 0xFFFFFFFF; sw.addParam(i, list(v.to_bytes(4, 'little')))
        sw.txPacket()

    cam = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); cam.set(3, 640); cam.set(4, 480); cam.set(cv2.CAP_PROP_FPS, FPS)
    set_manual()
    for _ in range(10): cam.read()
    _win()

    g_goal = a.pos(15); gripper(a, g_goal, wait=0.1)
    arm_free = False
    start = task(np.array([HOME[i] for i in ARM])); pick = bref = None
    if os.path.exists(TAUGHT):
        T = json.load(open(TAUGHT)); start = np.array(T.get('start', start)); pick = np.array(T['pick']) if T.get('pick') else None
        bref = np.array(T['bref']) if T.get('bref') else None
        print(f"[teach] {TAUGHT} 불러옴: pick={'OK' if pick is not None else '--'} B={'OK' if bref is not None else '--'}", flush=True)
    def save_taught():
        json.dump(dict(start=start.tolist(), pick=None if pick is None else pick.tolist(), bref=None if bref is None else bref.tolist(),
                       date=time.strftime('%Y-%m-%d %H:%M:%S')), open(TAUGHT, 'w'), indent=1)
    trial_n = sum(1 for _ in open(TRIALS)) - 1 if os.path.exists(TRIALS) else 0
    pending = None; msg = "1: A 집기 자세, 2: B 기준 자세를 가르쳐 주세요"
    rng = np.random.default_rng(); layout = None
    def new_layout():
        for _ in range(200):
            L = tuple(int(v) for v in rng.choice(OFFS, 4))
            try:
                pa, pb = layout_poses(pick, bref, L)
                if check(trajectory(plan(start, pa, pb))) is None: return L
            except ValueError: pass
        return None
    def layout_text(L): return f"PLACE  A: edge+{L[0]} in+{L[1]} mm   B: edge+{L[2]} in+{L[3]} mm" if L else ""
    if RANDOM and pick is not None and bref is not None:
        layout = new_layout(); print(f"[teach] 무작위 배치 모드. 첫 배치 {layout_text(layout)}", flush=True)
    ep = max([int(os.path.basename(f)[3:7]) for f in glob.glob(f'{OUT}/ep_*.npz')], default=-1) + 1

    def show(frame, extra=""):
        v = frame.copy()
        lines = [f"ep {ep}  ARM {'FREE' if arm_free else 'HOLD'}  pick:{'OK' if pick is not None else '--'}  B:{'OK' if bref is not None else '--'}  grip {g_goal}",
                 msg, extra or layout_text(layout), "t free/hold 1 A 2 B h start g go-start p run | s ok f grasp-fail m place-fail x skip | o c a d grip q" + (" | n new-layout" if RANDOM else "")]
        for k, m in enumerate(lines):
            if m: cv2.putText(v, m, (8, 22 + 22 * k), 0, 0.5, (0, 255, 255), 1 if k == 3 else 2)
        cv2.imshow(WIN, v); return cv2.waitKey(1) & 0xFF

    def hold_all():
        for i in ARM: a.wr(i, A_GOAL, a.pos(i), 4); a.wr(i, A_TORQUE, 1, 1)

    def execute(traj):
        """재생하며 녹화. 성공하면 buf, 중단되면 (None, 이유)."""
        nonlocal g_goal
        for i in ARM: a.wr(i, A_ACC, 0, 4); a.wr(i, A_VEL, 0, 4)     # 시간 기반 프로파일 끔 → 30Hz 목표를 그대로 따름
        buf = dict(ts=[], q=[], action=[], g=[], jpg=[], kf=[])
        for p, j, gcmd, name in traj:
            if gcmd == 'close': g_goal = G_CLOSE; gripper(a, g_goal, current=GRIP_CUR, wait=0)
            elif gcmd == 'open': g_goal = G_OPEN; gripper(a, g_goal, wait=0)
            write_goals(j)
            ok, frame = cam.read()
            q, cur = read()
            if not ok or q is None: hold_all(); return None, "카메라/통신 읽기 실패"
            if np.any(np.abs(cur[:4]) > CUR_ABORT): hold_all(); return None, f"전류 초과 {cur[:4]} at {name}"
            buf['ts'].append(time.time()); buf['q'].append(q); buf['action'].append(np.r_[j, pos2rad(g_goal)])
            buf['g'].append(pos2rad(g_goal)); buf['kf'].append(name)
            buf['jpg'].append(cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
            show(frame, f"REC {name} {len(buf['ts'])/FPS:4.1f}s")
        return buf, None

    print(f"[teach] 저장 위치 {OUT}, 다음 에피소드 {ep}. 팔 토크 ON(고정).", flush=True)
    try:
        while True:
            ok, frame = cam.read()
            if not ok: print("camera read failed"); break
            key = show(frame)
            cur4 = lambda: np.array([pos2rad(a.pos(i)) for i in ARM])
            if key in (ord('q'), 27): break
            elif key == ord('t'):
                arm_free = not arm_free
                if arm_free:
                    for i in ARM: a.wr(i, A_TORQUE, 0, 1)
                else: hold_all()
                msg = f"팔 {'FREE — 손으로 받치세요' if arm_free else 'HOLD'}"
            elif key in (ord('1'), ord('2'), ord('h')):
                tp = task(cur4())
                if key == ord('1'): pick = tp; what = '집기(A)'
                elif key == ord('2'): bref = tp; what = '기준(B)'
                else: start = tp; what = '시작'
                save_taught()
                msg = f"{what} 저장: " + describe(tp)
                if abs(tp[3]) > 0.6: msg += "  [경고: 그리퍼가 많이 기울어짐 — 쌓을 높이에 팔이 닿지 않을 수 있음]"
                print("[teach]", msg, flush=True)
            elif key == ord('g'):
                if arm_free: hold_all(); arm_free = False
                try: a.move(dict(zip(ARM, joints(start))), 3000); msg = "시작 자세 도착"
                except Exception as ex: msg = f"이동 실패: {ex}"
            elif key in (ord('o'), ord('c'), ord('a'), ord('d')):
                g_goal = {ord('o'): G_OPEN, ord('c'): G_CLOSE}.get(key, int(np.clip(g_goal + (-40 if key == ord('a') else 40), G_OPEN, G_CLOSE)))
                a.h.write4ByteTxRx(a.p, 15, A_GOAL, g_goal)
            elif key == ord('p'):
                if pick is None or bref is None: msg = "1과 2를 먼저 가르쳐 주세요"; continue
                try:
                    run_pick, run_bref = layout_poses(pick, bref, layout) if RANDOM else (pick, bref)
                    traj = trajectory(plan(start, run_pick, run_bref)); err = check(traj)
                except ValueError as ex: err = f"닿지 않음: {ex}"
                if err: msg = "경로 거부: " + err; print("[teach]", msg, flush=True); continue
                if arm_free: hold_all(); arm_free = False
                try: a.move(dict(zip(ARM, joints(start))), 3000)        # 시작 자세로 (녹화 안 함)
                except Exception as ex: msg = f"시작 자세 이동 실패: {ex}"; continue
                g_goal = G_OPEN; gripper(a, g_goal, wait=0.8)
                print(f"[teach] 재생 시작 ({len(traj)/FPS:.1f}s)", flush=True)
                buf, why = execute(traj)
                if buf is None: msg = "중단: " + why; print("[teach]", msg, flush=True); continue
                pending = buf; msg = "재생 끝 — s 성공 / f 잡기 실패 / m 놓기 실패 / x 기록 안 함"
            elif key in (ord('s'), ord('f'), ord('m')) and pending is not None:
                result = {ord('s'): 'success', ord('f'): 'grasp_fail', ord('m'): 'place_fail'}[key]
                fn = f"{OUT}/ep_{ep:04d}.npz"; b = pending
                np.savez(fn, ts=np.array(b['ts']), q=np.array(b['q']), action=np.array(b['action']), g_goal=np.array(b['g']),
                         jpg=np.array(b['jpg'], dtype=object), kf=np.array(b['kf']),
                         meta=json.dumps(dict(fps=FPS, mode='teach_replay', joints=['joint1', 'joint2', 'joint3', 'joint4', 'gripper_motor'],
                                              camera=('C270 fixed overhead 640x480' if RANDOM else 'C270 wrist 640x480'), H=H, GAP=GAP, CLEAR=CLEAR, APP=APP,
                                              start=start.tolist(), pick=run_pick.tolist(), bref=run_bref.tolist(),
                                              layout_mm=layout, taught_pick=pick.tolist(), taught_bref=bref.tolist(),
                                              date=time.strftime('%Y-%m-%d %H:%M:%S'))))
                new = not os.path.exists(TRIALS)
                with open(TRIALS, 'a') as fh:
                    if new: fh.write("trial,time,result,episode,pick,bref,GAP,CLEAR,layout_mm\n")
                    trial_n += 1
                    fh.write(f"{trial_n},{time.strftime('%H:%M:%S')},{result},{os.path.basename(fn)},\"{run_pick.round(4).tolist()}\",\"{run_bref.round(4).tolist()}\",{GAP},{CLEAR},\"{list(layout) if layout else ''}\"\n")
                n_ok = sum(1 for l in open(TRIALS) if ',success,' in l)
                msg = f"시도 {trial_n}: {result} 기록 (누적 성공 {n_ok}/{trial_n}). 블록을 표시 자리에 다시 세우고 p"
                print("[teach]", msg, flush=True); ep += 1; pending = None
                if RANDOM: layout = new_layout(); print(f"[teach] 다음 배치 {layout_text(layout)}", flush=True)
            elif key == ord('n') and RANDOM and pending is None:
                layout = new_layout(); msg = "new layout"; print(f"[teach] 새 배치 {layout_text(layout)}", flush=True)
            elif key == ord('x') and pending is not None:
                pending = None; msg = "버림. 블록을 다시 세우고 다시 시도"; print("[teach]", msg, flush=True)
    finally:
        try: hold_all()
        except Exception: pass
        cam.release(); a.close(); cv2.destroyAllWindows()
        print("[teach] 종료 — 팔 토크 ON(고정)", flush=True)

if __name__ == '__main__':
    main()
