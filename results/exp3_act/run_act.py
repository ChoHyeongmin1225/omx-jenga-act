"""학습된 ACT 정책을 로봇에서 실행하고 시도 결과를 기록한다 (실험 3).

실행: cd ~/omx_jenga/scripts && python3 run_act.py --model ~/omx_jenga/models/act_v1 [--tag act_eval]
키 (카메라 창 선택 상태):
    n       새 무작위 배치 (데이터 수집과 같은 범위, 0~20mm 5mm 단위) — 블록을 그대로 세운다
    p       시작(홈) 자세로 이동 → 정책 실행 (최대 MAX_S초, 30Hz)
    q / Esc 실행 중이면 즉시 정지(그 자리 고정), 아니면 종료
    (실행 후) s 성공 / f 잡기 실패 / m 놓기 실패 / x 기록 안 함   → data/trials_<tag>.csv, raw_<tag>/ep_NNNN.npz
안전: 관절 한계 클램프, 스텝당 변화 MAX_DQ rad 제한, 팔 전류 CUR_ABORT 초과 시 정지. 그리퍼는 정책 출력이 중간값을 넘으면 닫기/열기.
"""
import os, sys, time, json, glob, argparse
import cv2, numpy as np
from dynamixel_sdk import GroupSyncRead, GroupSyncWrite
from dxl_util import Arm, ARM, HOME, LIMITS, CUR_ABORT, A_TORQUE, A_POS, A_GOAL, A_VEL, A_ACC, A_CUR, pos2rad, rad2pos, G_OPEN, G_CLOSE, gripper
from cam import set_manual
import teach_replay as tr
from act import Policy

FPS = 30; MAX_S = 25.0; MAX_DQ = 0.08          # 한 스텝(33ms) 최대 관절 변화 [rad] ≈ 2.4 rad/s
G_MID = (pos2rad(G_OPEN) + pos2rad(G_CLOSE)) / 2

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default=os.path.expanduser('~/omx_jenga/models/act_v1'))
    ap.add_argument('--tag', default='act_eval'); ap.add_argument('--k', type=float, default=0.01)
    ap.add_argument('--free', action='store_true', help='자유 배치 시연: 배치 안내 없음, 기록은 trials_act_free.csv')
    args = ap.parse_args()
    if args.free and args.tag == 'act_eval': args.tag = 'act_free'
    OUT = os.path.expanduser(f'~/omx_jenga/data/raw_{args.tag}'); os.makedirs(OUT, exist_ok=True)
    TRIALS = os.path.expanduser(f'~/omx_jenga/data/trials_{args.tag}.csv')
    T = json.load(open(os.path.expanduser('~/omx_jenga/data/taught_act.json')))
    pick, bref, start = np.array(T['pick']), np.array(T['bref']), np.array(T['start'])

    print("[act] 정책 로드...", flush=True); pol = Policy(args.model, k=args.k)
    # 카메라 위치 점검 기준: 학습 데이터 마지막 성공 에피소드의 시작 화면 (홈 자세)
    import csv as _csv
    _ok = [r['episode'] for r in _csv.DictReader(open(os.path.expanduser('~/omx_jenga/data/trials_act.csv'))) if r['result'] == 'success']
    _z = np.load(os.path.expanduser('~/omx_jenga/data/raw_act/' + _ok[-1]), allow_pickle=True)
    REF = cv2.cvtColor(cv2.imdecode(np.frombuffer(_z['jpg'][6], np.uint8), 1), cv2.COLOR_BGR2GRAY).astype(np.float32)
    a = Arm(); sr = GroupSyncRead(a.p, a.h, A_CUR, 10)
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
    def hold_all():
        for i in ARM: a.wr(i, A_GOAL, a.pos(i), 4); a.wr(i, A_TORQUE, 1, 1)

    cam = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); cam.set(3, 640); cam.set(4, 480); cam.set(cv2.CAP_PROP_FPS, FPS)
    set_manual()
    for _ in range(10): cam.read()
    tr.WIN = 'OMX ACT policy'; tr._win()

    # 데이터 수집과 같은 분포의 무작위 배치
    rng = np.random.default_rng()
    def new_layout(): return None if args.free else tuple(int(v) for v in rng.choice(tr.OFFS, 4))
    layout = new_layout(); msg = "p: run policy"; pending = None
    trial_n = sum(1 for _ in open(TRIALS)) - 1 if os.path.exists(TRIALS) else 0
    ep = max([int(os.path.basename(f)[3:7]) for f in glob.glob(f'{OUT}/ep_*.npz')], default=-1) + 1
    lt = lambda L: "FREE placement (0~20mm)" if L is None else f"PLACE  A: edge+{L[0]} in+{L[1]} mm   B: edge+{L[2]} in+{L[3]} mm"

    def show(frame, extra=""):
        v = frame.copy()
        for k, m in enumerate([f"ACT eval  trial {trial_n + 1}  ep {ep}", msg, extra or lt(layout), "n new-layout  p run  q stop/quit | s ok f grasp-fail m place-fail x skip"]):
            cv2.putText(v, m, (8, 22 + 22 * k), 0, 0.5, (0, 255, 255), 1 if k == 3 else 2)
        cv2.imshow(tr.WIN, v); return cv2.waitKey(1) & 0xFF

    def run():
        a.move(dict(zip(ARM, tr.joints(start))), 3000)
        gripper(a, G_OPEN, wait=0.8); g_state = 'open'
        for _ in range(6): cam.read()     # 버퍼에 남은 이동 전 장면 버림 (수집 데이터도 첫 6프레임은 학습 제외)
        ok, f0 = cam.read(); (dx, dy), _ = cv2.phaseCorrelate(REF, cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY).astype(np.float32))
        print(f"[act] 카메라 위치 점검: 학습 데이터 대비 ({dx:+.1f}, {dy:+.1f}) px" + ("  [경고: 카메라가 움직였음]" if np.hypot(dx, dy) > 3 else ""), flush=True)
        for i in ARM: a.wr(i, A_ACC, 0, 4); a.wr(i, A_VEL, 0, 4)
        pol.reset(); buf = dict(ts=[], q=[], action=[], jpg=[], dt=[])
        q, _ = read(); last = q[:4].copy()
        t_end = time.time() + MAX_S
        home = tr.joints(start); released = False; at_home = 0   # 종료 조건: 쥐었다 놓은(close→open) 뒤 홈 근처에 0.5초 머물면 끝
        # (12-16 평가 1회차: 시연은 홈 복귀에서 끝나 '끝난 뒤' 장면을 학습한 적이 없음 → 정책이 홈에서 다시 A 쪽으로 출발함)
        while time.time() < t_end:
            ok, frame = cam.read(); q, cur = read()
            if not ok or q is None: hold_all(); return buf, "카메라/통신 실패"
            if np.any(np.abs(cur[:4]) > CUR_ABORT): hold_all(); return buf, f"전류 초과 {cur[:4]}"
            t0 = time.time(); act_ = pol.act(frame, q); dt = time.time() - t0
            j = np.clip(act_[:4], last - MAX_DQ, last + MAX_DQ)
            j = np.array([np.clip(j[k], *LIMITS[i]) for k, i in enumerate(ARM)])
            write_goals(j); last = j
            want = 'close' if act_[4] > G_MID else 'open'
            if want != g_state:
                if g_state == 'close' and want == 'open': released = True
                g_state = want; gripper(a, G_CLOSE if want == 'close' else G_OPEN, current=tr.GRIP_CUR, wait=0)
            at_home = at_home + 1 if released and np.abs(q[:4] - home).max() < 0.08 else 0
            buf['ts'].append(time.time()); buf['q'].append(q); buf['action'].append(np.r_[j, act_[4]]); buf['dt'].append(dt)
            buf['jpg'].append(cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
            if show(frame, f"RUN {len(buf['ts'])/FPS:4.1f}s  infer {dt*1000:.0f}ms  grip {g_state}") in (ord('q'), 27):
                hold_all(); return buf, "사용자 정지"
            if at_home >= FPS // 2: hold_all(); return buf, None
        hold_all(); return buf, "시간 초과(25s)"

    print(f"[act] 준비. 첫 배치 {lt(layout)}", flush=True)
    try:
        while True:
            ok, frame = cam.read()
            if not ok: break
            key = show(frame)
            if key in (ord('q'), 27): break
            elif key == ord('n') and pending is None: layout = new_layout(); msg = "new layout"
            elif key == ord('p') and pending is None:
                print(f"[act] 실행 {lt(layout)}", flush=True)
                buf, why = run(); pending = buf
                msg = ("stopped: " + why if why else "done") + " -> s/f/m/x"
                print(f"[act] 끝 ({why or '놓은 뒤 홈 복귀'}), {len(buf['ts'])} steps, infer mean {np.mean(buf['dt'])*1000 if buf['dt'] else 0:.0f}ms", flush=True)
            elif key in (ord('s'), ord('f'), ord('m')) and pending is not None:
                result = {ord('s'): 'success', ord('f'): 'grasp_fail', ord('m'): 'place_fail'}[key]
                fn = f"{OUT}/ep_{ep:04d}.npz"; b = pending
                np.savez(fn, ts=np.array(b['ts']), q=np.array(b['q']), action=np.array(b['action']), infer_s=np.array(b['dt']),
                         jpg=np.array(b['jpg'], dtype=object), meta=json.dumps(dict(model=args.model, layout_mm=layout, k=args.k, date=time.strftime('%F %T'))))
                new = not os.path.exists(TRIALS)
                with open(TRIALS, 'a') as fh:
                    if new: fh.write("trial,time,result,episode,layout_mm,model\n")
                    trial_n += 1; fh.write(f"{trial_n},{time.strftime('%H:%M:%S')},{result},{os.path.basename(fn)},\"{list(layout) if layout else 'free'}\",{os.path.basename(args.model)}\n")
                n_ok = sum(1 for l in open(TRIALS) if ',success,' in l)
                print(f"[act] 시도 {trial_n}: {result} (누적 {n_ok}/{trial_n})", flush=True)
                ep += 1; pending = None; layout = new_layout(); msg = f"saved {result} ({n_ok}/{trial_n})"
                hold_all(); a.move(dict(zip(ARM, tr.joints(start))), 3000)
            elif key == ord('x') and pending is not None:
                pending = None; msg = "discarded"; a.move(dict(zip(ARM, tr.joints(start))), 3000)
    finally:
        try: hold_all()
        except Exception: pass
        cam.release(); a.close(); cv2.destroyAllWindows(); print("[act] 종료 — 팔 토크 ON", flush=True)

if __name__ == '__main__':
    main()
