"""녹화(npz)의 카메라 영상을 H.264 mp4로 (맥 Keynote/PowerPoint 재생용). python3 make_videos.py"""
import os, csv, json, subprocess, numpy as np, cv2
D = os.path.expanduser('~/omx_jenga/data'); OUT = os.path.expanduser('~/omx_jenga/ppt_package/02_videos')
def write(npz, name, title, speed=1):
    z = np.load(npz, allow_pickle=True); n = len(z['jpg'])
    kf = list(z['kf']) if 'kf' in z.files else None
    g = z['action'][:, 4] if 'action' in z.files else None
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '640x480', '-r', str(30 * speed), '-i', '-',
                          '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', f'{OUT}/{name}.mp4'], stdin=subprocess.PIPE)
    for i in range(6, n):   # 첫 6프레임은 카메라 버퍼의 이전 장면
        f = cv2.imdecode(np.frombuffer(z['jpg'][i], np.uint8), 1)
        cv2.rectangle(f, (0, 0), (640, 50), (0, 0, 0), -1)
        cv2.putText(f, title, (8, 20), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        info = f"t={i/30:4.1f}s" + (f"  phase={kf[i]}" if kf else "") + (f"  gripper={'CLOSE' if g[i] > -0.3 else 'OPEN'}" if g is not None else "")
        cv2.putText(f, info, (8, 42), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait(); print(name, n, 'frames')
ev = list(csv.DictReader(open(f'{D}/trials_act_eval.csv')))
for r in (ev[1], ev[3]):   # 1회차는 종료 조건 추가 전이라 따로
    L = json.loads(r['layout_mm'])
    write(f"{D}/raw_act_eval/{r['episode']}", f"exp3b_ACT_success_trial{r['trial']}", f"ACT policy (exp3b) trial {r['trial']}: SUCCESS  layout A e{L[0]} i{L[1]} / B e{L[2]} i{L[3]} mm")
write(f"{D}/raw_act_eval/ep_0000.npz", "exp3b_ACT_trial1_restarts_after_home", "ACT trial 1 (before stop rule): returns home, then starts toward A again")
co = [r for r in csv.DictReader(open(f'{D}/trials_act.csv')) if r['result'] == 'success']
r = co[-1]; L = json.loads(r['layout_mm'])
write(f"{D}/raw_act/{r['episode']}", "exp3a_demo_collection_example", f"Demo collection (exp3a, computed path) layout A e{L[0]} i{L[1]} / B e{L[2]} i{L[3]} mm")
fl = [r for r in csv.DictReader(open(f'{D}/trials_act.csv')) if r['result'] == 'place_fail']
if fl: r = fl[-1]; L = json.loads(r['layout_mm']); write(f"{D}/raw_act/{r['episode']}", "exp3a_place_fail_example", f"Exp3a computed path: PLACE FAIL  layout A e{L[0]} i{L[1]} / B e{L[2]} i{L[3]} mm")
write(f"{D}/raw/ep_0005.npz", "exp1_wrist_camera_view", "Exp1 fixed-position replay, WRIST camera view (why wrist-only was hard for ACT)")
