"""실험 2(허용 오차) 집계와 그래프.
python3 analyze.py → summary.md, tolerance.png (이 폴더에)
조건은 data/tol_conditions.csv(시도 번호 범위 → 방향, 거리), 결과는 data/trials_tol.csv. 0mm는 실험 1(21/21).
"""
import csv, os, math
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

D = os.path.expanduser('~/omx_jenga/data'); OUT = os.path.dirname(os.path.abspath(__file__))
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family'] = 'Noto Sans CJK JP'

trials = {int(r['trial']): r['result'] for r in csv.DictReader(open(f'{D}/trials_tol.csv'))}
conds = []
for r in csv.DictReader(open(f'{D}/tol_conditions.csv')):
    if r['trials'] == '-': continue
    a, b = map(int, r['trials'].split('-'))
    res = [trials[t] for t in range(a, b + 1) if t in trials]
    conds.append(dict(dir=r['direction'], mm=float(r['offset_mm']), n=len(res), k=sum(x == 'success' for x in res),
                      grasp_fail=sum(x == 'grasp_fail' for x in res), place_fail=sum(x == 'place_fail' for x in res), note=r['note'], trials=r['trials']))

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

# 이론 참고값: 위 블록 무게중심이 아래 블록 윗면을 벗어나는 거리. B는 yaw +28deg, 얇은 축(1.3cm)이 팔 방향.
yaw = math.radians(28)
th = {'inward': min(6.5 / math.cos(yaw), 11.5 / math.sin(yaw)), 'toward_A': min(6.5 / math.sin(yaw), 11.5 / math.cos(yaw))}

base = dict(n=21, k=21)   # 실험 1
names = {'inward': '① 안쪽 (베이스 쪽)', 'toward_A': '② 가장자리 따라 A 쪽'}
colors = {'inward': '#2a6fdb', 'toward_A': '#e07b39'}
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
lines = ["# 실험 2: 허용 오차 (B를 옮기고 로봇은 원래 자리에 놓음)", "",
         "| 방향 | B 이동 | 시도 | 성공 | 성공률 | 95% CI (Wilson) | 놓기 실패 | 잡기 실패 | 비고 |", "|---|---|---|---|---|---|---|---|---|",
         f"| (공통) | 0 mm | 21 | 21 | 100% | {wilson(21,21)[0]*100:.0f}~100% | 0 | 0 | 실험 1 |"]
for dkey in ('inward', 'toward_A'):
    pts = [(0.0, base['k'], base['n'])] + [(c['mm'], c['k'], c['n']) for c in conds if c['dir'] == dkey]
    x = np.array([p[0] for p in pts]); y = np.array([p[1] / p[2] for p in pts])
    lo = np.array([wilson(p[1], p[2])[0] for p in pts]); hi = np.array([wilson(p[1], p[2])[1] for p in pts])
    off = -0.15 if dkey == 'inward' else 0.15
    ax.errorbar(x + off, y * 100, yerr=[np.clip(y - lo, 0, None) * 100, np.clip(hi - y, 0, None) * 100], marker='o', capsize=3, color=colors[dkey], label=names[dkey])
    for xi, (mm, k, n) in zip(x + off, pts):
        ax.annotate(f"{k}/{n}", (xi, k / n * 100), textcoords='offset points', xytext=(6, -12 if dkey == 'inward' else 6), fontsize=8, color=colors[dkey])
    ax.axvline(th[dkey], ls=':', color=colors[dkey], alpha=0.7)
    for c in conds:
        if c['dir'] == dkey:
            lines.append(f"| {names[dkey]} | {c['mm']:.0f} mm | {c['n']} | {c['k']} | {c['k']/c['n']*100:.0f}% | {wilson(c['k'],c['n'])[0]*100:.0f}~{wilson(c['k'],c['n'])[1]*100:.0f}% | {c['place_fail']} | {c['grasp_fail']} | 시도 {c['trials']}. {c['note']} |")
ax.set_xlabel('블록 B를 표시 자리에서 옮긴 거리 [mm]'); ax.set_ylabel('쌓기 성공률 [%]'); ax.set_ylim(-5, 110)
ax.set_title('개루프 재생의 위치 허용 오차 (점선: 무게중심 이론 한계)'); ax.legend(loc='lower left', fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f'{OUT}/tolerance.png')
lines += ["", f"이론 참고 (무게중심이 아래 블록 윗면을 벗어나는 거리, B가 yaw +28°이고 얇은 축 1.3 cm가 팔 방향이라고 가정): ① {th['inward']:.1f} mm, ② {th['toward_A']:.1f} mm.",
          "실제 실패는 이보다 일찍 일어날 수 있다(그리퍼가 놓을 때의 충격, GAP 3 mm 낙하, A 자체의 놓는 위치 오차).",
          "안쪽 3 mm는 측정하지 않았다(사용자 예상 100%, 측정 아님).",
          "② 10 mm 실패 관찰(사용자): A가 B 위에 올라가긴 하지만 B 끝쪽에 걸쳐 바로 떨어진다.",
          "가설(미확인): 0 mm에서도 A가 B 중심에서 몇 mm 치우쳐 놓이고 있다(가르친 B 자세의 손끝 = B 중심이라는 가정의 오차). 그러면 실제 어긋남 = B 이동 + 기존 치우침이 되어 이론값보다 일찍 실패한다. 0 mm 쌓은 결과를 위에서 찍어 치우침을 재면 확인 가능.",
          "분석 스크립트: analyze.py. 원자료 사본: trials_tol.csv, tol_conditions.csv. 녹화: ~/omx_jenga/data/raw_tol/"]
open(f'{OUT}/summary.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
