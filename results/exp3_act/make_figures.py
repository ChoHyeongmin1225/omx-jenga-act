"""실험 3(ACT) 데이터 수집 설명용 그림. python3 make_figures.py → figures/*.png
1) fig_camera_sequence.png : 한 에피소드의 카메라 화면 (시작 / 집기 / 운반 / 놓기 / 복귀)
2) fig_layout_axes.png     : 고정 카메라 화면 위에 블록 A·B, edge·in 방향 표시
3) fig_layout_examples.png : 여러 에피소드 시작 화면과 그때의 무작위 배치
"""
import os, glob, json, csv
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'); plt.rcParams['font.family'] = 'Noto Sans CJK JP'
D = os.path.expanduser('~/omx_jenga/data'); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures'); os.makedirs(OUT, exist_ok=True)
SKIP = 6   # 에피소드 첫 몇 프레임은 카메라 버퍼에 남은 이전 장면이라 건너뜀
res = {r['episode']: r for r in csv.DictReader(open(f'{D}/trials_act.csv'))}
eps = [f for f in sorted(glob.glob(f'{D}/raw_act/ep_*.npz')) if res.get(os.path.basename(f), {}).get('result') == 'success' and os.path.basename(f) != 'ep_0000.npz']
rgb = lambda b: cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2RGB)

# 1) 시퀀스
z = np.load(eps[-1], allow_pickle=True); kf = list(z['kf']); meta = json.loads(str(z['meta']))
idx = lambda name, off=0: min(len(kf) - 1, max(i for i, k in enumerate(kf) if k == name) + off)
shots = [('시작 (홈)', SKIP), ('A 집기', idx('pick')), ('들어서 옮기기', idx('above_b') - 15), ('B 위에 놓기', idx('place')), ('복귀', len(kf) - 1)]
fig, ax = plt.subplots(1, 5, figsize=(16, 2.9), dpi=150)
for a_, (t, i) in zip(ax, shots):
    a_.imshow(rgb(z['jpg'][i])); a_.set_title(f'{t}  ({i / 30:.1f}s)', fontsize=11); a_.axis('off')
L = meta['layout_mm']
fig.suptitle(f'고정 위쪽 카메라 화면 (640×480, 30fps) — {os.path.basename(eps[-1])}, 배치 A: edge+{L[0]} in+{L[1]} / B: edge+{L[2]} in+{L[3]} mm', fontsize=12)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_camera_sequence.png'); plt.close(fig)

# 2) 축 설명 (블록 위치는 화면에서 직접 읽은 값, 화살표 길이는 보기 좋게 과장)
im = rgb(np.load(eps[0], allow_pickle=True)['jpg'][SKIP])
A, B = (495, 145), (175, 140)   # 카메라 화면에서는 A가 오른쪽, B가 왼쪽 (ep_0002 영상으로 확인: 오른쪽 블록을 집어 왼쪽에 쌓음)
fig, a_ = plt.subplots(figsize=(7.5, 5.8), dpi=150); a_.imshow(im); a_.axis('off')
for (x, y), name, sgn, col in ((A, 'A (집을 블록)', -1, '#ffd400'), (B, 'B (받침 블록)', +1, '#00e5ff')):
    a_.add_patch(plt.Circle((x, y), 34, fill=False, ec=col, lw=2.5))
    a_.text(x, y - 48, name, color=col, ha='center', fontsize=12, weight='bold', bbox=dict(fc='black', alpha=0.55, ec='none'))
    a_.annotate('', (x + sgn * 95, y), (x + sgn * 38, y), arrowprops=dict(arrowstyle='-|>', color=col, lw=3))
    a_.text(x + sgn * 100, y - 6, 'edge', color=col, ha='left' if sgn > 0 else 'right', fontsize=12, weight='bold', bbox=dict(fc='black', alpha=0.55, ec='none'))
    a_.annotate('', (x, y + 100), (x, y + 38), arrowprops=dict(arrowstyle='-|>', color=col, lw=3))
    a_.text(x + 6, y + 112, 'in', color=col, fontsize=12, weight='bold', bbox=dict(fc='black', alpha=0.55, ec='none'))
a_.set_title('무작위 배치 좌표: 테이프(ㄱ자) 기준 블록 이동량 [mm]\nedge = 가장자리를 따라 상대 블록 쪽, in = 판 안쪽(로봇 쪽). 각 0~20 mm, 5 mm 단위', fontsize=11)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_layout_axes.png'); plt.close(fig)

# 3) 배치 예시
pick = eps[-6:] if len(eps) >= 6 else eps
fig, ax = plt.subplots(1, len(pick), figsize=(3.3 * len(pick), 3.0), dpi=150); ax = np.atleast_1d(ax)
for a_, f in zip(ax, pick):
    zz = np.load(f, allow_pickle=True); L = json.loads(str(zz['meta']))['layout_mm']
    a_.imshow(rgb(zz['jpg'][SKIP])[60:260]); a_.axis('off')
    a_.set_title(f'A: e{L[0]} i{L[1]}  B: e{L[2]} i{L[3]}', fontsize=10)
fig.suptitle('에피소드마다 다른 무작위 배치 (시작 화면 위쪽 확대, 단위 mm)', fontsize=12); fig.tight_layout(); fig.savefig(f'{OUT}/fig_layout_examples.png'); plt.close(fig)
print('saved', sorted(os.listdir(OUT)), 'episodes used', len(eps))
