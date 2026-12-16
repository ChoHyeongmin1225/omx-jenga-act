"""실험 비교 그림: python3 compare.py → figures/fig_success_compare.png, figures/fig_training_curve.png"""
import os, csv
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import beta
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'); plt.rcParams['font.family'] = 'Noto Sans CJK JP'
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, 'figures')
ci = lambda k, n: (beta.ppf(0.025, k, n - k + 1) if k else 0, beta.ppf(0.975, k + 1, n - k) if k < n else 1)
E = [('실험 1\n고정 위치\n계산 경로 재생', 21, 21, '#8c8c8c'),
     ('실험 3a\n무작위 위치(0~20mm)\n계산 경로 재생', 50, 57, '#2a6fdb'),
     ('실험 3b\n무작위 위치(0~20mm)\nACT 정책 (카메라)', 20, 20, '#e07b39')]
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
for i, (name, k, n, c) in enumerate(E):
    lo, hi = ci(k, n); p = k / n
    ax.bar(i, p * 100, color=c, width=0.6); ax.errorbar(i, p * 100, yerr=[[max(0, p - lo) * 100], [max(0, hi - p) * 100]], color='black', capsize=6)
    ax.text(i, 4, f'{k}/{n}\n{p*100:.1f}%', ha='center', color='white', fontsize=13, weight='bold')
ax.set_xticks(range(len(E))); ax.set_xticklabels([e[0] for e in E], fontsize=10); ax.set_ylim(0, 105); ax.set_ylabel('쌓기 성공률 [%]')
ax.set_title('블록 쌓기 성공률 (오차 막대: 95% Clopper-Pearson 신뢰구간)'); ax.grid(axis='y', alpha=0.3)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_success_compare.png'); plt.close(fig)
rows = list(csv.DictReader(open(f'{H}/log.csv')))
s = np.array([int(r['step']) for r in rows]); l1 = np.array([float(r['l1']) for r in rows])
v = [(int(r['step']), float(r['val_l1'])) for r in rows if r['val_l1']]
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
k = 10; sm = np.convolve(l1, np.ones(k) / k, mode='valid')
ax.plot(s, l1, color='#2a6fdb', alpha=0.25, lw=1); ax.plot(s[k - 1:], sm, color='#2a6fdb', label='학습 L1 (이동평균)')
ax.plot([a for a, _ in v], [b for _, b in v], 'o-', color='#e07b39', ms=3, label='검증 L1 (5 에피소드)')
ax.set_xlabel('학습 스텝 (batch 8)'); ax.set_ylabel('L1 (정규화된 행동)'); ax.set_ylim(0, 0.3); ax.legend(); ax.grid(alpha=0.3)
ax.set_title('ACT 학습 곡선 (45개 시연, 30k 스텝, Jetson AGX Orin 77분)')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_training_curve.png'); plt.close(fig)
print('saved')
