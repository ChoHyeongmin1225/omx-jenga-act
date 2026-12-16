"""OMX 평면 기구학 (공식 URDF 치수). 각도 부호: j2,j3,j4 양수 = 앞/아래로 숙임.
좌표: r = 베이스 축에서 수평 거리, z = 베이스(base_link) 기준 높이 [m]."""
import math
import numpy as np
Z2 = 0.077                 # base_link → joint2 높이 (0.012 + 0.0595 + 0.0055 근사)
A = (0.024, 0.128)         # joint2 → joint3 (앞, 위)
L3 = 0.124                 # joint3 → joint4
L4 = 0.126                 # joint4 → end_effector

def fk_wrist(j2, j3):
    """joint4 위치 (r, z)."""
    r3 = A[0] * math.cos(j2) + A[1] * math.sin(j2)
    z3 = Z2 + A[1] * math.cos(j2) - A[0] * math.sin(j2)
    return r3 + L3 * math.cos(j2 + j3), z3 - L3 * math.sin(j2 + j3)

def ik_wrist(r, z, pitch):
    """joint4를 (r,z)에 두고 그리퍼 pitch(아래로 +, rad)를 맞추는 (j2,j3,j4). 팔꿈치 위 해."""
    L2 = math.hypot(*A); d = math.atan2(A[0], A[1])     # 위팔 길이, 수직 대비 앞쪽 기울기
    x, y = r, z - Z2
    D = (x * x + y * y - L2 * L2 - L3 * L3) / (2 * L2 * L3)
    if abs(D) > 1: raise ValueError(f"unreachable r={r:.3f} z={z:.3f}")
    # 평면 2링크: 위팔 각 a(수평 기준 위로 +), 팔꿈치 각 b
    b = -math.acos(D)                                     # 팔꿈치가 위로 오는 해
    a = math.atan2(y, x) - math.atan2(L3 * math.sin(b), L2 + L3 * math.cos(b))
    j2 = (math.pi / 2 - a) - d                            # 위팔이 수직에서 앞으로 숙인 각 - 오프셋
    fore = -(a + b)                                       # 앞 팔 방향(아래로 +)
    j3 = fore - j2
    j4 = pitch - fore
    return j2, j3, j4

if __name__ == "__main__":
    for q in [(0, 0), (-1.0, 0.7), (0.3, 0.2), (-0.3, 0.3)]:
        r, z = fk_wrist(*q); j = ik_wrist(r, z, math.pi / 2)
        print(q, f"r={r:.3f} z={z:.3f}", "ik->", tuple(round(v, 3) for v in j))
