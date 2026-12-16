"""OMX dynamixel_sdk 직접 제어 유틸 (ROS 미사용 단계용). Drive Mode 4: 시간 기반 프로파일."""
import math, time
from dynamixel_sdk import PortHandler, PacketHandler

ARM = [11, 12, 13, 14]
HOME = {11: 0.0, 12: -1.0, 13: 0.7, 14: 0.3}
A_DRIVE, A_TORQUE, A_HWERR, A_ACC, A_VEL, A_GOAL, A_CUR, A_POS = 10, 64, 70, 108, 112, 116, 126, 132
A_D, A_I, A_P = 80, 82, 84   # Position D/I/P gain (RAM)
GAINS = (100, 100, 800)      # 공식 open_manipulator_x ros2_control xacro 값 (D, I, P)
CUR_ABORT = 450          # 단위 2.69mA → 약 1.2A. 정상 이동은 이보다 훨씬 낮아야 함
# 공식 URDF 한계(j1 ±pi, j2 ±1.5, j3 -1.5~1.4, j4 -1.7~1.97) 기준. 단, 전원이 꺼졌을 때 팔이 내려앉는
# 휴식 자세(j2≈-2.03, j3≈+1.53)로 가야 해서 j2 하한과 j3 상한은 넓혀 둠.
# 2026-12-16 joint4 혼을 다시 끼움(Homing Offset 0). 이제 j4 전 범위가 엔코더 경계(0/4095) 안쪽에 있음.
# j1 ±0.6: 베이스가 판 모서리, yaw 0 = 판 대각선. 판 범위 약 ±45deg. 표시 A=-27deg, B=+27deg (12-16). yaw -0.8은 판 밖이었음
# j4 상한 1.75: 1.85~1.9 넘게 꺾으면 전류 450↑로 막힘(12-15, 12-16 각각 재현). 웹캠 몸체가 앞 팔에 닿는 것으로 추정(미확인)
LIMITS = {11: (-0.6, 0.6), 12: (-2.1, 1.5), 13: (-1.5, 1.55), 14: (-1.7, 1.75)}
MAX_STEP = 2.5           # 한 번 이동에서 현재 값과 목표의 차이가 이보다 크면 거부 (rad) — 반대로 도는 사고 방지
TOL = 25                 # 도착 판정 오차 (tick, 약 2.2deg). 중력 처짐 최대 ~20 tick 관측

def rad2pos(r): return int(round(2048 + r * 4096 / (2 * math.pi)))
def pos2rad(p): return (p - 2048) * 2 * math.pi / 4096
def _s(v, b): return v - (1 << b) if v >= 1 << (b - 1) else v

class Arm:
    def __init__(self, port='/dev/ttyUSB0'):
        self.p = PortHandler(port); assert self.p.openPort(); self.p.setBaudRate(1000000)
        self.h = PacketHandler(2.0)
        for i in ARM:
            for a, g in zip((A_D, A_I, A_P), GAINS):
                r, e = self.h.write2ByteTxRx(self.p, i, a, g)
    def close(self): self.p.closePort()
    def rd(self, i, a, n):
        v, r, e = {1: self.h.read1ByteTxRx, 2: self.h.read2ByteTxRx, 4: self.h.read4ByteTxRx}[n](self.p, i, a)
        if r != 0: raise RuntimeError(f"ID{i} read {a}: {self.h.getTxRxResult(r)}")
        return _s(v, n * 8)
    def wr(self, i, a, v, n):
        r, e = {1: self.h.write1ByteTxRx, 4: self.h.write4ByteTxRx}[n](self.p, i, a, v)
        if r != 0 or e != 0: raise RuntimeError(f"ID{i} write {a}={v}: r={r} e={e}")
    def pos(self, i): return self.rd(i, A_POS, 4)
    def hold_here(self, ids):
        for i in ids:
            try: self.wr(i, A_GOAL, self.pos(i), 4)
            except Exception: pass
    def move(self, goals_rad, ms):
        """goals_rad: {id: rad}. 실패 시 현재 위치에 멈추고 RuntimeError."""
        ids = list(goals_rad)
        for i, r in goals_rad.items():
            lo, hi = LIMITS[i]
            if not lo <= r <= hi: raise ValueError(f"ID{i} goal {r:.2f} outside {LIMITS[i]}")
            cur = pos2rad(self.pos(i))
            if abs(cur - r) > MAX_STEP: raise ValueError(f"ID{i} jump {cur:.2f}->{r:.2f} > {MAX_STEP} rad, refused")
        goal = {i: rad2pos(r) for i, r in goals_rad.items()}
        for i in ids:
            assert self.rd(i, A_DRIVE, 1) & 4, f"ID{i} not time-based profile"
            self.wr(i, A_ACC, ms // 4, 4); self.wr(i, A_VEL, ms, 4)
            if not self.rd(i, A_TORQUE, 1): self.wr(i, A_TORQUE, 1, 1)
        for i in ids: self.wr(i, A_GOAL, goal[i], 4)
        t0, peak = time.time(), {i: 0 for i in ids}
        while True:
            time.sleep(0.05); t = time.time() - t0
            for i in ids:
                he = self.rd(i, A_HWERR, 1); c = abs(self.rd(i, A_CUR, 2)); peak[i] = max(peak[i], c)
                if he or c > CUR_ABORT:
                    self.hold_here(ids)
                    if not he:   # 막힌 방향에서 40tick(3.5°) 물러나 계속 미는 것을 막음 (그 자리 유지만 하면 과부하가 났음)
                        p_ = self.pos(i); self.wr(i, A_GOAL, p_ - 40 * (1 if goal[i] > p_ else -1), 4)
                    raise RuntimeError(f"ID{i} abort: hwerr={he} current={c} at t={t:.1f}s pos={self.pos(i)}")
            err = {i: self.pos(i) - goal[i] for i in ids}
            if t > ms / 1000 and all(abs(e) <= TOL for e in err.values()): break
            if t > ms / 1000 + 3:
                self.hold_here(ids)
                raise RuntimeError(f"timeout, err={err}")
        return {i: (self.pos(i) - goal[i], peak[i]) for i in ids}

# ---- 그리퍼 (ID15, mode 5 전류 기반 위치 제어) ----
G_OPEN, G_CLOSE = 1058, 2648      # 공식 xacro: revolute -1.52(열림) ~ +0.92(닫힘) rad
A_GCUR = 102                      # Goal Current
def gripper(arm, pos, current=250, vel=150, wait=1.5):
    """pos까지 움직이거나, 물체에 막히면 current 한도로 쥔 채 멈춘다. (최종 위치, 전류) 반환."""
    h, p = arm.h, arm.p
    if not arm.rd(15, A_TORQUE, 1):
        arm.wr(15, A_GCUR, 0, 4) if False else h.write2ByteTxRx(p, 15, A_GCUR, current)
        arm.wr(15, A_VEL, vel, 4); arm.wr(15, A_TORQUE, 1, 1)
    h.write2ByteTxRx(p, 15, A_GCUR, current); arm.wr(15, A_VEL, vel, 4)
    arm.wr(15, A_GOAL, int(pos), 4); time.sleep(wait)
    return arm.pos(15), arm.rd(15, A_CUR, 2)
