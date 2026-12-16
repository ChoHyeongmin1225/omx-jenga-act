"""홈 자세로 이동: joint2~4 먼저, 그다음 joint1. 끝나면 토크 유지."""
import sys
from dxl_util import Arm, HOME
a = Arm()
try:
    print("now:", {i: a.pos(i) for i in HOME})
    for ids, ms in (([12, 13, 14], 4000), ([11], 6000)):
        res = a.move({i: HOME[i] for i in ids}, ms)
        for i, (e, pk) in res.items(): print(f"  ID{i}: err={e} tick ({e*360/4096:+.2f}deg) peak_current={pk}")
    print("done, holding home")
except Exception as ex:
    print("ABORT:", ex); sys.exit(1)
finally:
    a.close()
