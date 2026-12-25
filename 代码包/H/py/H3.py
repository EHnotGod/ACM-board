import math

PI = math.pi
TAU = 2 * PI
EPS = 1e-12

def solve():
    n = int(input())
    c = [tuple(map(float, input().split())) for _ in range(n)]
    ans = 0.0

    def arc(x, y, R, l, r):
        return (R*R*(r-l)
                + R*x*(math.sin(r)-math.sin(l))
                + R*y*(math.cos(l)-math.cos(r))) / 2

    for i, (x, y, R) in enumerate(c):
        seg = []
        covered = False

        for j, (X, Y, r) in enumerate(c):
            if i == j:
                continue

            dx, dy = X-x, Y-y
            d = math.hypot(dx, dy)

            # 重合圆，只保留一个
            if d < EPS and abs(R-r) < EPS:
                if j < i:
                    covered = True
                    break
                continue

            # 当前圆被完全覆盖
            if d + R <= r + EPS:
                covered = True
                break

            # 相离，或另一个圆完全在当前圆内部
            if d >= R+r-EPS or d+r <= R+EPS:
                continue

            a = math.atan2(dy, dx)
            co = (R*R + d*d - r*r) / (2*R*d)
            b = math.acos(max(-1, min(1, co)))

            l = (a-b) % TAU
            rr = (a+b) % TAU

            if l <= rr:
                seg.append((l, rr))
            else:
                seg.append((l, TAU))
                seg.append((0, rr))

        if covered:
            continue

        seg.sort()
        now = 0.0

        for l, r in seg:
            if l > now:
                ans += arc(x, y, R, now, l)
            now = max(now, r)

        if now < TAU:
            ans += arc(x, y, R, now, TAU)

    print(f"{ans:.15f}")

T = int(input())
for _ in range(T):
    solve()
