import sys

data = iter(map(int, sys.stdin.buffer.read().split()))
while True:
    try:
        n = next(data)
    except StopIteration:
        break
    L = next(data)
    s = [0] * (n + 1)
    f = [0] * (n + 1)
    q = [0] * (n + 1)
    for i in range(1, n + 1):
        s[i] = s[i - 1] + next(data) + 1

    def dy(i, j):
        return f[i] + s[i] * s[i] - f[j] - s[j] * s[j]

    def dx(i, j):
        return s[i] - s[j]

    h, t = 0, 1
    for i in range(1, n + 1):
        x = s[i] - L - 1
        while h + 1 < t and dy(q[h + 1], q[h]) <= 2 * x * dx(q[h + 1], q[h]):
            h += 1
        j = q[h]
        f[i] = f[j] + (x - s[j]) ** 2
        while h + 1 < t and dy(q[t - 1], q[t - 2]) * dx(i, q[t - 1]) >= dy(i, q[t - 1]) * dx(q[t - 1], q[t - 2]):
            t -= 1
        q[t] = i
        t += 1
    print(f[n])
