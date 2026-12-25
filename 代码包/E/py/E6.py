n, m = map(int, input().split())

v = [0]
w = [0]
f = [0] * (m + 1)

cnt = 0
for _ in range(n):
    b, a, s = map(int, input().split())
    j = 1
    while j <= s:
        cnt += 1
        v.append(j * a)
        w.append(j * b)
        s -= j
        j <<= 1
    if s > 0:
        cnt += 1
        v.append(s * a)
        w.append(s * b)

for i in range(1, cnt + 1):
    for j in range(m, v[i] - 1, -1):
        f[j] = max(f[j], f[j - v[i]] + w[i])

print(f[m])
