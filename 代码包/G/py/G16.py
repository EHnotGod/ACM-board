# 按当前查询所需的最大 n 预处理阶乘和逆阶乘。
MOD = 10**9 + 7

def init(n):
    fac = [1] * (n + 1)
    inv = [1] * (n + 1)
    for i in range(1, n + 1):
        fac[i] = fac[i - 1] * i % MOD
    inv[n] = pow(fac[n], MOD - 2, MOD)
    for i in range(n, 0, -1):
        inv[i - 1] = inv[i] * i % MOD
    return fac, inv

def C(n, k, fac, inv):
    if k < 0 or k > n:
        return 0
    return fac[n] * inv[k] % MOD * inv[n - k] % MOD

# 多次查询时，先按所有查询的最大 n 调用一次 init。
n, k = 10, 3
fac, inv = init(n)
print(C(n, k, fac, inv))  # 输出 120
