f = []  # f[i][j] 表示一共有 i 位且最高位数字是 j 的不降数个数

def init(digits):   # 预处理不降数的个数
    global f
    f = [[0] * 10 for _ in range(digits + 1)]
    for j in range(10):
        f[1][j] = 1  # 一位数
    for i in range(2, digits + 1):        # 阶段：枚举位数
        for j in range(10):      # 状态：枚举最高位
            for k in range(j, 10):  # 决策：枚举次高位
                f[i][j] += f[i - 1][k]

def dp(n):
    if n < 0:
        return 0
    if not n:
        return 1   # 特判，n == 0 返回 1
    a = [0]
    cnt = 0
    while n:
        a.append(n % 10)
        n //= 10
        cnt += 1
    res, last = 0, 0   # last 表示上一位数字
    for i in range(cnt, 0, -1):  # 从高位到低位枚举
        now = a[i]               # now 表示当前位数字
        for j in range(last, now):   # 枚举当前位可填入的数字
            res += f[i][j]       # 累加答案
        if now < last:
            break                # 若小于上一位，则 break
        last = now               # 更新 last
        if i == 1:
            res += 1             # 特判，走到 a1 的情况
    return res

while True:
    try:
        l, r = map(int, input().split())
        init(len(str(r)))
        print(dp(r) - dp(l - 1))
    except EOFError:
        break
