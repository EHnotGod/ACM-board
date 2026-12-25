import sys


def sos_dp(a, n):
    f = a.copy()
    for i in range(n):
        bit = 1 << i
        for mask in range(1 << n):
            if mask & bit:
                f[mask] += f[mask ^ bit]
    return f


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    n = data[0]
    a = data[1:]
    f = sos_dp(a, n)
    print(*f)


if __name__ == "__main__":
    main()
