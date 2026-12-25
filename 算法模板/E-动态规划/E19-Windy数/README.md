# E19 Windy数

[总目录](../../../readme.md) · [动态规划](../README.md)

[C++](../../../代码包/E/c%2B%2B/E19.cpp) · [Python](../../../代码包/E/py/E19.py)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P2657

**题目描述**

不含前导零且相邻两个数字之差至少为 $2$ 的正整数被称为 windy 数。windy 想知道，在 $A$ 和 $B$ 之间，包括 $A$ 和 $B$，总共有多少个 windy 数？

**输入格式**

输入只有一行两个整数，分别表示 $A$ 和 $B$。

**输出格式**

输出一行一个整数表示答案。

输入 #1

```
1 10
```

输出 #1

```
9
```

输入 #2

```
25 50
```

输出 #2

```
20
```

**说明/提示**

对于全部的测试点，保证 $1\le A\le B\le 2\times 10^9$。

## 算法解析：

Windy 数（相邻数字差 $\ge 2$）数位 DP：预处理 $f[i][j]$ 表示共 $i$ 位、最高位为 $j$ 的 Windy 数个数（$f[i][j]=\sum f[i-1][k]$，其中 $|j-k|\ge 2$）。求 $\le x$ 的个数时按位枚举，$last$ 记录上一位保证相邻差 $\ge 2$，同时处理前导零（位数不足的单独统计）。区间 $[l,r]$ 用 $f(r)-f(l-1)$。复杂度 $O(位数\times 10\times 10)$。

## Python代码实现

```python
a, b = map(int, input().split())
f = []
def init(digits):
    global f
    f = [[0] * 10 for _ in range(digits + 1)]
    for i in range(10):
        f[1][i] = 1
    for i in range(2, digits + 1):
        for j in range(10):
            for k in range(10):
                if abs(j - k) >= 2:
                    f[i][j] += f[i - 1][k]
def dp(x):
    if x <= 0:
        return 0
    xlis = []
    while x > 0:
        xlis.append(x % 10)
        x = x // 10
    m = len(xlis)
    res = 0
    last = -2
    for i in range(m - 1, -1, -1):
        new = xlis[i]
        if i == m - 1:
            for j in range(1, new):
                if abs(j - last) >= 2:
                    res += f[i + 1][j]
        else:
            for j in range(new):
                if abs(j - last) >= 2:
                    res += f[i + 1][j]
        if abs(new - last) < 2:
            break
        last = new
        if i == 0:
            res += 1
    for i in range(m - 1):
        for j in range(1, 10):
            res += f[i + 1][j]
    return res
init(len(str(b)))
print(dp(b) - dp(a - 1))
```

## C++代码实现

```cpp
#include <bits/stdc++.h>
using namespace std;

vector<vector<int>> f; //f[i][j]表示一共有i位，且最高位数字为j的Windy数的个数

void init(int digits){  //预处理Windy数的个数
  f.assign(digits + 1, vector<int>(10, 0));
  for(int i=0; i<=9; i++) f[1][i]=1;  //一位数
  for(int i=2; i<=digits; i++)        //阶段：枚举位数
    for(int j=0; j<=9; j++)     //状态：枚举第i位
      for(int k=0; k<=9; k++)   //决策：枚举第i-1位
        if(abs(k-j)>=2) f[i][j]+=f[i-1][k];
}
int dp(int x){
  if(x<=0) return 0;                //特判，x==0返回0
  vector<int> a(1, 0);
  int cnt = 0;
  while(x) a.push_back(x%10), ++cnt, x/=10;  //把每一位抠出来存入数组

  int res=0, last=-2;             //last表示上一位数字
  for(int i=cnt; i>=1; --i){      //从高位到低位枚举
    int now = a[i];               //now表示当前位数字
    for(int j=(i==cnt); j<now; ++j)     //最高位从1开始
      if(abs(j-last)>=2) res+=f[i][j];  //累加答案

    if(abs(now-last)<2) break;  //不满足定义，break
    last = now;                 //更新last
    if(i==1) res++;             //特判，走到a1的情况
  }

  for(int i=1; i<cnt; i++)      //答案小于cnt位的
    for(int j=1; j<=9; j++)
      res += f[i][j];
  return res;
}
int main(){
  int l,r;
  cin>>l>>r;
  init(to_string(r).size());
  cout<<dp(r)-dp(l-1);
  return 0;
}
```
