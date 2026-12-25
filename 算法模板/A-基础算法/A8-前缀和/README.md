# A8 前缀和

[总目录](../../../readme.md) · [基础算法](../README.md)

[C++](../../../代码包/A/c%2B%2B/A8.cpp) · [Python](../../../代码包/A/py/A8.py)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P8218

**题目描述**

给定 $n$ 个正整数组成的数列 $a_1, a_2, \cdots, a_n$ 和 $m$ 个区间 $[l_i,r_i]$，分别求这 $m$ 个区间的区间和。

对于所有测试数据，$n,m\le10^5,a_i\le 10^4$

**输入格式**

第一行，为一个正整数 $n$ 。

第二行，为 $n$ 个正整数 $a_1,a_2, \cdots ,a_n$

第三行，为一个正整数 $m$ 。

接下来 $m$ 行，每行为两个正整数 $l_i,r_i$ ，满足$1\le l_i\le r_i\le n$

**输出格式**

共 $m$ 行。

第 $i$ 行为第 $i$ 组答案的询问。

**输入输出样例**

输入 #1

```
4
4 3 2 1
2
1 4
2 3
```

输出 #1

```
10
5
```

对于 $100 \%$ 的数据：$1 \le n, m\le 10^5$，$1 \le a_i\le 10^4$

## 算法解析
把每项的和加起来，然后利用相减的方式得出和的值。适用于静态的区间求和，应用面非常广泛。
![img](images/A8-1.png)

时间复杂度$O(n+m)$

## Python代码实现

```python
n = int(input())
a = list(map(int, input().split()))
s = [0] * (n + 1)
for i in range(1, n + 1):
    s[i] = s[i - 1] + a[i - 1]
m = int(input())
for i in range(m):
    l, r = map(int, input().split())
    print(s[r] - s[l - 1])
```

## C++代码实现

```cpp
#include <vector>
#include <iostream>
#include <cstring>
#include <algorithm>
using namespace std;

int main(){
    int n,m;
    scanf("%d",&n);
    vector<int> a(n+1),s(n+1);
    for(int i=1;i<=n;i++){
      scanf("%d",&a[i]);
        s[i]=s[i-1]+a[i];
    }

    scanf("%d",&m);
    for(int i=1;i<=m;i++){
        int l,r; scanf("%d%d",&l,&r);
        printf("%d\n",s[r]-s[l-1]);
    }
}
```
