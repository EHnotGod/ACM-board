# E17 区间DP-环形石子

[总目录](../../../readme.md) · [动态规划](../README.md)

[C++](../../../代码包/E/c%2B%2B/E17.cpp)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P1880

**题目描述**

在一个圆形操场的四周摆放 $N$ 堆石子，现要将石子有次序地合并成一堆，规定每次只能选相邻的 $2$ 堆合并成新的一堆，并将新的一堆的石子数，记为该次合并的得分。

试设计出一个算法，计算出将 $N$ 堆石子合并成 $1$ 堆的最小得分和最大得分。

**输入格式**

数据的第 $1$ 行是正整数 $N$，表示有 $N$ 堆石子。

第 $2$ 行有 $N$ 个整数，第 $i$ 个整数 $a_i$ 表示第 $i$ 堆石子的个数。

**输出格式**

输出共 $2$ 行，第 $1$ 行为最小得分，第 $2$ 行为最大得分。

输入 #1

```
4
4 5 9 4
```

输出 #1

```
43
54
```

$1\leq N\leq 100$，$0\leq a_i\leq 20$。

## 算法解析：

环形石子合并：把环复制成 2 倍长度（$a[i+n]=a[i]$）破环成链。$f[i][j]$ / $g[i][j]$ 表示把 $i..j$ 合并成一堆的最小 / 最大得分，枚举分割点 $k$：$f[i][j]=\min(f[i][k]+f[k+1][j]+s[j]-s[i-1])$。答案取长度为 $n$ 的所有区间的最值。复杂度 $O(n^3)$。

## C++代码实现

```cpp
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

int n;

int main(){
  scanf("%d",&n);
  vector<int> a,s;
  vector<vector<int>> f,g;
  a.assign(2 * n + 1, 0);
  s.assign(2 * n + 1, 0);
  f.assign(2 * n + 1, vector<int>(2 * n + 1, 0x3f3f3f3f)); //最小得分
  g.assign(2 * n + 1, vector<int>(2 * n + 1, -0x3f3f3f3f)); //最大得分
  for(int i=1; i<=n; i++)scanf("%d",&a[i]), a[i+n]=a[i];
  for(int i=1; i<=2*n; i++)s[i]=s[i-1]+a[i], g[i][i]=0, f[i][i]=0;

  int minv=1e9, maxv=-1e9;
  for(int len=2; len<=n; len++){            //区间长度
    for(int i=1,j; (j=i+len-1)<=2*n; i++){  //区间起点
      for(int k=i; k<j; k++){               //区间分割点
        f[i][j]=min(f[i][j],f[i][k]+f[k+1][j]+s[j]-s[i-1]);
        g[i][j]=max(g[i][j],g[i][k]+g[k+1][j]+s[j]-s[i-1]);
      }
    }
  }
  for(int i=1; i<=n; i++){
    minv=min(minv,f[i][i+n-1]);
    maxv=max(maxv,g[i][i+n-1]);
  }
  printf("%d\n%d\n",minv,maxv);
}
```
