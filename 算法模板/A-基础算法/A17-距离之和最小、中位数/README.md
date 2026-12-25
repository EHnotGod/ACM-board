# A17 距离之和最小、中位数

[总目录](../../../readme.md) · [基础算法](../README.md)

[C++](../../../代码包/A/c%2B%2B/A17.cpp) · [Python](../../../代码包/A/py/A17.py)

## 题目情境

题目链接：https://codeforces.com/problemset/problem/1486/B

![image-20250416092236944](images/A17-1.png)

## 算法解析

中位数性质：使各点距离和最小的点恰是中位数。

因为求的是曼哈顿距离，我们可以把x和y分开看，然后分别找到各自的x和y即为所求点。

本题的本质是贪心。

## Python代码实现

```python
t = int(input())
for _ in range(t):
    n = int(input())
    a = [0] * n
    b = [0] * n
    for i in range(n):
        a[i], b[i] = map(int, input().split())
    a.sort()
    b.sort()
    x = a[n // 2] - a[(n - 1) // 2] + 1
    y = b[n // 2] - b[(n - 1) // 2] + 1
    print(x * y)
```

## C++代码实现

```cpp
#include <vector>
#include <iostream>
#include <cstring>
#include <algorithm>
using namespace std;

int main(){
  int t; cin>>t;
  while(t--){
    int n; cin>>n;
    vector<int> a(n),b(n);
    for(int i=0; i<n; i++) cin>>a[i]>>b[i];
    sort(a.begin(),a.end()); sort(b.begin(),b.end());

    int x=a[n/2]-a[(n-1)/2]+1;
    int y=b[n/2]-b[(n-1)/2]+1;
    cout<<1LL*x*y<<'\n';
  }
  return 0;
}
```
