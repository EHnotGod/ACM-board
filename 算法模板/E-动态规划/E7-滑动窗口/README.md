# E7 滑动窗口

[总目录](../../../readme.md) · [动态规划](../README.md)

[C++](../../../代码包/E/c%2B%2B/E7.cpp) · [Python](../../../代码包/E/py/E7.py)

### 题目情境

题目链接：https://www.luogu.com.cn/problem/P1886

**题目描述**

有一个长为 $n$ 的序列 $a$，以及一个大小为 $k$ 的窗口。现在这个窗口从左边开始向右滑动，每次滑动一个单位，求出每次滑动后窗口中的最小值和最大值。

例如，对于序列 $[1,3,-1,-3,5,3,6,7]$ 以及 $k = 3$，有如下过程：

$$
\def\arraystretch{1.2}
\begin{array}{|c|c|c|}\hline
\textsf{窗口位置} & \textsf{最小值} & \textsf{最大值} \\ \hline
\verb![1   3  -1] -3   5   3   6   7 ! & -1 & 3 \\ \hline
\verb! 1  [3  -1  -3]  5   3   6   7 ! & -3 & 3 \\ \hline
\verb! 1   3 [-1  -3   5]  3   6   7 ! & -3 & 5 \\ \hline
\verb! 1   3  -1 [-3   5   3]  6   7 ! & -3 & 5 \\ \hline
\verb! 1   3  -1  -3  [5   3   6]  7 ! & 3 & 6 \\ \hline
\verb! 1   3  -1  -3   5  [3   6   7]! & 3 & 7 \\ \hline
\end{array}
$$

**输入格式**

输入一共有两行，第一行有两个正整数 $n,k$；\
第二行有 $n$ 个整数，表示序列 $a$。

**输出格式**

输出共两行，第一行为每次窗口滑动的最小值；\
第二行为每次窗口滑动的最大值。

输入 #1

```
8 3
1 3 -1 -3 5 3 6 7
```

输出 #1

```
-1 -3 -3 -3 3 3
3 3 5 5 6 7
```

### 算法解析：

单调队列维护窗口内最值：用双端队列存下标，保证队列内元素对应值单调。每次新元素入队前，把队尾比它小（求最大值）/大（求最小值）的元素弹出；同时把滑出窗口的下标从队头弹出。队头即当前窗口最值。复杂度 $O(n)$。

### Python代码实现

```python
import sys
from collections import deque

input = sys.stdin.readline

n, k = map(int, input().split())
a = [0] * (n + 1)  # Using 1-based indexing to match the C++ code
a[1:] = list(map(int, input().split()))

# Maintain window minimum
q = deque()
for i in range(1, n + 1):
    while len(q) > 0 and a[q[-1]] >= a[i]:
        q.pop()
    q.append(i)
    while q[0] < i - k + 1:
        q.popleft()
    if i >= k:
        print(a[q[0]], end=' ')
print()

# Maintain window maximum
q = deque()
for i in range(1, n + 1):
    while len(q) > 0 and a[q[-1]] <= a[i]:
        q.pop()
    q.append(i)
    while q[0] < i - k + 1:
        q.popleft()
    if i >= k:
        print(a[q[0]], end=' ')
```

### C++代码实现

```cpp
#include <iostream>
#include <deque>
#include <vector>
using namespace std;


int main(){
  int n, k; scanf("%d%d", &n, &k);
  vector<int> a; a.assign(n + 1, 0);
  deque<int> q;
  for(int i=1; i<=n; i++) scanf("%d", &a[i]);

  // 维护窗口最小值
  q.clear();                              //清空队列
  for(int i=1; i<=n; i++){                //枚举序列
    while(!q.empty() && a[q.back()]>=a[i]) q.pop_back(); //队尾出队(队列不空且新元素更优)
    q.push_back(i);                       //队尾入队(存储下标 方便判断队头出队)
    while(q.front()<i-k+1) q.pop_front(); //队头出队(队头元素滑出窗口)
    if(i>=k) printf("%d ",a[q.front()]);  //使用最值
  }
  puts("");

  // 维护窗口最大值
  q.clear();
  for(int i=1; i<=n; i++){
    while(!q.empty() && a[q.back()]<=a[i]) q.pop_back();
    q.push_back(i);
    while(q.front()<i-k+1) q.pop_front();
    if(i>=k) printf("%d ",a[q.front()]);
  }
}
```
