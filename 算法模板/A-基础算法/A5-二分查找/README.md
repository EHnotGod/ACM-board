# A5 二分查找

[总目录](../../../readme.md) · [基础算法](../README.md)

[C++](../../../代码包/A/c%2B%2B/A5.cpp) · [Python](../../../代码包/A/py/A5.py)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P2249

**题目描述**

输入 $n$ 个不超过 $10^9$ 的单调不减的（就是后面的数字不小于前面的数字）非负整数 $a_1,a_2,\dots,a_{n}$，然后进行 $m$ 次询问。对于每次询问，给出一个整数 $q$，要求输出这个数字在序列中第一次出现的编号，如果没有找到的话输出 $-1$ 。

**输入格式**

第一行 $2$ 个整数 $n$ 和 $m$，表示数字个数和询问次数。

第二行 $n$ 个整数，表示这些待查询的数字。

第三行 $m$ 个整数，表示询问这些数字的编号，从 $1$ 开始编号。

**输出格式**

输出一行，$m$ 个整数，以空格隔开，表示答案。

**输入输出样例**

输入 #1

```
11 3
1 3 3 3 5 7 9 11 13 15 15
1 3 6
```

输出 #1

```
1 2 -1
```

数据保证，$1 \leq n \leq 10^6$，$0 \leq a_i,q \leq 10^9$，$1 \leq m \leq 10^5$

## 算法解析

二分的原理为，利用单调性快速地缩小可行域

1. 指针的跳跃次数 $\log n$
2. $l+1=r$ 时结束
3. 可行区的指针最后一定指向答案
4. 开区间可以正确处理边界

时间复杂度：$O(n\log max(a_i))$
## Python代码实现

```python
import bisect
n, m = map(int, input().split())
lis = list(map(int, input().split()))
q_lis = list(map(int, input().split()))
for i in range(m):
    q = q_lis[i]
    id = bisect.bisect_left(lis, q)
    if id >= n or lis[id] != q:
        print(-1, end=" ")
    else:
        print(id + 1, end=" ")
```

## C++代码实现

```cpp
#include <vector>
// 我喜欢的板子
#include<cstdio>
using namespace std;
int n,m,q;
vector<int> a;

int find(int q){
    int l=0,r=n+1;//开区间
    while(l+1<r){ //l+1=r时结束
        int mid=l+r>>1;
        if(a[mid]>=q) r=mid; //最小化
        else l=mid;
    }
    return r<=n && a[r]==q ? r : -1;
}
int main(){
    scanf("%d %d",&n,&m);
    a.assign(n+1,0);
    for(int i=1;i<=n;i++)scanf("%d",&a[i]);
    for(int i=1;i<=m;i++)
        scanf("%d",&q), printf("%d ",find(q));
    return 0;
}
```
