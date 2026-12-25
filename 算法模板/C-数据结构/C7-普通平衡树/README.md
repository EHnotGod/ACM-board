# C7 普通平衡树

[总目录](../../../readme.md) · [数据结构](../README.md)

[C++ 平衡树](../../../代码包/C/c%2B%2B/C7-balanced-tree.cpp) · [C++ PBDS](../../../代码包/C/c%2B%2B/C7-pbds.cpp) · [C++ FHQ Treap](../../../代码包/C/c%2B%2B/C7-fhq-treap.cpp) · [Python](../../../代码包/C/py/C7.py)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P3369

**题目描述**

您需要动态地维护一个可重集合 $M$，并且提供以下操作：

1. 向 $M$ 中插入一个数 $x$。
2. 从 $M$ 中删除一个数 $x$（若有多个相同的数，应只删除一个）。
3. 查询 $M$ 中有多少个数比 $x$ 小，并且将得到的答案加一。
4. 查询如果将 $M$ 从小到大排列后，排名位于第 $x$ 位的数。
5. 查询 $M$ 中 $x$ 的前驱（前驱定义为小于 $x$，且最大的数）。
6. 查询 $M$ 中 $x$ 的后继（后继定义为大于 $x$，且最小的数）。

对于操作 3,5,6，**不保证**当前可重集中存在数 $x$。

**输入格式**

第一行为 $n$，表示操作的个数,下面 $n$ 行每行有两个数 $\text{opt}$ 和 $x$，$\text{opt}$ 表示操作的序号（$1 \leq \text{opt} \leq 6$）

**输出格式**

对于操作 $3,4,5,6$ 每行输出一个数，表示对应答案。

输入 #1

```
10
1 106465
4 1
1 317721
1 460929
1 644985
1 84185
1 89851
6 81968
1 492737
5 493598
```

输出 #1

```
106465
84185
492737
```

【数据范围】
对于 $100\%$ 的数据，$1\le n \le 10^5$，$|x| \le 10^7$

## 算法解析

过难，略

## Python代码实现

```python
import sys

class Node:
    def __init__(self):
        self.ch = [0, 0]  # 左右孩子
        self.fa = 0  # 父节点
        self.v = 0  # 节点值
        self.cnt = 0  # 值出现次数
        self.siz = 0  # 子树大小

    def init(self, p, v1):
        self.fa = p
        self.v = v1
        self.cnt = self.siz = 1


def ls(x):
    return tr[x].ch[0]


def rs(x):
    return tr[x].ch[1]


def pushup(x):
    tr[x].siz = tr[ls(x)].siz + tr[rs(x)].siz + tr[x].cnt


def rotate(x):
    y = tr[x].fa
    z = tr[y].fa
    k = 1 if tr[y].ch[1] == x else 0
    tr[z].ch[1 if tr[z].ch[1] == y else 0] = x
    tr[x].fa = z
    tr[y].ch[k] = tr[x].ch[k ^ 1]
    tr[tr[x].ch[k ^ 1]].fa = y
    tr[x].ch[k ^ 1] = y
    tr[y].fa = x
    pushup(y)
    pushup(x)


def splay(x, k):
    while tr[x].fa != k:
        y = tr[x].fa
        z = tr[y].fa
        if z != k:
            if (ls(y) == x) ^ (ls(z) == y):
                rotate(x)
            else:
                rotate(y)
        rotate(x)
    if k == 0:
        global root
        root = x


def insert(v):
    global root, tot
    x = root
    p = 0
    while x != 0 and tr[x].v != v:
        p = x
        x = tr[x].ch[1 if v > tr[x].v else 0]
    if x != 0:
        tr[x].cnt += 1
    else:
        tot += 1
        x = tot
        tr[p].ch[1 if v > tr[p].v else 0] = x
        tr[x].init(p, v)
    splay(x, 0)


def find(v):
    global root
    x = root
    while tr[x].ch[1 if v > tr[x].v else 0] != 0 and v != tr[x].v:
        x = tr[x].ch[1 if v > tr[x].v else 0]
    splay(x, 0)


def getpre(v):
    global root
    find(v)
    x = root
    if tr[x].v < v:
        return x
    x = ls(x)
    while rs(x) != 0:
        x = rs(x)
    splay(x, 0)
    return x


def getsuc(v):
    global root
    find(v)
    x = root
    if tr[x].v > v:
        return x
    x = rs(x)
    while ls(x) != 0:
        x = ls(x)
    splay(x, 0)
    return x


def del_(v):
    pre = getpre(v)
    suc = getsuc(v)
    splay(pre, 0)
    splay(suc, pre)
    del_node = tr[suc].ch[0]
    if tr[del_node].cnt > 1:
        tr[del_node].cnt -= 1
        splay(del_node, 0)
    else:
        tr[suc].ch[0] = 0
        splay(suc, 0)


def getrank(v):
    insert(v)
    res = tr[ls(root)].siz
    del_(v)
    return res


def getval(k):
    global root
    x = root
    while True:
        if k <= tr[ls(x)].siz:
            x = ls(x)
        elif k <= tr[ls(x)].siz + tr[x].cnt:
            break
        else:
            k -= tr[ls(x)].siz + tr[x].cnt
            x = rs(x)
    splay(x, 0)
    return tr[x].v


n = int(sys.stdin.readline())
INF = (1 << 30) + 1
tr = [Node() for _ in range(n + 3)]
root = 0
tot = 0


insert(-INF)
insert(INF)
for _ in range(n):
    op, x = map(int, sys.stdin.readline().split())
    if op == 1:
        insert(x)
    elif op == 2:
        del_(x)
    elif op == 3:
        print(getrank(x))
    elif op == 4:
        print(getval(x + 1))
    elif op == 5:
        print(tr[getpre(x)].v)
    else:
        print(tr[getsuc(x)].v)
```

## C++代码实现

```cpp
#include <iostream>
#include <array>
#include <vector>
using namespace std;

#define ls(x) tr[x].ch[0]
#define rs(x) tr[x].ch[1]
struct Splay{
  static constexpr int INF=(1<<30)+1;
  struct node{
    array<int, 2> ch; //儿
    int fa; //父
    int v;  //点权
    int cnt; //点权次数
    int siz; //子树大小
    void init(int p,int v1){
      fa=p, v=v1;
      cnt=siz=1;
    }
  };
  vector<node> tr;
  int root=0,tot=0; //根,节点个数

  Splay(int n):tr(n + 3){
    insert(-INF);insert(INF); //哨兵
  }
  int predecessor(int v){ return tr[getpre(v)].v; }
  int successor(int v){ return tr[getsuc(v)].v; }

  void pushup(int x){ //上传
    tr[x].siz=tr[ls(x)].siz+tr[rs(x)].siz+tr[x].cnt;
  }
  void rotate(int x){ //旋转
    int y=tr[x].fa, z=tr[y].fa, k=tr[y].ch[1]==x; //y的右儿是x
    tr[z].ch[tr[z].ch[1]==y]=x, tr[x].fa=z; //z的儿是x,x的父是z
    tr[y].ch[k]=tr[x].ch[k^1], tr[tr[x].ch[k^1]].fa=y; //y的儿是x的异儿,x的异儿的父是y
    tr[x].ch[k^1]=y, tr[y].fa=x; //x的异儿是y,y的父是x
    pushup(y), pushup(x); //自底向上push
  }
  void splay(int x, int k){ //伸展
    while(tr[x].fa!=k){ //折线转xx,直线转yx
      int y=tr[x].fa, z=tr[y].fa;
      if(z!=k) (ls(y)==x)^(ls(z)==y)?rotate(x):rotate(y);
      rotate(x);
    }
    if(!k) root=x; //k=0时,x转到根
  }
  void insert(int v){ //插入
    int x=root, p=0;
    //x走到空节点或走到目标点结束
    while(x&&tr[x].v!=v) p=x,x=tr[x].ch[v>tr[x].v];
    if(x) tr[x].cnt++; //目标点情况
    else{ //空节点情况
      x=++tot;
      tr[p].ch[v>tr[p].v]=x;
      tr[x].init(p,v);
    }
    splay(x, 0);
  }
  void find(int v){ //找到v并转到根
    int x=root;
    while(tr[x].ch[v>tr[x].v]&&v!=tr[x].v)
      x=tr[x].ch[v>tr[x].v];
    splay(x, 0);
  }
  int getpre(int v){ //前驱
    find(v);
    int x=root;
    if(tr[x].v<v) return x;
    x=ls(x);
    while(rs(x)) x=rs(x);
    splay(x, 0);
    return x;
  }
  int getsuc(int v){ //后继
    find(v);
    int x=root;
    if(tr[x].v>v) return x;
    x=rs(x);
    while(ls(x)) x=ls(x);
    splay(x, 0);
    return x;
  }
  void del(int v){ //删除
    int pre=getpre(v);
    int suc=getsuc(v);
    splay(pre,0), splay(suc,pre);
    int del=tr[suc].ch[0];
    if(tr[del].cnt>1)
      tr[del].cnt--, splay(del,0);
    else
      tr[suc].ch[0]=0, splay(suc,0);
  }
  int getrank(int v){ //排名
    insert(v);
    int res=tr[tr[root].ch[0]].siz;
    del(v);
    return res;
  }
  int getval(int k){ //数值
    int x=root;
    while(true){
      if(k<=tr[ls(x)].siz) x=ls(x);
      else if(k<=tr[ls(x)].siz+tr[x].cnt) break;
      else k-=tr[ls(x)].siz+tr[x].cnt, x=rs(x);
    }
    splay(x, 0);
    return tr[x].v;
  }
};
int main(){
  int n,op,x; scanf("%d", &n);
  Splay tree(n);
  while(n--){
    scanf("%d%d", &op, &x);
    if(op==1) tree.insert(x);
    else if(op==2) tree.del(x);
    else if(op==3) printf("%d\n",tree.getrank(x));
    else if(op==4) printf("%d\n",tree.getval(x+1));
    else if(op==5) printf("%d\n",tree.predecessor(x));
    else printf("%d\n",tree.successor(x));
  }
}
```

更好的写法：

```cpp
#include <bits/stdc++.h>
#include <ext/pb_ds/assoc_container.hpp>
#include <ext/pb_ds/tree_policy.hpp>
using namespace std;
using namespace __gnu_pbds;

using pii = pair<int,int>;

using OrderedTree = tree<
    pii,
    null_type,
    less<pii>,
    rb_tree_tag,
    tree_order_statistics_node_update
>;

int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n; cin >> n;
    OrderedTree tr;
    int id = 0;
    const int INF = 1e9;

    while(n--){
        int op, x; cin >> op >> x;

        if(op == 1){                     // 插入 x
            tr.insert({x, ++id});
        }
        else if(op == 2){                // 删除一个 x
            auto it = tr.lower_bound({x, -INF});
            if(it != tr.end() && it->first == x) tr.erase(it);
        }
        else if(op == 3){                // x 的排名
            cout << tr.order_of_key({x, -INF}) + 1 << '\n';
        }
        else if(op == 4){                // 第 x 小
            cout << tr.find_by_order(x - 1)->first << '\n';
        }
        else if(op == 5){                // x 的前驱
            auto it = tr.lower_bound({x, -INF});
            --it;
            cout << it->first << '\n';
        }
        else if(op == 6){                // x 的后继
            auto it = tr.lower_bound({x, INF});
            cout << it->first << '\n';
        }
    }
}
```

## FHQ Treap

保留按位置分裂的序列操作，并补充普通平衡树的按值操作。下面是可以直接提交 [P3369](https://www.luogu.com.cn/problem/P3369) 的完整代码，重复值各占一个节点，删除时只删除一个。

`split` 将前 `k` 个元素分到左树；`insert(k, v)`、`del(k)`、`getval(k)`、`modify(k, v)` 中的位置从 1 开始。`insert_value`、`del_value`、`getrank`、`getpre`、`getsuc` 要求中序序列保持非降序，主函数只使用满足这一条件的操作。额外保留的 `reverse`、`range_add`、`modify` 用于维护一般序列，若操作破坏了有序性，就不能继续直接进行按值操作。`range_sum` 按位置求和，不改变序列顺序。

基本操作的期望时间复杂度为 $O(\log n)$，`size` 为 $O(1)$，`output` 为 $O(n)$。节点编号不回收，数组容量应大于插入操作的总次数；这里的容量足够处理 P3369。

```cpp
#include <bits/stdc++.h>
using namespace std;

using ll = long long;

const int N = 200010;

struct node {
    int l, r;
    ll val, sum;
    uint32_t key;
    int size;
    bool rev;
    ll add;
} tr[N];

int root = 0, idx = 0;
mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());

int sz(int p) {
    return tr[p].size;
}

int newnode(ll v) {
    int p = ++idx;
    tr[p] = {};
    tr[p].val = tr[p].sum = v;
    tr[p].key = rng();
    tr[p].size = 1;
    return p;
}

void pushup(int p) {
    if (!p) return;
    tr[p].size = sz(tr[p].l) + sz(tr[p].r) + 1;
    tr[p].sum = tr[tr[p].l].sum
              + tr[tr[p].r].sum + tr[p].val;
}

void apply_add(int p, ll v) {
    if (!p) return;
    tr[p].val += v;
    tr[p].sum += v * tr[p].size;
    tr[p].add += v;
}

void apply_rev(int p) {
    if (!p) return;
    swap(tr[p].l, tr[p].r);
    tr[p].rev ^= 1;
}

void pushdown(int p) {
    if (!p) return;

    if (tr[p].rev) {
        apply_rev(tr[p].l);
        apply_rev(tr[p].r);
        tr[p].rev = false;
    }

    if (tr[p].add) {
        apply_add(tr[p].l, tr[p].add);
        apply_add(tr[p].r, tr[p].add);
        tr[p].add = 0;
    }
}

// 将前 k 个元素分给 x，其余分给 y
void split(int p, int k, int &x, int &y) {
    if (!p) {
        x = y = 0;
        return;
    }

    pushdown(p);

    if (k > sz(tr[p].l)) {
        x = p;
        split(tr[p].r, k - sz(tr[p].l) - 1, tr[p].r, y);
    } else {
        y = p;
        split(tr[p].l, k, x, tr[p].l);
    }

    pushup(p);
}

// 合并两个序列，x 在前，y 在后
int merge(int x, int y) {
    if (!x || !y) return x ? x : y;

    if (tr[x].key < tr[y].key) {
        pushdown(x);
        tr[x].r = merge(tr[x].r, y);
        pushup(x);
        return x;
    } else {
        pushdown(y);
        tr[y].l = merge(x, tr[y].l);
        pushup(y);
        return y;
    }
}

// 在位置 k 插入 v，原第 k 个及之后的元素后移
// 合法范围：1 <= k <= size() + 1
void insert(int k, ll v) {
    int x, y;
    split(root, k - 1, x, y);
    root = merge(merge(x, newnode(v)), y);
}

// 删除第 k 个元素，合法范围：1 <= k <= size()
void del(int k) {
    int x, y, z;
    split(root, k, x, z);
    split(x, k - 1, x, y);
    root = merge(x, z);
    // y 是被删除的节点，当前模板不回收编号
}

// 查询第 k 个元素，下标无效时返回 -1
ll getval(int k) {
    int p = root;

    while (p) {
        pushdown(p);
        int s = sz(tr[p].l);

        if (k == s + 1) return tr[p].val;
        if (k <= s) {
            p = tr[p].l;
        } else {
            k -= s + 1;
            p = tr[p].r;
        }
    }

    return -1;
}

// 修改第 k 个元素为 v，合法范围：1 <= k <= size()
void modify(int k, ll v) {
    int x, y, z;
    split(root, k, x, z);
    split(x, k - 1, x, y);

    if (y) {
        tr[y].val = v;
        pushup(y);
    }

    root = merge(merge(x, y), z);
}

// 翻转区间 [l, r]，合法范围：1 <= l <= r <= size()
void reverse(int l, int r) {
    int x, y, z;
    split(root, r, x, z);
    split(x, l - 1, x, y);

    apply_rev(y);

    root = merge(merge(x, y), z);
}

// 区间 [l, r] 所有元素加 v
void range_add(int l, int r, ll v) {
    int x, y, z;
    split(root, r, x, z);
    split(x, l - 1, x, y);

    apply_add(y, v);

    root = merge(merge(x, y), z);
}

// 查询区间 [l, r] 的元素和
ll range_sum(int l, int r) {
    int x, y, z;
    split(root, r, x, z);
    split(x, l - 1, x, y);

    ll ans = tr[y].sum;

    root = merge(merge(x, y), z);
    return ans;
}

// 当前序列长度
int size() {
    return sz(root);
}

// 中序遍历输出
void output(int p) {
    if (!p) return;

    pushdown(p);
    output(tr[p].l);
    cout << tr[p].val << ' ';
    output(tr[p].r);
}

// 以下五个函数是为 P3369 新增的按值操作，要求中序序列保持非降序。
// 单次操作的期望时间复杂度均为 O(log n)，树退化时最坏为 O(n)。

// 查询 v 的排名：严格小于 v 的元素个数 + 1，v 不必存在。
// 重复值分别计数；若 v 存在，返回第一个 v 的位置。
// 沿树向下查找，通过左子树大小累加答案，期望 O(log n)。
int getrank(ll v) {
    int p = root, ans = 1;
    while (p) {
        pushdown(p);
        if (tr[p].val < v) {
            // 左子树的所有元素和当前节点都小于 v，计入后继续查右子树
            ans += sz(tr[p].l) + 1;
            p = tr[p].r;
        } else {
            // 当前值 >= v，只有左子树还可能包含小于 v 的元素
            p = tr[p].l;
        }
    }
    return ans;
}

// 按值插入一个 v，允许重复值，插入后仍保持非降序。
// 先用 getrank 求插入位置，再调用原模板的按位置插入 insert。
// 两次期望 O(log n) 的操作，总期望复杂度仍为 O(log n)。
void insert_value(ll v) {
    insert(getrank(v), v);
}

// 按值删除一个 v，多个相同值只删除第一个；不存在时不操作。
// getrank 找到第一个 >= v 的位置，检查该位置确实为 v 后按位置删除。
// 排名、取值、删除各调用至多一次，总期望复杂度为 O(log n)。
void del_value(ll v) {
    int k = getrank(v);
    if (k <= sz(root) && getval(k) == v) del(k);
}

// 查询 v 的严格前驱：小于 v 的最大值，v 不必存在。
// 不存在时返回 LLONG_MIN，P3369 保证答案存在。
// 沿树向下查找并更新候选答案，期望 O(log n)。
ll getpre(ll v) {
    int p = root;
    ll ans = LLONG_MIN;
    while (p) {
        pushdown(p);
        if (tr[p].val < v) {
            // 当前值可作为前驱，右子树中可能有更大且仍小于 v 的值
            ans = tr[p].val;
            p = tr[p].r;
        } else {
            // 当前值 >= v，右子树也不符合要求，只查左子树
            p = tr[p].l;
        }
    }
    return ans;
}

// 查询 v 的严格后继：大于 v 的最小值，v 不必存在。
// 不存在时返回 LLONG_MAX，P3369 保证答案存在。
// 沿树向下查找并更新候选答案，期望 O(log n)。
ll getsuc(ll v) {
    int p = root;
    ll ans = LLONG_MAX;
    while (p) {
        pushdown(p);
        if (tr[p].val > v) {
            // 当前值可作为后继，左子树中可能有更小且仍大于 v 的值
            ans = tr[p].val;
            p = tr[p].l;
        } else {
            // 当前值 <= v，左子树也不符合要求，只查右子树
            p = tr[p].r;
        }
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;
    while (n--) {
        int op;
        ll x;
        cin >> op >> x;

        if (op == 1) insert_value(x);
        else if (op == 2) del_value(x);
        else if (op == 3) cout << getrank(x) << '\n';
        else if (op == 4) cout << getval(static_cast<int>(x)) << '\n';
        else if (op == 5) cout << getpre(x) << '\n';
        else if (op == 6) cout << getsuc(x) << '\n';
    }

    return 0;
}
```
