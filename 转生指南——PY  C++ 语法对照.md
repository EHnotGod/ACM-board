# 转生指南——PY / C++ 语法对照

本转生指南由 EH 编写，旨在帮助算法竞赛选手快速在 Python 与 C++ 之间切换，整理了常用语法、标准库操作、时间复杂度及容易踩的坑。文中 C++ 代码默认使用 `using namespace std;`，以竞赛中常用的 GNU C++17 为标准，涉及其他版本的特性时会额外注明。

## 目录

- [一、基本常识](#一基本常识) · [输入](#输入) · [输出](#输出) · [流程控制](#3-流程控制) · [函数与递归](#4-函数与递归)
- [二、字符串处理](#二字符串处理) · [字符串操作](#1-常用操作) · [字符和数字互转](#2-字符和数字互转)
- [三、常用容器对照](#三常用容器对照) · [pair 与 tuple](#1-pair-与-tuple) · [列表](#2-列表) · [栈与队列](#3-栈与队列) · [字典](#4-字典与映射) · [集合](#5-集合) · [优先队列](#6-优先队列)
- [四、排序、查找与求和](#四排序查找与求和) · [自定义排序](#1-自定义排序) · [自定义结构](#2-自定义结构) · [二分](#3-二分查找) · [最值与第 k 小](#4-最值与第-k-小) · [快速求和与前缀和](#5-快速求和与前缀和)
- [五、数学](#五数学) · [数学函数](#1-常用数学函数) · [角度](#2-角度与弧度) · [位运算与进制转换](#3-位运算与进制转换)
- [六、DEBUG](#六debug)

## 一、基本常识

### 1. 输入输出

#### 输入

| 想读什么               | Python                                     | C++                                                               | 举例         |
| ---------------------- | ------------------------------------------ | ----------------------------------------------------------------- | ------------ |
| 一个整数               | `x = int(input())`                       | `int x; cin >> x;`                                              | `5`        |
| 同一行的两个整数       | `a, b = map(int, input().split())`       | `int a, b; cin >> a >> b;`                                      | `1 2`      |
| 一行整数存进数组       | `a = list(map(int, input().split()))`    | `vector<int> a(n);for (int& x : a) cin >> x;`（事先知道 `n`） | `1 2 3 4`  |
| 一整行，保留中间的空格 | `s = input()`                            | `string s; getline(cin, s);`                                    | `hello EH` |
| 读字符串作字符数组     | `a = list(input())`                      | `string s; cin >> s;` 然后用 `s[i]` 取字符                    | `abcde`    |
| 快速 IO                | `import sys; input = sys.stdin.readline` | `ios::sync_with_stdio(false);cin.tie(nullptr);`                 | 放在读入之前 |

**注意：**

快速 IO 那行，py 的 `readline` 后面别加括号。换成它以后，读整数照常，读整行字符串用 `input().rstrip("\n")` 去掉行尾换行。

C++ 的 `cin >> s` 遇到空白字符就停止读取。读完 `cin >> n` 后，如果想从**下一行**开始使用 `getline(cin, s)`，可以先用 `cin.ignore()` 吃掉换行符（前提是 `n` 后紧接换行符）。

#### 输出

| 想怎么输出           | Python                                            | C++                                                                          | 举例             |
| -------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------- | ---------------- |
| 输出变量并换行       | `print(a)`                                      | `cout << a << '\n';`                                                       | `5`            |
| 先不换行             | `print(a, end="")`                              | `cout << a;`                                                               | 接着输出下一个值 |
| 一行整数，空格分隔   | `print(*a)` 或 `print(" ".join(map(str, a)))` | `for (int i = 0; i < n; ++i) cout << (i ? " " : "") << a[i];cout << '\n';` | `1 2 3 4`      |
| 一行整数，直接拼起来 | `print("".join(map(str, a)))`                   | `for (int x : a) cout << x;cout << '\n';`                                  | `1234`         |

**输出固定小数位数**

同一个 `11.4514114514` 保留六位小数，两边都输出 `11.451411`。C++ 的 `fixed` 配上 `setprecision(6)` 才是小数点后六位。

```python
s = 11.4514114514
print(f"{s:.6f}")
```

```c++
#include<bits/stdc++.h>
using namespace std;
int main(){
    double pi = 11.4514114514;
    cout << setprecision(6) << fixed << pi;
}
```

### 2. 变量与运算

| 功能           | Python                             | C++                                                                                |
| -------------- | ---------------------------------- | ---------------------------------------------------------------------------------- |
| 注释           | `# 注释`                         | `// 注释`，多行用 `/* ... */`                                                  |
| 定义整数       | `a = 5`                          | `int a = 5;`，大整数常用 `long long`                                           |
| 乘法           | `p = a * b`（整数可按需扩展）    | 两个 `int` 相乘时用 `long long p = 1LL * a * b;`，让中间结果也用 `long long` |
| 整除           | `7 // 3 == 2`，`-7 // 3 == -3` | `7 / 3 == 2`，`-7 / 3 == -2`                                                   |
| 取余           | `-7 % 3 == 2`                    | `-7 % 3 == -1`。模数 `m > 0` 时，可用 `r = x % m; if (r < 0) r += m;`        |
| 逻辑与、或、非 | `and`、`or`、`not`           | `&&`、`\|\|`、`!`                                                              |
| 交换           | `a, b = b, a`                    | `swap(a, b);`                                                                    |

#### 变量复制、引用与浅拷贝

**Python：先分清给变量赋值和修改列表。** `b = a` 让两个名字指向同一个对象。之后写 `b = ...`，只是让 `b` 指向另一个对象；写 `b[0] = ...` 或 `b.append(...)`，改的是两个名字共用的列表。

```python
a = [1, 2]
b = a
b[0] = 9       # a 也变成 [9, 2]
b = [3, 4]     # 现在 b 指向新列表，a 仍是 [9, 2]
```

**浅拷贝只复制一层。** `b = a.copy()`（也可写 `b = a[:]`）会新建外层列表，但里面的元素仍指向原来的对象。对一维整数列表，改 `b[0]` 只影响 `b`。换成二维列表，就要看改的是哪一层：

```python
a = [[1, 2], [3, 4]]
b = a.copy()
b[0][0] = 9    # 改共享的第一行，a 变成 [[9, 2], [3, 4]]
b[0] = [5, 6]  # 换掉 b 的第一行，a 仍是 [[9, 2], [3, 4]]
```

比赛里要给二维整数矩阵留个备份，用 `b = [row.copy() for row in a]`，每一行都有独立副本。如果行里还嵌着列表，需要连它们也一起复制，可以用 `from copy import deepcopy`，再写 `b = deepcopy(a)`。

**C++：看声明里有没有 `&`。** 对 `vector<vector<int>>`，按值复制会逐行复制整数；用引用则是给同一个矩阵起了另一个名字。

```cpp
vector<vector<int>> a = {{1, 2}, {3, 4}};
auto b = a;          // 独立副本
b[0][0] = 9;         // a[0][0] 仍是 1
auto& ref = a;       // ref 是 a 的别名
ref[0][0] = 7;       // a[0][0] 变成 7，b[0][0] 仍是 9
```

C++ 引用一旦绑定，就一直指向原变量。接着写 `ref = b;`，会把 `b` 的内容赋给 `a`。如果元素是指针（如 `vector<int*>`），按值复制容器时复制的是地址，两份容器里的对应指针仍指向同一个整数。

### 3. 流程控制

| 功能                     | Python                                             | C++                                                          |
| ------------------------ | -------------------------------------------------- | ------------------------------------------------------------ |
| 条件语句                 | `if x > 0:`<br />`elif x == 0:`<br />`else:` | `if (x > 0) {}else if (x == 0) {}else {}`                  |
| 三元运算，按条件选一个值 | `ans = "YES" if ok else "NO"`                    | `string ans = ok ? "YES" : "NO";`                          |
| 判断是否在半开区间内     | `if lo <= x < hi:`                               | `if (lo <= x && x < hi)`                                   |
| 短路判断，先判空再取首项 | `if a and a[0] == x:`                            | `if (!a.empty() && a.front() == x)`                        |
| 从 `0` 到 `n - 1`    | `for i in range(n):`                             | `for (int i = 0; i < n; ++i)`                              |
| 从 `n - 1` 到 `0`    | `for i in range(n - 1, -1, -1):`                 | `for (int i = n - 1; i >= 0; --i)`（`n` 为 `int`）     |
| 遍历邻接表               | `for x in edge[i]:`                              | `for (auto x : edge[i])`                                   |
| 遍历边并拆成两个值       | `for u, v in edges:`                             | `for (auto [u, v] : edges)`（结构化绑定语法，C++17起可用） |
| while 循环               | `while x < 10:`                                  | `while (x < 10)`                                           |
| 结束循环、跳过本轮       | `break`、`continue`                            | `break;`、`continue;`                                    |
| 退出程序                 | `exit(0)`                                        | 在 `main` 中 `return 0;`                                 |

### 4. 函数与递归

| 功能             | Python                          | C++                                                                                       |
| ---------------- | ------------------------------- | ----------------------------------------------------------------------------------------- |
| 定义函数         | `def add(x, y): return x + y` | `int add(int x, int y) { return x + y; }`                                               |
| 在函数里改原数组 | `def push(a, x): a.append(x)` | `void push(vector<int>& a, int x) { a.push_back(x); }`                                  |
| 只读数组参数     | `def total(a): return sum(a)` | `long long total(const vector<int>& a) { return accumulate(a.begin(), a.end(), 0LL); }` |

写 DFS 要留意递归深度。CPython 的递归上限通常默认为 1000，需要时可以用 `sys.setrecursionlimit(...)` 调整（先 `import sys`）。

py 在函数里操作变量，赛时记这三种就够了。

- 改对象内容：`a.append(x)` 会改到原列表。给形参重新赋值（如 `a = []`）只会让这个形参指向新列表。
- 重新绑定全局变量：先写 `global a`，再写 `a = ...`。`a += ...` 也算赋值，漏写声明可能触发 `UnboundLocalError`。
- 重新绑定外层函数已有的局部变量：在嵌套函数里先写 `nonlocal a`。只读取变量或修改列表内容时，直接用就行。

C++ 里，如果 DFS 要用到 `solve` 里的数组，有三种常见写法。

1. 全局定义+局部使用assign，例如：

```c++
#include <bits/stdc++.h>
using namespace std;
#define endl "\n"
#define int long long

vector<int> a;

void dfs(...){...} // 可以使用a了

void solve() {
	int n; cin >> n;
	a.assign(n + 1, 0);

}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0); cout.tie(0);
	int T; T = 1;
	cin >> T; // 多测
	while (T--) {
		solve();
	}
	return 0;
}
```

2. 直接按引用传参。`vector<int>& a` 可以修改原数组，只读时用 `const vector<int>& a`，两种写法都不会复制数组。
3. Lambda函数，可以直接定义在函数里（main、solve里都行）

Lambda 函数的基本格式为 `auto 函数名 = [捕获列表](参数列表){函数体};`

[&] 表示按引用捕获，可以修改原变量，最常用。

```c++
auto dfs = [&](auto&& self, int u, int p) -> void {
    for(auto v : e[u]){
        if(v != p){
            self(self, v, u);
        }
    }
};

dfs(dfs, 1, 0);

int cnt = 0;
vector<int> a;

auto push = [&](int x){
    a.push_back(x);
    cnt++;
};

push(10);
```

## 二、字符串处理

### 1. 常用操作

| 功能               | Python                                                      | C++（`string`）                                                         |
| ------------------ | ----------------------------------------------------------- | ------------------------------------------------------------------------- |
| 定义               | `s = "114514"` 或 `s = ""`                              | `string s = "114514";` 或 `string s;`                                 |
| 拼接               | `s += "a"`，拼很多段用 `"".join(parts)`                 | `s += "a";`                                                             |
| 求长度             | `len(s)`                                                  | `s.size()`                                                              |
| 查找子串           | `i = s.find("kl")`，没找到返回 `-1`                     | `auto i = s.find("kl");`，没找到返回 `string::npos`（可视作一个大数） |
| 在第四个字符后插入 | `s = s[:4] + "a" + s[4:]`                                 | `s.insert(4, "a");`                                                     |
| 修改第二个字符     | `s = s[:1] + "a" + s[2:]`；要频繁修改就先 `a = list(s)` | `s[1] = 'a';`，字符用单引号                                             |
| 遍历               | `for x in s:`                                             | `for (char x : s)`                                                      |
| 截取下标 1、2      | `s[1:3]`，右端点取不到                                    | `s.substr(1, 2)`，第二个参数是长度                                      |
| 反转               | `s = s[::-1]`                                             | `reverse(s.begin(), s.end());`                                          |

Python 字符串不可变，`s += t` 在需要复制时耗时 $O(n+k)$（原串长 $n$，追加串长 $k$）。C++ 的 `string` 追加单个字符均摊 $O(1)$，追加长度为 $k$ 的字符串均摊 $O(k)$。

在Python里，'a'和"a"没有任何区别！但是C++里就得特别注意了，单引号的是char格式（不懂的话就去问ai，这里不赘述）

### 2. 字符和数字互转

| **想转什么**             | **Python**       | **C++**     |
| ------------------------------ | ---------------------- | ----------------- |
| 数字字符 `'7'` → 整数 `7` | `int(ch)`            | `ch - '0'`      |
| 整数 `7` → 数字字符 `'7'` | `str(x)`             | `char(x + '0')` |
| 整串 `"114514"` → 整数      | `int(s)`             | `stoll(s)`      |
| 整数 → 字符串                 | `str(x)`             | `to_string(x)`  |
| 字符 `'a'` → 编码 `97`    | `ord(ch)`            | `int(ch)`       |
| 编码 `97` → 字符 `'a'`    | `chr(x)`             | `char(x)`       |
| 字符 `'c'` → 字母下标 `2` | `ord(ch) - ord('a')` | `ch - 'a'`      |
| 字母下标 `2` → 字符 `'c'` | `chr(x + ord('a'))`  | `char(x + 'a')` |

注意，Python 的 `ord()` 和 `chr()` 基于 Unicode 字符编码，而 C++ 的 `char` 通常只占一个字节。在竞赛中处理英文字母、数字等 ASCII 字符时，两者的使用效果基本一致。

Python 版本提供 `sys.set_int_max_str_digits` 时，可以先 `import sys`，再用 `sys.set_int_max_str_digits(100001)` 调整十进制字符串和整数互转的位数上限，也可以直接使用 `sys.set_int_max_str_digits(0)` 取消这一限制。

## 三、常用容器对照

表里 $n$ 是元素个数。两个容器一起算时，$n$、$m$ 分别是左、右容器的大小。比较、哈希和复制单个元素按 $O(1)$ 计。Python 的哈希操作按常见装载率计算，碰撞严重时单次查找最坏可到 $O(n)$。

### 1. pair 与 tuple

想把多个变量捆在一起存储，比如一个坐标 `(x, y)`，Python 可以使用元组（相当于C++里的tuple），C++ 则使用 `pair` 或 `tuple`。其中 `pair` 只能存两个变量，`tuple` 可以存多个变量，各变量的类型可以不同。

| 功能               | Python            | C++17                             |
| ------------------ | ----------------- | --------------------------------- |
| 定义二元组         | `p = (1, 2)`    | `pair<int, int> p = {1, 2};`    |
| 定义三元组         | `t = (1, 2, 3)` | `auto t = make_tuple(1, 2, 3);` |
| 访问第一项         | `p[0]`          | `p.first`                       |
| 访问第二项         | `p[1]`          | `p.second`                      |
| 访问三元组中的元素 | `t[0]`          | `get<0>(t)`                     |
| 拆成多个变量       | `x, y = p`      | `auto [x, y] = p;`              |

Python 的元组不能直接修改元素，但可以用作 `dict` 的键或 `set` 的元素（前提是内部元素均可哈希）。C++ 的 `pair` 和 `tuple` 则可以直接修改元素。

**关于排序：** 两种语言默认都是先比较第一项，第一项相同就比较第二项，以此类推。

例如，将 `[(2, 3), (1, 5), (2, 1)]` 从小到大排序，结果就是 `[(1, 5), (2, 1), (2, 3)]`。

因此，如果只是简单的多关键字排序，直接用元组存储即可，根本不需要手写比较函数。

### 2. 列表

**基本操作**

| 功能                  | Python（列表推导式 yyds）                                  | C++                                                                              | 时间复杂度                                |
| --------------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------- | ----------------------------------------- |
| 定义 / 初始化         | `a = [1, 2, 3]`<br />`b = [0] * n`                     | `vector<int> a = {1, 2, 3}`<br />`vector<int> b(n, 0);`                      | $O(n)$                                  |
| 二维数组              | `matrix = [[0] * (n + 1) for _ in range(n + 1)]`         | `vector<vector<int>> matrix(n + 1, vector<int>(n + 1, 0));`                    | $O(n^2)$                                |
| 三维数组              | `cube = [[[0] * n for _ in range(n)] for _ in range(n)]` | `vector<vector<vector<int>>> cube(n, vector<vector<int>>(n, vector<int>(n)));` | $O(n^3)$                                |
| 加到末尾 / 插到下标 1 | `a.append(4)`<br />`a.insert(1, 5)`                    | `a.push_back(4)`<br />`a.insert(a.begin() + 1, 5);`                          | 末尾均摊 $O(1)$，插到下标 1 为 $O(n)$ |
| 访问首尾              | `a[0]`、`a[-1]`                                        | `a.front()`、`a.back()`                                                      | $O(1)$                                  |
| 修改元素              | `a[0] = 10`                                              | `a[0] = 10;`                                                                   | $O(1)$                                  |

Python的二维列表千万别写成 `[[0] * n] * n`，这样每行都指向同一个列表，改一格能跟着变一列❌

**删除操作**

| 功能                    | Python                              | C++                                                                       | 时间复杂度                         |
| ----------------------- | ----------------------------------- | ------------------------------------------------------------------------- | ---------------------------------- |
| 删除末尾                | `a.pop()`                         | `a.pop_back();`                                                         | Python 均摊 $O(1)$，C++ $O(1)$ |
| 删除指定位置            | `a.pop(i)`                        | `a.erase(a.begin() + i);`                                               | 最坏 $O(n)$，要前移后面的元素    |
| 删除第一个值为 2 的元素 | `if 2 in a: a.remove(2)`          | `auto it = find(a.begin(), a.end(), 2);if (it != a.end()) a.erase(it);` | $O(n)$                           |
| 删除所有值为 2 的元素   | `a[:] = [x for x in a if x != 2]` | `a.erase(remove(a.begin(), a.end(), 2), a.end());`                      | $O(n)$                           |
| 删除范围                | `del a[0:2]`                      | `a.erase(a.begin(), a.begin() + 2);`                                    | 最坏 $O(n)$，要前移后面的元素    |

**查询与其他操作**

| 功能        | Python                          | C++                                                                       | 时间复杂度                                 |
| ----------- | ------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------ |
| 大小 / 判空 | `len(a)`、`if not a:`       | `a.size()`、`a.empty()`                                               | $O(1)$                                   |
| 查找下标    | `if 2 in a: idx = a.index(2)` | `auto it = find(a.begin(), a.end(), 2);`找到时下标为 `it - a.begin()` | 最坏 $O(n)$                              |
| 计数        | `a.count(2)`                  | `count(a.begin(), a.end(), 2)`                                          | $O(n)$                                   |
| 清空        | `a.clear()`                   | `a.clear();`                                                            | $O(n)$                                   |
| 切片        | `sub = a[1:3]`                | `vector<int> sub(a.begin() + 1, a.begin() + 3);`（至少有 3 个元素）     | $O(k)$，$k$ 为复制的元素数（例中为 2） |
| 连接        | `c = a + b`                   | `vector<int> c(a);c.insert(c.end(), b.begin(), b.end());`               | $O(n+m)$                                 |
| 升序 / 反转 | `a.sort()`、`a.reverse()`   | `sort(a.begin(), a.end());`、`reverse(a.begin(), a.end());`           | 排序 $O(n\log n)$，反转 $O(n)$         |

### 3. 栈与队列

DFS 用栈，BFS 用队列。py 写 BFS 时，用 `deque.popleft()` 从队头拿点，假如使用`list.pop(0)` ，每次都得挪动后面的元素，复杂度爆炸，不可取。

| 功能           | Python                                                                                | C++                                                                                     | 时间复杂度                                                       |
| -------------- | ------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| 栈，后进先出   | `st = []、st.append(x)`、`st[-1]`、`x = st.pop()`                               | `stack<int> st;st.push(x);`、`x = st.top();`、`st.pop();`                         | Python 入栈、出栈均摊 $O(1)$，取栈顶 $O(1)$C++ 均为 $O(1)$ |
| 队列，先进先出 | `from collections import deque、 q = deque()`、`q.append(x)`、`x = q.popleft()` | `queue<int> q;q.push(x);`、`x = q.front();`、`q.pop();`                           | 入队、取队首、出队均为 $O(1)$                                  |
| 双端队列       | `q = deque()`左端 `appendleft` / `popleft`，右端 `append` / `pop`           | `deque<int> q;`左端 `push_front` / `pop_front`，右端 `push_back` / `pop_back` | 两端插入、删除均为 $O(1)$                                      |

C++ 这些 `pop` 操作只负责删除。要用那个值，先取再弹出，顺序别写反了。

### 4. 字典与映射

| 功能        | Python（`dict`）                                    | C++（`map`）                                                            | 时间复杂度                                                                                    |
| ----------- | ----------------------------------------------------- | ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| 定义        | `d = {}` 或 `d = {"a": 1, "b": 2}`                | `map<string, int> d;` 或 `map<string, int> d = {{"a", 1}, {"b", 2}};` | 空容器 $O(1)$建 $n$ 项时 Python 平均 $O(n)$，C++ 一般 $O(n\log n)$、有序输入 $O(n)$ |
| 插入 / 更新 | `d["c"] = 3`                                        | `d["c"] = 3;`                                                           | Python 平均 $O(1)$，C++ $O(\log n)$                                                       |
| 访问        | `d["a"]`。键可能不存在时可用 `d.get("a", 0)`      | 已知键存在可用 `d.at("a")`。用 `d["a"]` 会在缺键时插入默认值          | Python 平均 $O(1)$，C++ $O(\log n)$                                                       |
| 检查存在    | `if "a" in d`                                       | `d.find("a") != d.end()`                                                | Python 平均 $O(1)$，C++ $O(\log n)$                                                       |
| 删除        | `del d["a"]`，缺键也想继续可用 `d.pop("a", None)` | `d.erase("a");`                                                         | Python 平均 $O(1)$，C++ $O(\log n)$                                                       |
| 大小 / 清空 | `len(d)`、`d.clear()`                             | `d.size()`、`d.clear();`                                              | 取大小 $O(1)$，清空 $O(n)$                                                                |
| 遍历        | `for k in d:`<br />`for k, v in d.items():`       | `for (const auto& [k, v] : d)`                                          | $O(n)$                                                                                      |

Python 3.7+ 的 `dict` 按插入顺序遍历。C++ 的 `map` 默认按键升序遍历，`unordered_map` 和 `dict` 一样用哈希表，但遍历顺序没有保证。

**Python ——defaultdict 自动初始化，十分方便，C++的umap同款**

```python
from collections import defaultdict
d = defaultdict(list)
d[1].append(2)
d2 = defaultdict(int)
d2[1] += 1
print(d, d2)
```

**C++ ——map 降序遍历、自定义排序**

自定义排序用 lambda，C++17 构造 `map` 时把比较器 `cmp` 传进去。

```c++
#include <bits/stdc++.h>
using namespace std;

int main() {
    map<int, int, greater<int>> a = {{1, 0}, {3, 5}, {2, 3}};
    auto it = next(a.begin()); // 已知有三个键，取降序的第二个
    cout << it->first << " " << it->second << '\n'; // 2 3
  
    auto cmp = [](pair<int, int> x, pair<int, int> y){
        if(x.first != y.first)
            return x.first < y.first;
        return x.second > y.second;
    };
    map<pair<int, int>, int, decltype(cmp)> points(cmp);
}
```

### 5. 集合

| 功能        | Python（`set`）                                                  | C++（`set`）                                      | 时间复杂度                                                                                    |
| ----------- | ------------------------------------------------------------------ | --------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| 定义        | `s = {1, 2, 3}`，空集用 `s = set()`                            | `set<int> s = {1, 2, 3};`，空集用 `set<int> s;` | 空容器 $O(1)$建 $n$ 项时 Python 平均 $O(n)$，C++ 一般 $O(n\log n)$、有序输入 $O(n)$ |
| 添加 / 删除 | `s.add(4)`、`s.remove(3)`。元素可能不存在时用 `s.discard(3)` | `s.insert(4);`、`s.erase(3);`                   | Python 平均 $O(1)$，C++ $O(\log n)$                                                       |
| 检查存在    | `3 in s`                                                         | `s.find(3) != s.end()`                            | Python 平均 $O(1)$，C++ $O(\log n)$                                                       |
| 大小 / 清空 | `len(s)`、`s.clear()`                                          | `s.size()`、`s.clear();`                        | 取大小 $O(1)$，清空 $O(n)$                                                                |
| 遍历        | `for x in s:`                                                    | `for (auto x : s)`                                | $O(n)$                                                                                      |

Python 的 `set` 和 C++ 的 `unordered_set` 都不保证遍历顺序，C++ 的 `set` 默认按键升序。存坐标时，py 用 `s.add((x, y))`，C++ 用 `set<pair<int, int>> coords;` 和 `coords.emplace(x, y);`。

**集合运算**

C++ 的三个算法都接收两个有序区间和一个输出迭代器。下面每一行都假设刚建好了空的 `set<int> out;`。

| 功能 | Python                                 | C++                                                                                         | 时间复杂度                                                 |
| ---- | -------------------------------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| 并集 | `s1 \| s2` 或 `s1.union(s2)`        | `set_union(s1.begin(), s1.end(), s2.begin(), s2.end(), inserter(out, out.end()));`        | Python 平均 $O(n+m)$，C++ $O(n+m)$                     |
| 交集 | `s1 & s2` 或 `s1.intersection(s2)` | `set_intersection(s1.begin(), s1.end(), s2.begin(), s2.end(), inserter(out, out.end()));` | Python 平均 $O(\min(n,m))$，C++ $O(n+m)$               |
| 差集 | `s1 - s2` 或 `s1.difference(s2)`   | `set_difference(s1.begin(), s1.end(), s2.begin(), s2.end(), inserter(out, out.end()));`   | Python 平均 $O(n)$（遍历左集或复制左集），C++ $O(n+m)$ |

**特殊——C++ multiset**

要保留重复元素，又想随时摸到最小值和最大值，`multiset` 很顺手。

| 操作                  | C++                                                                             | 赛时小记                                                                    | 时间复杂度                                                                                               |
| --------------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 初始化 / 插入         | `multiset<int> ms = {1, 2, 3, 3, 4};ms.insert(2);`、`ms.insert({5, 5, 5});` | 想按降序存，用 `multiset<int, greater<int>>`                              | 建 $n$ 项一般 $O(n\log n)$，有序输入 $O(n)$插一项 $O(\log n)$，批量插 $m$ 项 $O(m\log(n+m))$ |
| 删除所有值为 3 的元素 | `ms.erase(3);`                                                                | 一删就是全部                                                                | $O(\log n+k)$，$k$ 为删除个数                                                                        |
| 只删一个 3            | `auto it = ms.find(3);if (it != ms.end()) ms.erase(it);`                      | 传迭代器                                                                    | 含查找 $O(\log n)$，已有迭代器时删除均摊 $O(1)$                                                      |
| 计数                  | `ms.count(3)`                                                                 | 统计 3 出现了几次                                                           | $O(\log n+k)$，$k$ 为命中个数                                                                        |
| 边界查找（真神）      | `auto lo = ms.lower_bound(3);auto hi = ms.upper_bound(3);`                    | 默认升序时，第一个 ≥ 3 / 第一个 > 3；先判断是否等于 `ms.end()`，再解引用 | 每次 $O(\log n)$                                                                                       |
| 取最小 / 最大         | `*ms.begin()`、`*ms.rbegin()`                                               | 默认升序，先判非空                                                          | 均为 $O(1)$                                                                                            |
| 遍历、大小与判空      | `for (int x : ms)`、`ms.size()`、`ms.empty()`                             | 遍历会保留重复值                                                            | 遍历 $O(n)$，大小和判空 $O(1)$                                                                       |

### 6. 优先队列

只关心堆顶时，用优先队列。还要删任意一个值或者找边界时，C++ 可以掏出 `multiset` 平替。

先按**最小堆**来抄。Python 先 `import heapq`，C++ 先定义 `using MinHeap = priority_queue<int, vector<int>, greater<int>>;`。取堆顶、弹堆顶前记得判空。

| 功能           | Python（`heapq`）                                                                             | C++（`priority_queue`）                     | 时间复杂度                                   |
| -------------- | ----------------------------------------------------------------------------------------------- | --------------------------------------------- | -------------------------------------------- |
| 建空堆         | `h = []`                                                                                      | `MinHeap q;`                                | $O(1)$                                     |
| 用已有数组建堆 | `h = a.copy()heapq.heapify(h)`                                                                | `MinHeap q(a.begin(), a.end());`            | $O(n)$                                     |
| 入堆           | `heapq.heappush(h, x)`                                                                        | `q.push(x);`                                | 均摊 $O(\log n)$                           |
| 只看堆顶       | `h[0]`                                                                                        | `q.top()`                                   | $O(1)$                                     |
| 取出并删除堆顶 | `x = heapq.heappop(h)`                                                                        | `int x = q.top();q.pop();`                  | Python 均摊 $O(\log n)$，C++ $O(\log n)$ |
| 大小 / 判空    | `len(h)`、`not h`                                                                           | `q.size()`、`q.empty()`                   | $O(1)$                                     |
| 改用整数最大堆 | 从空堆开始，用 `heapq.heappush(h, -x)` 入堆，`-h[0]` 看顶，`-heapq.heappop(h)` 取出最大值 | 改用 `priority_queue<int> q;`，其余操作同上 | 同上，取负是 $O(1)$                        |

## 四、排序、查找与求和

### 1. 自定义排序

| 想怎么排     | Python                   | C++                               |
| ------------ | ------------------------ | --------------------------------- |
| 升序，原地改 | `a.sort()`             | `sort(a.begin(), a.end());`     |
| 降序，原地改 | `a.sort(reverse=True)` | `sort(a.rbegin(), a.rend());`   |
| 保留原数组   | `b = list(sorted(a))`  | `auto b = a;` 然后给 `b` 排序 |

**重要操作——自定义 sort 排序**

py 的 `key` 给每个元素算一个排序键，C++ 的比较器拿两个元素，回答「左边该不该排在右边前面」。下面这组二元数组先按两项之和升序，和相同时按第一项升序。两个键都一样时，C++ 比较器要返回 `false`。

```python
a = [
    [5, 2],
    [4, 3],
    [8, 6]
]
# a.sort(key=lambda x: x[1]) # 按照第二关键字排序
# a.sort(key=lambda x: (x[1], x[0])) # 先按照第二关键字，再按照第一关键字排序
def cmp(k):
    a = k[0]
    b = k[1]
    return a + b

a.sort(key=lambda x: (cmp(x), x[0])) # 先按照cmp结果排序，再按照第一关键字排序

print(a)
```

```c++
#include <iostream>
#include <vector>
#include <algorithm>
#include <tuple>
using namespace std;

int main() {
    vector<vector<int>> a = {{5,2}, {4,3}, {8,6}};

    auto cmp = [](const auto& x) { return x[0] + x[1]; };

    sort(a.begin(), a.end(), [&](const auto& x, const auto& y) {
        int sum_x = cmp(x);
        int sum_y = cmp(y);
        return make_tuple(sum_x, x[0]) < make_tuple(sum_y, y[0]);
    }); // 注意这里的结构是Lambda函数，通用的

    for (const auto& v : a) {
        cout << v[0] << " " << v[1] << "\n";
    }
}
```

🤔，还有吗？没了吧。

### 2. 自定义结构

拿分数当例子。`a + b` 要通分，`a < b` 要交叉相乘。把这两件事写进分数类，外面就能直接写算式，也能把一组分数丢给 `sort`。

| 想写的式子            | Python 方法                  | C++ 运算符                               |
| --------------------- | ---------------------------- | ---------------------------------------- |
| `a + b`、`a - b`  | `__add__`、`__sub__`     | `operator+`、`operator-`（一个参数） |
| `-a`                | `__neg__`                  | `operator-`（无参数）                  |
| `a * b`、`a / b`  | `__mul__`、`__truediv__` | `operator*`、`operator/`             |
| `a == b`、`a < b` | `__eq__`、`__lt__`       | `operator==`、`operator<`            |

构造时统一约分，把负号留在分子上。这样 `2/4` 存成 `1/2`，`1/-2` 存成 `-1/2`，`0/5` 存成 `0/1`。判等只需比两个字段，比较大小也能全程用整数。下面用 `1/2` 和 `1/3` 试一遍。

```python
from math import gcd


class Fraction:
    def __init__(self, num, den=1):
        if den == 0:
            raise ZeroDivisionError("分母不能为 0")
        if den < 0:
            num, den = -num, -den
        g = gcd(num, den)
        self.num, self.den = num // g, den // g

    def __add__(self, other):
        return Fraction(self.num * other.den + other.num * self.den,
                        self.den * other.den)

    def __neg__(self):
        return Fraction(-self.num, self.den)

    def __sub__(self, other):
        if not isinstance(other, Fraction):
            return NotImplemented
        return self + (-other)

    def __mul__(self, other):
        return Fraction(self.num * other.num, self.den * other.den)

    def __truediv__(self, other):
        return Fraction(self.num * other.den, self.den * other.num)

    def __eq__(self, other):
        if not isinstance(other, Fraction):
            return NotImplemented
        return (self.num, self.den) == (other.num, other.den)

    def __lt__(self, other):
        return self.num * other.den < other.num * self.den

    def __str__(self):
        return f"{self.num}/{self.den}"


a, b = Fraction(1, 2), Fraction(1, 3)
assert a == Fraction(2, 4)
print(a + b, a - b, a * b, a / b)  # 5/6 1/6 1/6 3/2
print(*sorted([a, -a, b]))          # -1/2 1/3 1/2
```

C++ 成员函数里的 `*this` 就是左操作数。所以 `a - b` 的 `operator-` 收一个 `b`，而 `-a` 的 `operator-` 不收参数。下面用 `long long`，分子、分母和中间乘积、求和的绝对值都要在 `LLONG_MAX` 以内。

```c++
#include <bits/stdc++.h>
#include <cassert>
using namespace std;
using ll = long long;

struct Fraction {
    ll x, y;

    Fraction(ll x = 0, ll y = 1) {
        assert(y != 0);
        if(y < 0) x = -x, y = -y;
        ll g = gcd(x, y);
        this->x = x / g;
        this->y = y / g;
    }

    Fraction operator+(Fraction b) const {
        return {x * b.y + y * b.x, y * b.y};
    }

    Fraction operator-(Fraction b) const {
        return {x * b.y - y * b.x, y * b.y};
    }

    Fraction operator*(Fraction b) const {
        return {x * b.x, y * b.y};
    }

    Fraction operator/(Fraction b) const {
        return {x * b.y, y * b.x};
    }

    Fraction operator-() const {
        return {-x, y};
    }

    bool operator==(Fraction b) const {
        return x == b.x && y == b.y;
    }

    bool operator<(Fraction b) const {
        return (__int128)x * b.y < (__int128)y * b.x;
    }

    friend ostream& operator<<(ostream& out, Fraction a) {
        return out << a.x << '/' << a.y;
    }
};

int main(){
    Fraction a(1, 2), b(1, 3);

    cout << a + b << '\n';  // 5/6
    cout << a - b << '\n';  // 1/6
    cout << a * b << '\n';  // 1/6
    cout << a / b << '\n';  // 3/2
    cout << a + 1 << '\n';  // 3/2
}
```

赛时 py 想省几行，可以直接用标准库的 `from fractions import Fraction`。这里只是做一个自定义数据格式的示范。

### 3. 二分查找

先把数组排好。拿 `[1, 3, 4, 4, 6, 8]` 查 `4`，左边界下标是 `2`，右边界下标是 `4`，两个下标一减就知道有几个 `4`。

| 查什么             | Python（`import bisect`）                                           | C++（`<algorithm>`）                                                      |
| ------------------ | --------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| 第一个 ≥ x 的位置 | `bisect.bisect_left(a, x)`                                          | `lower_bound(a.begin(), a.end(), x)`                                      |
| 第一个 > x 的位置  | `bisect.bisect_right(a, x)`，也可写 `bisect.bisect(a, x)`         | `upper_bound(a.begin(), a.end(), x)`                                      |
| x 是否出现         | `i = bisect.bisect_left(a, x)`，再判断 `i < len(a) and a[i] == x` | `binary_search(a.begin(), a.end(), x)`                                    |
| x 出现的次数       | `bisect.bisect_right(a, x) - bisect.bisect_left(a, x)`              | `upper_bound(a.begin(), a.end(), x) - lower_bound(a.begin(), a.end(), x)` |

Python 返回下标，C++ 返回迭代器。对于 `vector`，可以通过 `it - a.begin()` 将迭代器转换为下标，通过 `*it` 获取对应元素。拿到尾后位置（`len(a)` 或 `a.end()`）说明已经到头了，不能再取值。

**特别注意 C++ 的迭代器失效问题。** 迭代器可以近似理解为指向容器中某个元素的指针。当容器发生插入、删除、扩容等操作时，原来的迭代器可能失效，继续使用失效的迭代器会导致未定义行为。

| `vector` 操作 | 迭代器失效情况                                         |
| --------------- | ------------------------------------------------------ |
| `a[i] = x`    | 不失效                                                 |
| `push_back()` | 如果发生扩容，全部失效；否则仅原 `end()` 失效        |
| `insert()`    | 如果发生扩容，全部失效；否则插入位置及之后的迭代器失效 |
| `erase()`     | 删除位置及之后的迭代器失效                             |
| `clear()`     | 全部失效                                               |
| `sort()`      | 不失效，但指向位置上的元素值可能改变                   |

因此，竞赛中如果修改了 `vector` 的结构，建议重新获取迭代器，不要直接使用之前保存的迭代器。相比之下，`map`、`set` 等有序关联容器插入元素不会导致原迭代器失效，删除元素也只会使被删除元素对应的迭代器失效。

Python 的 `bisect` 返回的是普通整数，不存在迭代器失效的问题，但修改列表后，原下标对应的元素以及二分查找结果也可能发生变化。

另外，`bisect`、`lower_bound` 和 `upper_bound` 用于有序数组时，时间复杂度均为 $O(\log n)$。对于 C++ 的 `map`、`set` 等容器，应优先使用其自带的 `a.lower_bound(x)` 和 `a.upper_bound(x)`，而不是 `<algorithm>` 中的通用版本，否则可能因为迭代器移动产生 $O(n)$ 的时间开销。

### 4. 最值与第 k 小

下面假设数组 `a` 非空。

| 想找什么           | Python                 | C++                                                                        |
| ------------------ | ---------------------- | -------------------------------------------------------------------------- |
| 最小值 / 最大值    | `min(a)`、`max(a)` | `*min_element(a.begin(), a.end())`、`*max_element(a.begin(), a.end())` |
| 第一个最大值的下标 | `a.index(max(a))`    | `max_element(a.begin(), a.end()) - a.begin()`                            |

要找第 `k` 小（`k` 从 1 开始，范围为 `1` 到数组长度），py 可以用 `sorted(a)[k - 1]`，C++也可以这么干，复杂度为$O(nlogn)$。不过C++ 也可以使用 `nth_element` ，它会改动原数组，调用后，第 `k` 小的值就在 `a[k - 1]`，但是两边各自的顺序没有保证，平均时间复杂度为 $O(n)$。

```c++
#include <bits/stdc++.h>
using namespace std;

int main() {
    vector<int> a = {3, 1, 4, 1, 5};
    int k = 3;
    nth_element(a.begin(), a.begin() + k - 1, a.end());
    cout << a[k - 1] << '\n';  // 3
}
```

### 5. 快速求和与前缀和

约定 `pre[0] = 0`，`pre[i]` 表示前 `i` 个数的和。这样半开区间 `[l, r)` 的和两边都写成 `pre[r] - pre[l]`。

| 功能     | Python                                                                  | C++（`<numeric>`）                                                                             |
| -------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 整段求和 | `sum(a)`                                                              | `accumulate(a.begin(), a.end(), 0LL)`                                                          |
| 前缀和   | `from itertools import accumulate`<br />`pre = [0, *accumulate(a)]` | `partial_sum` 的累加类型取决于输入元素。要累加成 `long long`，输入也用 `long long`，见下面 |

```c++
#include <bits/stdc++.h>
using namespace std;

int main() {
    vector<long long> a = {3, 1, 4};
    vector<long long> pre(a.size() + 1);
    partial_sum(a.begin(), a.end(), pre.begin() + 1); // 0 3 4 8
    cout << pre[3] - pre[1] << '\n'; // a[1] + a[2] = 5
}
```

## 五、数学

### 1. 常用数学函数

| 功能                    | Python                                                                                                          | C++                                                      |
| ----------------------- | --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| 数学库                  | `import math`                                                                                                 | `<cmath>`                                              |
| 最大公约数 / 最小公倍数 | `math.gcd(a, b)`、`math.lcm(a, b)`（`lcm` 需要 Python 3.9+）                                              | `gcd(a, b)`、`lcm(a, b)`（C++17，`<numeric>`）     |
| 平方根（sqrt）          | `math.sqrt(x)`，如 `math.sqrt(9)` 得 `3.0`。非负整数向下取整用 `math.isqrt(x)`                          | `sqrt(x)`，如 `sqrt(9.0)` 得 `3.0`                 |
| 乘方（x 的 k 次方）     | `x ** k` 或 `pow(x, k)`，如 `2 ** 5` 得 `32`                                                            | `pow(x, k)` 做浮点幂运算，如 `pow(2, 5)` 得 `32.0` |
| 整数模幂                | `pow(x, k, mod)`                                                                                              | 无，自己写整数快速幂                                     |
| 组合数                  | `math.comb(n, k)`，从 `n` 个里选 `k` 个                                                                   | 无，都C++了，直接线性推                                  |
| 浮点精度                | `float` 精度不够时可以注射血清：`from decimal import Decimal, getcontext`，再设 `getcontext().prec = 200` | `double` / `long double`                             |

`Decimal("0.1")` 从十进制字符串开始算；写 `Decimal(0.1)` 会把二进制浮点数已有的误差一起带进来。这里的 200 是运算的有效数字位数。py的float精度等同于C++的double精度。

### 2. 角度与弧度

`sin`、`cos`、`asin`、`acos` 都用弧度。Python 有 `math.radians` / `math.degrees`（这俩其实不好用，因为不直观，不如自己处理），C++ 可以自己乘 $\pi/180$ 或 $180/\pi$。

acos 还有 asin 的精度需要注意。如果理论上属于 `[-1, 1]` 的值因为浮点误差跑出去一点，C++ 可以先用 `clamp(x, -1.0, 1.0)` 再算。

### 3. 位运算与进制转换

**进制转换**

| 功能           | Python        | GNU C++17                     |
| -------------- | ------------- | ----------------------------- |
| 二进制转整数   | `int(s, 2)` | `stoll(s, nullptr, 2)`      |
| k 进制转整数   | `int(s, k)` | `stoll(s, nullptr, k)`      |
| 整数转二进制   | `bin(x)`    | `bitset<64>(x).to_string()` |
| 整数转八进制   | `oct(x)`    | `cout << oct << x;`         |
| 整数转十六进制 | `hex(x)`    | `cout << hex << x;`         |

Python 的 `bin(10)` 返回 `"0b1010"`，`oct(10)` 返回 `"0o12"`，`hex(10)` 返回 `"0xa"`。对于非负整数，可以直接用 `bin(x)[2:]` 去掉进制前缀。C++ 的 `bitset<64>` 则会在高位自动补零。

**基本位运算**

设 `x = 10`（1010），`y = 6`（0110），两种语言的位运算符写法相同。

| 操作     | 写法       | 结果              |
| -------- | ---------- | ----------------- |
| 按位与   | `x & y`  | 2                 |
| 按位或   | `x \| y`  | 14                |
| 按位异或 | `x ^ y`  | 12                |
| 按位取反 | `~x`     | -11（有符号整数） |
| 左移     | `x << 1` | 20                |
| 右移     | `x >> 1` | 5                 |

注意，`^` 是异或，不是乘方。

#### 赛时常用操作

以下 Python 示例用非负整数，C++ 的 64 位状态用 `uint64_t x`。最低位的下标为 0。

| 功能                   | Python                        | GNU C++17                   |
| ---------------------- | ----------------------------- | --------------------------- |
| 判断奇偶               | `x & 1`                     | `x & 1`                   |
| 读取第 k 位            | `(x >> k) & 1`              | `(x >> k) & 1`            |
| 第 k 位置 1            | `x \|= 1 << k`               | `x \|= 1ULL << k`          |
| 第 k 位清零            | `x &= ~(1 << k)`            | `x &= ~(1ULL << k)`       |
| 翻转第 k 位            | `x ^= 1 << k`               | `x ^= 1ULL << k`          |
| 取最低位的 1（lowbit） | `x & -x`                    | `x & -x`                  |
| 去掉最低位的 1         | `x & (x - 1)`               | `x & (x - 1)`             |
| 统计 1 的数量          | `x.bit_count()`             | `__builtin_popcountll(x)` |
| 二进制长度             | `x.bit_length()`            | `x ? __lg(x) + 1 : 0`     |
| 最高位 1 的下标        | `x.bit_length() - 1`        | `__lg(x)`                 |
| 最低位 1 的下标        | `(x & -x).bit_length() - 1` | `__builtin_ctzll(x)`      |
| 低 k 位全为 1          | `(1 << k) - 1`              | `(1ULL << k) - 1`         |

注意：

- `bit_count()` 需要 Python 3.10+，老版本可以用 `bin(x).count('1')`。
- C++ 的 `__lg(x)` 和 `__builtin_ctzll(x)` 不能传入 0。
- C++ 的 64 位掩码用 `1ULL << k`，移位量满足 `0 <= k < 64`。低 64 位全为 1 时直接用 `UINT64_MAX`。
- 位运算和比较运算混用时记得加括号，例如 `(x & 1) == 0`。
- C++ 固定宽度整数的基本位运算复杂度为 $O(1)$，Python 支持任意精度整数，所以大整数的位运算复杂度与其二进制长度有关。

## 六、DEBUG

对于 py，直接 print 就行了。怕调试信息混进题目输出，就用 `import sys`，再写 `print(a, file=sys.stderr)`。

对于 C++，直接老老实实cout吧，或者在调试的时候看。平时训练可以使用以下代码：

```c++
#define debug(args...) println(cerr, "{} = {}", #args, tuple(args))
```

但是它其实刚需C++23，比赛环境未必满足，所以只能平时训练用。
