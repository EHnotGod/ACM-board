/*EHnotgod————
..............#######.....#.....#..............
..............#...........#.....#..............
..............#######.....#######..............
..............#...........#.....#..............
..............#######.....#.....#..............
*/

// 1.头文件(EH:?这也能算第一点?)
#include <bits/stdc++.h>
using namespace std;
#define endl "\n"
#define int long long
constexpr double PI = std::numbers::pi;
#define range(i, a, b) for (int i = (a); i < (b); ++i)
typedef long double T;
#define debug(args...) println(cerr, "{} = {}", #args, tuple(args))

// 2.1 点
// 2.1.1基本定义
struct pt{
    T x, y;
    pt operator+(pt p){return{x+p.x, y+p.y};}
    pt operator-(pt p){return{x-p.x, y-p.y};}
    pt operator*(T d){return{x*d, y*d};}
    pt operator/(T d){return{x/d, y/d};} //注意不能除以0
    bool operator<(const pt& a) const {
    if (x != a.x) return x < a.x;
        return y < a.y;
    }
    bool operator==(const pt& other) const { return x == other.x && y == other.y; }
    bool operator!=(const pt& other) const { return !(*this == other); }
};
template<>
struct std::formatter<pt> {
    constexpr auto parse(auto& c) { return c.begin(); }
    auto format(const pt& p, auto& c) const {
        return std::format_to(c.out(), "({}, {})", p.x, p.y);
    }
};
T sq(pt p) {return p.x*p.x+ p.y*p.y;}
T absv(pt p){return sqrtl(sq(p));}

int sgn(T x){return(T(0)< x)-(x <T(0));}
// 2.1.3基本变换：平移
pt translate(pt v, pt p){
    return p + v;
}
// 2.1.4基本变换：缩放
pt scale(pt c,T factor, pt p){
    return c +(p - c)* factor;
}
// 2.1.5基本变换：旋转（逆时针）
pt rot(pt p,T a){
    return{p.x*cosl(a)- p.y*sinl(a), p.x*sinl(a)+ p.y*cosl(a)};}
pt perp(pt p){
    return{-p.y, p.x};
}
// 2.1.6 点积
T dot(pt v, pt w){
    return v.x* w.x+ v.y* w.y;
}
bool isPerp(pt v, pt w){
    return dot(v, w)==0;
}
// 2.1.7 叉积
T cross(pt v, pt w){return v.x* w.y- v.y* w.x;}
T angle(pt v, pt w){
    return abs(atan2(cross(v, w), dot(v, w)));
}
T orient(pt a, pt b, pt c){return cross(b - a, c - a);}
bool inAngle(pt a, pt b, pt c, pt p){
    if(orient(a, b, c)<0)swap(b, c);
    return orient(a, b, p)>=0&&orient(a, c, p)<=0;
}
T orientedAngle(pt a, pt b, pt c){
    if(orient(a, b, c)>=0){return angle(b - a, c - a);}
    else{return 2* PI -angle(b - a, c - a);
}
}
// 2.1.8 极角排序
bool half(pt p){
    return p.y>0||(p.y==0&& p.x<0);
}
void polarSort(vector<pt>&v){
    sort(v.begin(), v.end(),[](pt v, pt w){
        return make_tuple(half(v),0,sq(v))<
            make_tuple(half(w),cross(v,w),sq(w));
    });
}

// 2.2 直线
// 2.2.1 基本定义
struct line{
    pt v; T c;
    line(pt v, T c):v(v),c(c){} // 点斜式
    line(T a, T b, T c):v({b,-a}),c(c){} // 标准式(ax+by+c=0)
    line(pt p, pt q):v(q-p),c(cross(v,p)){} // 两点式
};
// 2.2.2点与直线的位置关系
T side(line ln, pt p){
    return cross(ln.v, p)- ln.c;}
// 2.2.3点到直线的距离
T dist(line ln, pt p){return abs(side(ln, p))/absv(ln.v);}
// 2.2.4过一点的垂线
line perpThrough(line ln, pt p){return{p, p +perp(ln.v)};}
// 2.2.5沿直线排序
bool cmpProj(line ln, pt p, pt q){return dot(ln.v, p)<dot(ln.v, q);}
// 2.2.6沿指定方向平移
line translate(line ln, pt t){return{ln.v, ln.c +cross(ln.v, t)};}
// 2.2.7直线交点
bool inter(line l1, line l2, pt &out){
    T d =cross(l1.v, l2.v); if(d == 0)return false;
    out =(l2.v* l1.c- l1.v* l2.c)/ d;
    return true;
}
// 2.2.8正交投影与反射
pt proj(line ln, pt p){return p -perp(ln.v)*side(ln, p)/sq(ln.v);}
pt refl(line ln, pt p){return p -perp(ln.v)*2*side(ln, p)/sq(ln.v);}
// 2.2.9点到直线的平方距离
T sqDist(line ln, pt p) {
    return side(ln, p) * side(ln, p) / sq(ln.v);
}
// 2.3 线段
// 2.3.0 定义?没有定义，线段不TM就两个点吗
// 2.3.1点在线段为直径的圆上
bool inDisk(pt a, pt b, pt p){return dot(a - p, b - p)<=0;}
// 2.3.2点在线段上
bool onSegment(pt a, pt b, pt p){
    return orient(a, b, p)==0 && inDisk(a, b, p);
}
// 2.3.3线段与线段交点
bool properInter(pt a, pt b, pt c, pt d, pt &out){
    T oa =orient(c, d, a), ob =orient(c, d, b),
      oc =orient(a, b, c), od =orient(a, b, d);
    if(oa * ob <0&& oc * od <0){
        out =(a * ob - b * oa)/(ob - oa);
        return true;
    }
    return false;
}
set<pt>inters(pt a, pt b, pt c, pt d){
  pt out;
  if(properInter(a, b, c, d, out))return{out};
  set<pt> s;
  if(onSegment(c, d, a)) s.insert(a);
  if(onSegment(c, d, b)) s.insert(b);
  if(onSegment(a, b, c)) s.insert(c);
  if(onSegment(a, b, d)) s.insert(d);
  return s;
}// 如果|s|=1则只有一个交点；如果|s|=2则说明相交的区域是一条线段，并且中存的是其他两个端点

// 2.3.4点到线段的距离
T segPoint(pt a, pt b, pt p){
    if(a != b){
        line l(a, b);
        if(cmpProj(l, a, p)&& cmpProj(l, p, b))
            return dist(l, p);
        return min(absv(p - a),absv(p - b));
    }
    return absv(p - a);
}

// 2.3.5线段到线段的距离
T segSeg(pt a, pt b, pt c, pt d){
  pt dummy;
  if(properInter(a, b, c, d, dummy))return 0;
  return min({segPoint(a, b, c),segPoint(a, b, d),
              segPoint(c, d, a),segPoint(c, d, b)});
}

// 2.4 多边形
// 2.4.1多边形面积
T areaPolygon(vector<pt>p){
    T area =0.0;
    for(int i =0, n = p.size(); i < n; i++){
        area +=cross(p[i], p[(i +1)% n]);
    }
    return abs(area)/2.0;
}
// 2.4.2 射线法：判断点是否在多边形内部
bool above(pt a, pt p){
    return p.y>= a.y;
}
bool crossesRay(pt a, pt p, pt q){
    return(above(a, q)-above(a, p))*
        orient(a, p, q)>0;
}
// 这个strict可以自己调控，如果 strict=true（默认值），点在边上返回 false。如果 strict=false，点在边上返回 true。
bool inPolygon(vector<pt>p, pt a, bool strict=true){
    int numCrossings =0;
    for(int i =0, n = p.size(); i < n; i++){
        if(onSegment(p[i], p[(i +1)% n], a))return!strict;
            numCrossings +=crossesRay(a, p[i], p[(i +1)% n]);
    }
    return numCrossings & 1;
}
// 2.4.3凸包
bool turn_left(pt a, pt b, pt c) {
    return sgn(cross(b - a, c - a)) > 0;
}
vector<pt> convex_hull(vector<pt> a) {
    if (a.size() <= 2) return a;
    pt base = *min_element(a.begin(), a.end());
    sort(a.begin(), a.end(), [&](auto u, auto v) {
        return make_tuple(half(u - base), 0, sq(u- base)) < make_tuple(half(u - base), cross(u - base, v - base), sq(v - base));
    });
    vector<pt> ret;
    for (auto i : a) {
        while (ret.size() > 1 && !turn_left(ret[ret.size() - 2], ret[ret.size() - 1], i))
            ret.pop_back();
        ret.push_back(i);
    }
    return ret;
}

// 2.4.4 CCW判点-严格判断点 p 是否在凸多边形 A（CCW）内部，但是A必须逆时针排列
bool pointInConvexStrict(const vector<pt>& A, const pt& p) {
    int n = (int)A.size();
    if (n < 3) return false;
    if (sgn(orient(A[0], A[1], p)) <= 0) return false;
    if (sgn(orient(A[0], A[n-1], p)) >= 0) return false;

    int l = 1, r = n - 1;
    while (r - l > 1) {
        int mid = (l + r) >> 1;
        if (sgn(orient(A[0], A[mid], p)) > 0) l = mid;
        else r = mid;
    }
    return sgn(orient(A[l], A[l+1], p)) > 0;
}

// 2.5圆
// 2.5.1 外接圆，返回的是外心！别问我为啥不返回半径，要算的话，自己逮个点算不就得了
pt circumCenter(pt a, pt b, pt c){
  b = b - a, c = c - a;
  return a +perp(b *sq(c)- c *sq(b))/cross(b, c)/2;
}

// 2.5.2圆与直线的交点
int circleLine(pt o,T r, line ln,pair<pt, pt>&out){
    T h2 = r * r - sqDist(ln, o);
    if(h2 >= 0){
        pt p = proj(ln, o);
        pt h = ln.v*sqrt(h2)/absv(ln.v);
        out = {p - h, p + h};
    }
    return 1+sgn(h2);
}

// 2.5.3圆与圆的交点
int circleCircle(pt o1,T r1, pt o2,T r2, pair<pt, pt>&out){
    pt d = o2 - o1;
    T d2 =sq(d);
    if(d2 == 0){
        return 0;
    }
    T pd =(d2 + r1 * r1 - r2 * r2)/2;
    T h2 = r1 * r1 - pd * pd / d2;
    if(h2 >=0){ pt p = o1 + d * pd / d2, h =perp(d)*sqrt(h2 / d2); out = {p - h, p + h};}
    return 1 + sgn(h2);
}
T getSum2(pt a, pt b, int flag){
    if (flag) return cross(a, b);
    else return cross(b, a);
}

T getSum(pt a, pt b, int flag){
    T x = dot(a, b);
    T y = flag ? cross(a, b) : cross(b, a);
    T z = y / (fabsl(x) + fabsl(y));
    return x >= 0 ? z : (y >= 0 ? 2 - z : -2 - z);
}
pt san(vector<pt>& con, pt st, pt q, int flag){
    int n = con.size(); // flag = 1：逆时针侧切线
    pt b = q + con[1] + con[n-1] - st * 3;
    auto f = [&](int i){return getSum(con[i] - st, b, flag);};
    int k = f(1) < f(n-1) ? 1 : -1;
    auto g = [&](int i){return f((i*k%n+n)%n);};
    int R = n-1, l = 1, r = R;
    if (g(R) >= g(0)){
        while (l < r){
            int m = (l+r)>>1;
            if (g(m) >= g(0)) r = m;
            else l = m+1;
        }
        R = l;
    }
    l = 0, r = R;
    while (l < r){
        int m = (l+r)>>1;
        if (g(m) <= g(m+1)) r = m;
        else l = m+1;
    }
    return con[(l*k%n+n)%n];
}
vector<pt> half_plane(vector<line> a) {
    const T eps = 1e-12L;
    for (auto &l : a) { T k = absv(l.v); l.v = l.v/k; l.c /= k; }
    sort(a.begin(), a.end(), [](line x, line y) {
        return half(x.v) != half(y.v) ? half(x.v) < half(y.v) : cross(x.v,y.v) > 0;
    });
    auto out = [&](line l, line x, line y) {
        pt p; return inter(x,y,p) && side(l,p) < -eps;
    };
    deque<line> q;
    for (line l : a) {
        while (q.size()>1 && out(l,q.back(),q[q.size()-2])) q.pop_back();
        while (q.size()>1 && out(l,q[0],q[1])) q.pop_front();
        if (!q.empty() && abs(cross(q.back().v,l.v)) < eps) {
            if (dot(q.back().v,l.v) < 0) return {};
            if (l.c <= q.back().c) continue;
            q.pop_back();
        }
        q.push_back(l);
    }
    while (q.size()>2 && out(q.front(),q.back(),q[q.size()-2])) q.pop_back();
    while (q.size()>2 && out(q.back(),q[0],q[1])) q.pop_front();
    vector<pt> res;
    if (q.size()<3) return res;
    for (int i=0; i<(int)q.size(); i++) {
        pt p; if (!inter(q[i],q[(i+1)%q.size()],p)) return {};
        res.push_back(p);
    }
    return res;
}
vector<pt> minkowski(vector<pt> a, vector<pt> b){
    auto init = [](vector<pt>& p){
        rotate(p.begin(), min_element(p.begin(), p.end(),
            [](pt a, pt b){return tie(a.y,a.x)<tie(b.y,b.x);}), p.end());
    };
    init(a); init(b);
    int n=a.size(), m=b.size(), i=0, j=0;
    vector<pt> res;
    while(i<n || j<m){
        res.push_back(a[i%n]+b[j%m]);
        T c=i==n?-1:j==m?1:cross(a[(i+1)%n]-a[i%n],b[(j+1)%m]-b[j%m]);
        if(c>=0) i++;
        if(c<=0) j++;
    }
    return res;
}
// 2.5.4 最小覆盖圆，返回 {圆心, 半径}
pair<pt,T> minCircle(vector<pt> a){
    if(a.empty()) return {{0,0},0};
    shuffle(a.begin(),a.end(),mt19937(114514));
    pt o=a[0]; T r=0;
    auto out=[&](pt p){return sq(p-o)>r;};
    for(int i=0;i<a.size();i++) if(out(a[i])){
        o=a[i]; r=0;
        for(int j=0;j<i;j++) if(out(a[j])){
            o=(a[i]+a[j])/2; r=sq(a[i]-o);
            for(int k=0;k<j;k++) if(out(a[k])){
                if(orient(a[i],a[j],a[k]))
                    o=circumCenter(a[i],a[j],a[k]);
                else o=sq(a[i]-a[k])>sq(a[j]-a[k])
                    ?(a[i]+a[k])/2:(a[j]+a[k])/2;
                r=max({sq(a[i]-o),sq(a[j]-o),sq(a[k]-o)});
            }
        }
    }
    return {o,sqrtl(r)};
}
// 快捷CV处
// vector<int> a(n, 0);
// vector<vector<int>> dp(n + 1, vector<int>(n + 1, 0));
void solve() {
    int n, m, a; cin >> n >> m >> a;

}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int T; T = 1;
    // cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
