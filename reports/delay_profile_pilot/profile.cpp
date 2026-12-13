// Fixed-window A2 profile bounds. Input: M, cutoff, tolerance, then M complex samples.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

using Point = std::array<double, 3>;
struct Sample { double re, im; };
struct Box {
    Point lo{}, hi{};
    std::array<double, 8> values{};
    double upper = 0;
    int axis = 0;
    bool operator<(const Box& other) const { return upper < other.upper; }
};

double viterbi(const std::vector<Sample>& z, double a, double b, double beta) {
    double v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    double best = 0;
    for (auto [re, im] : z) {
        const double u = 2*(a*re+b*im), v = 2*(a*im-b*re);
        const double jump = best-beta;
        v0 = std::max(v0, jump)+u;
        v1 = std::max(v1, jump)+v;
        v2 = std::max(v2, jump)-u;
        v3 = std::max(v3, jump)-v;
        best = std::max(std::max(v0,v1), std::max(v2,v3));
    }
    return best - z.size()*(a*a+b*b) - (z.size()-1)*std::log1p(3*std::exp(-beta));
}

// Multilinear interpolation of the convex DP envelope, with curvature errors.
void bound(Box& box, int m) {
    const auto square = [](double x) { return x*x; };
    const double p = std::min(.5, 3/(3+std::exp(box.lo[2])));
    const Point errors = {m*square(box.hi[0]-box.lo[0])/4,
                          m*square(box.hi[1]-box.lo[1])/4,
                          (m-1)*p*(1-p)*square(box.hi[2]-box.lo[2])/8};
    box.upper = *std::max_element(box.values.begin(),box.values.end())
                + errors[0]+errors[1]+errors[2];
    box.axis = std::max_element(errors.begin(),errors.end())-errors.begin();
}

void solve(const std::vector<Sample>& z, double cutoff, double tolerance, bool parameters) {
    const int m = z.size();
    double radius = 0;
    for (auto [re,im] : z) radius += std::hypot(re,im);
    radius /= m;
    Box root;
    root.hi = {radius, radius, std::log(3*(2*m-3))};
    double lower = -INFINITY;
    Point best{};
    int calls = 0;
    auto evaluate = [&](Box& box, int i) {
        Point point = {(i&1 ? box.hi : box.lo)[0], (i&2 ? box.hi : box.lo)[1],
                       (i&4 ? box.hi : box.lo)[2]};
        box.values[i] = viterbi(z, point[0], point[1], point[2]);
        if (box.values[i] > lower) {
            best = point;
            lower = box.values[i];
        }
        ++calls;
    };
    for (int i=0; i<8; ++i) evaluate(root, i);
    bound(root, m);
    std::priority_queue<Box> queue;
    queue.push(root);
    while (queue.top().upper >= cutoff && queue.top().upper > lower+tolerance) {
        Box left = queue.top();
        queue.pop();
        Box right = left;
        const int axis = left.axis, bit = 1 << axis;
        left.hi[axis] = right.lo[axis] = (left.lo[axis]+left.hi[axis])/2;
        for (int i=0; i<8; ++i) {
            if (i & bit) {
                evaluate(left, i);
                right.values[i-bit] = left.values[i];
            }
        }
        bound(left,m);
        bound(right,m);
        queue.push(left);
        queue.push(right);
    }
    std::cout << lower << ' ' << std::max(lower,queue.top().upper) << ' ' << calls;
    if (parameters) {
        for (double coordinate : best) std::cout << ' ' << coordinate;
    }
    std::cout << '\n';
}

int main(int argc, char** argv) {
    const bool parameters = argc == 2 && std::string(argv[1]) == "--parameters";
    if (argc > 1 && !parameters) return 1;
    int m;
    double cutoff, tolerance;
    std::cout << std::setprecision(17);
    while (std::cin >> m >> cutoff >> tolerance) {
        if (m<2 || tolerance<1e-10) return 1;
        std::vector<Sample> z(m);
        for (auto& s : z) if (!(std::cin >> s.re >> s.im)) return 1;
        solve(z,cutoff,tolerance,parameters);
    }
    return std::cin.eof() ? 0 : 1;
}
