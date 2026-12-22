#pragma once
/* The dynamics of links 1-4 of the WAM, linear in their parameters, as a 4 x 30 matrix stored by rows:
 * torque = W beta. Every joint has its 22 rigid-body columns split up by two friction columns: 1, 10, 19, 28
 * are the joints' velocities and 2, 11, 20, 29 their signs, smoothed: tanh(100 dq). The rest are the independent columns of the
 * recursive Newton-Euler equations; wam_sim/regressor.py is the same in Python and tests/test_identity.py
 * compares the two. Units: rad, s, kg, m, N m. No dependencies.
 */
#include <cmath>

namespace wam_regressor {
struct V3 { double x, y, z; };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(double s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
}  // namespace wam_regressor

inline void calculate_W(const double q[4], const double dq[4], const double ddq[4], double W[120]) {
    using namespace wam_regressor;
    static const double SA[4] = {-1, 1, -1, 1}, A[4] = {0, 0, 0.045, -0.045}, D[4] = {0, 0, 0.55, 0};  // DH; cos(alpha) = 0
    static const int BASE[22] = {3, 10, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 24, 26, 28, 30, 31, 32, 33, 34, 36, 38};
    static const int COL[22] = {0, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27};
    static const int PAIR[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
    double Y[4][40] = {{0}};
    V3 R[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // the frame's axes in the base
    V3 o = {0, 0, 0}, w = {0, 0, 0}, dw = {0, 0, 0}, acc = {0, 0, 9.81}, axis[4], origin[4];
    for (int i = 0; i < 4; ++i) {
        const V3 z = R[2];
        axis[i] = z;
        origin[i] = o;
        dw = dw + ddq[i] * z + dq[i] * cross(w, z);
        w = w + dq[i] * z;
        const double c = std::cos(q[i]), s = std::sin(q[i]);
        const V3 x = c * R[0] + s * R[1], y = SA[i] * z, up = SA[i] * (s * R[0] - c * R[1]);
        const V3 step = A[i] * x + D[i] * z;
        R[0] = x; R[1] = y; R[2] = up;
        o = o + step;
        acc = acc + cross(dw, step) + cross(w, cross(w, step));
        const double wl[3] = {dot(R[0], w), dot(R[1], w), dot(R[2], w)}, dl[3] = {dot(R[0], dw), dot(R[1], dw), dot(R[2], dw)};
        V3 f[10], m[10];
        for (int k = 0; k < 6; ++k) {
            const int r = PAIR[k][0], t = PAIR[k][1];
            double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
            a[r] = dl[t]; b[r] = wl[t];
            a[t] = dl[r]; b[t] = wl[r];
            const V3 n = V3{a[0], a[1], a[2]} + cross(V3{wl[0], wl[1], wl[2]}, V3{b[0], b[1], b[2]});
            f[k] = V3{0, 0, 0};
            m[k] = n.x * R[0] + n.y * R[1] + n.z * R[2];
        }
        for (int k = 0; k < 3; ++k) {
            f[6 + k] = cross(dw, R[k]) + cross(w, cross(w, R[k]));
            m[6 + k] = cross(R[k], acc);
        }
        f[9] = acc;
        m[9] = V3{0, 0, 0};
        for (int j = 0; j <= i; ++j)
            for (int k = 0; k < 10; ++k) Y[j][10 * i + k] = dot(axis[j], m[k] + cross(o - origin[j], f[k]));
    }
    for (int j = 0; j < 4; ++j) {
        for (int c = 0; c < 30; ++c) W[30 * j + c] = 0;
        for (int k = 0; k < 22; ++k) W[30 * j + COL[k]] = Y[j][BASE[k]];
        W[30 * j + 9 * j + 1] = dq[j];
        W[30 * j + 9 * j + 2] = std::tanh(100.0 * dq[j]);
    }
}
