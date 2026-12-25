// Exhaustive float32 ULP certification of diffwarp's ARM64 NEON math primitives
// (src/diffwarp/_kernels/neon_math.h) against IEEE-754 float64 reference implementations.
//
// Sweeps EVERY SINGLE float32 bit pattern in the operating range:
//   - exp(z), expm1(z), phi1(z), psi(z): z in [-80, 80] and extended [-200, -80)
//   - log1p(u), lam(u), gamma(u):        u in (-1, 1e20]
//
// Compile WITHOUT -ffast-math:
//   clang++ -O3 -ffp-contract=off -std=c++17 benchmarks/certify_neon_f32.cpp -o certify_neon_f32 -lpthread
#include "../src/diffwarp/_kernels/neon_math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static inline uint32_t f2u(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}
static inline float u2f(uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
static inline int64_t f32_to_ordered(float x) {
    int32_t i;
    std::memcpy(&i, &x, 4);
    return (i < 0) ? (int64_t(0x80000000u) - int64_t(i)) : int64_t(i);
}
static inline uint64_t ulp_dist(float got, double ref_d) {
    float ref = (float)ref_d;
    if (std::isnan(got) || std::isnan(ref)) return UINT64_MAX;
    if (std::isinf(got) && std::isinf(ref) && (got > 0) == (ref > 0)) return 0;
    if (std::isinf(got) != std::isinf(ref)) return UINT64_MAX;
    if (got == 0.0f && ref == 0.0f) return 0;
    int64_t a = f32_to_ordered(got);
    int64_t b = f32_to_ordered(ref);
    return (uint64_t)(a >= b ? a - b : b - a);
}

struct Stat {
    uint64_t count = 0;
    uint64_t max_ulp = 0;
    uint64_t gt1_count = 0;
    uint64_t gt2_count = 0;
    float worst_x = 0.0f;
    float worst_got = 0.0f;
    double worst_ref = 0.0;

    void merge(const Stat& o) {
        count += o.count;
        gt1_count += o.gt1_count;
        gt2_count += o.gt2_count;
        if (o.max_ulp > max_ulp) {
            max_ulp = o.max_ulp;
            worst_x = o.worst_x;
            worst_got = o.worst_got;
            worst_ref = o.worst_ref;
        }
    }
    void update(float x, float got, double ref) {
        count++;
        uint64_t u = ulp_dist(got, ref);
        if (u > 1) gt1_count++;
        if (u > 2) gt2_count++;
        if (u > max_ulp) {
            max_ulp = u;
            worst_x = x;
            worst_got = got;
            worst_ref = ref;
        }
    }
};

static double ref_phi1(double z) {
    if (std::fabs(z) < 1e-6) return 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)));
    return std::expm1(z) / z;
}
static double ref_psi(double z) {
    if (std::fabs(z) < 1e-4) return 0.5 + z * (1.0 / 3.0 + z * (1.0 / 8.0 + z * (1.0 / 30.0 + z / 144.0)));
    return (z * std::exp(z) - std::expm1(z)) / (z * z);
}
static double ref_lam(double u) {
    if (std::fabs(u) < 1e-6) return 1.0 + u * (-0.5 + u * (1.0 / 3.0 + u * (-0.25 + u * 0.2)));
    return std::log1p(u) / u;
}
static double ref_gamma(double u) {
    if (std::fabs(u) < 1e-4) return 0.5 + u * (-1.0 / 6.0 + u * (1.0 / 12.0 + u * (-1.0 / 20.0 + u / 30.0)));
    return ((1.0 + u) * std::log1p(u) - u) / (u * u);
}

static void print_stat(const char* name, const char* range, const Stat& s) {
    printf("%-18s %-14s count=%12llu  max_ulp=%2llu  >1ulp=%9llu  >2ulp=%6llu  worst_x=%.9g (got=%.9g ref=%.12g)\n",
           name, range, (unsigned long long)s.count, (unsigned long long)s.max_ulp,
           (unsigned long long)s.gt1_count, (unsigned long long)s.gt2_count,
           s.worst_x, s.worst_got, s.worst_ref);
}

int main() {
    const int n_threads = std::max(1u, std::thread::hardware_concurrency());
    printf("Exhaustive float32 ULP certification of diffwarp/_kernels/neon_math.h (no -ffast-math)\n");

    // 1. Exhaustive sweep for exp, expm1, phi1, psi over z in [-80, 80]
    {
        const uint32_t hi_pos = f2u(80.0f);
        std::vector<Stat> s_exp(n_threads), s_expm1(n_threads), s_phi1(n_threads), s_phi1_b(n_threads), s_psi(n_threads);
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&, t]() {
                uint64_t total_per_sign = uint64_t(hi_pos) + 1;
                uint64_t chunk = (total_per_sign + n_threads - 1) / n_threads;
                uint64_t lo = uint64_t(t) * chunk;
                uint64_t hi = std::min(total_per_sign, lo + chunk);
                for (int sign = 0; sign < 2; ++sign) {
                    uint32_t sign_bit = sign ? 0x80000000u : 0u;
                    float buf[4];
                    for (uint64_t idx = lo; idx < hi; idx += 4) {
                        int n = (int)std::min<uint64_t>(4, hi - idx);
                        for (int j = 0; j < n; ++j) buf[j] = u2f(sign_bit | uint32_t(idx + j));
                        for (int j = n; j < 4; ++j) buf[j] = 0.0f;
                        float32x4_t zv = vld1q_f32(buf);
                        float32x4_t phi_fwd = diffwarp::neon::phi1_f32(zv);
                        float32x4_t ez, em1, r, q;
                        uint32x4_t kz;
                        diffwarp::neon::exp_expm1_core(zv, ez, em1, r, q, kz);
                        float32x4_t ez_b, phi_b, psi_b;
                        diffwarp::neon::exp_phi1_psi_f32(zv, ez_b, phi_b, psi_b);
                        float a_exp[4], a_em1[4], a_phi[4], a_phib[4], a_psi[4];
                        vst1q_f32(a_exp, ez);
                        vst1q_f32(a_em1, em1);
                        vst1q_f32(a_phi, phi_fwd);
                        vst1q_f32(a_phib, phi_b);
                        vst1q_f32(a_psi, psi_b);
                        for (int j = 0; j < n; ++j) {
                            float x = buf[j];
                            double xd = (double)x;
                            s_exp[t].update(x, a_exp[j], std::exp(xd));
                            s_expm1[t].update(x, a_em1[j], std::expm1(xd));
                            double rp = ref_phi1(xd);
                            s_phi1[t].update(x, a_phi[j], rp);
                            s_phi1_b[t].update(x, a_phib[j], rp);
                            s_psi[t].update(x, a_psi[j], ref_psi(xd));
                        }
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
        Stat exp_all, em1_all, phi_all, phib_all, psi_all;
        for (int t = 0; t < n_threads; ++t) {
            exp_all.merge(s_exp[t]);
            em1_all.merge(s_expm1[t]);
            phi_all.merge(s_phi1[t]);
            phib_all.merge(s_phi1_b[t]);
            psi_all.merge(s_psi[t]);
        }
        print_stat("neon_exp_f32",      "[-80, 80]", exp_all);
        print_stat("neon_expm1_f32",    "[-80, 80]", em1_all);
        print_stat("neon_phi1_f32",     "[-80, 80]", phi_all);
        print_stat("neon_phi1_bwd_f32", "[-80, 80]", phib_all);
        print_stat("neon_psi_f32",      "[-80, 80]", psi_all);
    }

    // 2. Exhaustive sweep for log1p, lam, gamma over u in (-1, 1e20]
    {
        const uint32_t neg_max = f2u(-1.0f) - 1;
        const uint32_t neg_count_m1 = neg_max - 0x80000000u;
        const uint32_t pos_max = f2u(1e20f);
        std::vector<Stat> s_log1p(n_threads), s_lam(n_threads), s_gamma(n_threads);
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) {
            ts.emplace_back([&, t]() {
                auto sweep = [&](uint32_t sign_bit, uint64_t total) {
                    uint64_t chunk = (total + n_threads - 1) / n_threads;
                    uint64_t lo = uint64_t(t) * chunk;
                    uint64_t hi = std::min(total, lo + chunk);
                    float buf[4];
                    for (uint64_t idx = lo; idx < hi; idx += 4) {
                        int n = (int)std::min<uint64_t>(4, hi - idx);
                        for (int j = 0; j < n; ++j) buf[j] = u2f(sign_bit | uint32_t(idx + j));
                        for (int j = n; j < 4; ++j) buf[j] = 0.0f;
                        float32x4_t uv = vld1q_f32(buf);
                        float32x4_t l1p, lm, lhi, llo;
                        diffwarp::neon::log1p_lam_f32(uv, l1p, lm, &lhi, &llo);
                        float32x4_t gm = diffwarp::neon::gamma_f32(uv, l1p, lhi, llo);
                        float a_l1p[4], a_lm[4], a_gm[4];
                        vst1q_f32(a_l1p, l1p);
                        vst1q_f32(a_lm, lm);
                        vst1q_f32(a_gm, gm);
                        for (int j = 0; j < n; ++j) {
                            float u = buf[j];
                            double ud = (double)u;
                            s_log1p[t].update(u, a_l1p[j], std::log1p(ud));
                            s_lam[t].update(u, a_lm[j], ref_lam(ud));
                            s_gamma[t].update(u, a_gm[j], ref_gamma(ud));
                        }
                    }
                };
                sweep(0x80000000u, uint64_t(neg_count_m1) + 1);
                sweep(0x00000000u, uint64_t(pos_max) + 1);
            });
        }
        for (auto& th : ts) th.join();
        Stat l1p_all, lm_all, gm_all;
        for (int t = 0; t < n_threads; ++t) {
            l1p_all.merge(s_log1p[t]);
            lm_all.merge(s_lam[t]);
            gm_all.merge(s_gamma[t]);
        }
        print_stat("neon_log1p_f32",    "(-1, 1e20]", l1p_all);
        print_stat("neon_lam_f32",      "(-1, 1e20]", lm_all);
        print_stat("neon_gamma_f32",    "(-1, 1e20]", gm_all);
    }

    // 3. Extended negative z in [-200, -80)
    {
        const uint32_t lo_neg = f2u(-80.0f) + 1;
        const uint32_t hi_neg = f2u(-200.0f);
        Stat s_exp, s_em1, s_phi, s_psi;
        float buf[4];
        for (uint32_t u = lo_neg; u <= hi_neg; u += 4) {
            int n = (int)std::min<uint32_t>(4, hi_neg - u + 1);
            for (int j = 0; j < n; ++j) buf[j] = u2f(u + j);
            for (int j = n; j < 4; ++j) buf[j] = -80.0f;
            float32x4_t zv = vld1q_f32(buf);
            float32x4_t phi_fwd = diffwarp::neon::phi1_f32(zv);
            float32x4_t ez, em1, r, q;
            uint32x4_t kz;
            diffwarp::neon::exp_expm1_core(zv, ez, em1, r, q, kz);
            float32x4_t ez_b, phi_b, psi_b;
            diffwarp::neon::exp_phi1_psi_f32(zv, ez_b, phi_b, psi_b);
            float a_exp[4], a_em1[4], a_phi[4], a_psi[4];
            vst1q_f32(a_exp, ez);
            vst1q_f32(a_em1, em1);
            vst1q_f32(a_phi, phi_fwd);
            vst1q_f32(a_psi, psi_b);
            for (int j = 0; j < n; ++j) {
                float x = buf[j];
                double xd = (double)x;
                s_exp.update(x, a_exp[j], std::exp(xd));
                s_em1.update(x, a_em1[j], std::expm1(xd));
                s_phi.update(x, a_phi[j], ref_phi1(xd));
                s_psi.update(x, a_psi[j], ref_psi(xd));
            }
        }
        print_stat("neon_exp_ext",      "[-200, -80)", s_exp);
        print_stat("neon_expm1_ext",    "[-200, -80)", s_em1);
        print_stat("neon_phi1_ext",     "[-200, -80)", s_phi);
        print_stat("neon_psi_ext",      "[-200, -80)", s_psi);
    }

    return 0;
}
