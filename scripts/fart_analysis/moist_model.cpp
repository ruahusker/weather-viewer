// Experimental hydrostatic response to FART's same-launch provisional fields.
// Finite-volume transport in equal dry pressure fractions, bottom first.
// State is continuous in time. A column has fixed terrain and a fixed lid.
// Horizontal momentum is a perturbation on a staggered grid. Face winds use
// approximate upstream advection. No explicit ice microphysics.
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr float top = 250.f, g = 9.80665f, rd = 287.05f, lv = 2.5e6f, cp = 1004.f;
constexpr int max_layers = 32;
struct Layer {
    float theta, q, c, r, u, v;
};
struct Ref {
    float theta, q, u, v;
};
struct Point {
    float xx, yy, f, sponge;
};
struct Slope {
    float phi, tv, t0;
};
struct Index {
    int32_t e, w, s, n;
};
struct Flux {
    float e, w, s, n;
};
struct Record {
    float rain, condensed, evaporated, lift, cloud, falling, flux, external, water, remaining;
    float max_cfl, dp, velocity, light, heating, cape, plume, turn;
};
static_assert(sizeof(Record) == 72 && sizeof(Layer) == 24 && sizeof(Ref) == 16);
class Barrier {
    std::mutex m;
    std::condition_variable cv;
    int threads, arrived = 0, turn = 0;
    bool ok = true;
    bool last = true;

  public:
    explicit Barrier(int n) : threads(n) {}
    bool sync(bool fault) {
        std::unique_lock<std::mutex> lock(m);
        int before = turn;
        ok = ok && !fault;
        if (++arrived == threads) {
            arrived = 0;
            last = ok;
            ok = true;
            ++turn;

            cv.notify_all();
        } else
            cv.wait(lock, [&] { return turn != before; });
        return last;
    }
};
struct Tables {
    std::array<float, 5102> pi{};
    std::array<float, 2002> vapor{};
    Tables() {
        for (int k = 0; k < (int)pi.size(); ++k)
            pi[k] = std::pow((100.f + k * 0.25f) / 1000.f, rd / cp);
        for (int k = 0; k < (int)vapor.size(); ++k) {
            float c = 150.f + 0.1f * k - 273.15f;
            vapor[k] = 6.112f * std::exp(17.67f * c / (c + 243.5f));
        }
    }
};
const Tables table;
inline float lerp(float a, float b, float r) { return a + r * (b - a); }
inline float pos(float x) { return std::max(0.f, x); }
inline float pi(float p) {
    float a = std::clamp((p - 100.f) * 4, 0.f, 5100.f);
    int k = (int)a;
    return lerp(table.pi[k], table.pi[k + 1], a - k);
}
inline float sat(float t, float p) {
    float a = std::clamp((t - 150.f) * 10, 0.f, 2000.f);
    int k = (int)a;
    float e = lerp(table.vapor[k], table.vapor[k + 1], a - k);
    return 0.622f * e / std::max(1.f, p - 0.378f * e);
}
// Local water conservation. Liquid saturation adjustment accounts for the
// temperature change during phase exchange. Rain can evaporate after cloud
// liquid is exhausted. A separate pass handles sedimentation.
inline void exchange(Layer &a, float p, float ex, float dt, float mass, Record &d) {
    float t = a.theta * ex;
    float qs = sat(t, p);
    float change = (a.q - qs) / (1.f + (lv * lv / (cp * 461.5f)) * qs / (t * t));
    float cloud = std::clamp(change, -a.c, a.q);
    // Limit evaporation by both the saturation deficit and available drops.
    float dry = std::clamp(1.f - a.q / qs, 0.f, 1.f);
    float evap = std::min(pos(cloud - change), a.r * std::min(1.f, dt * dry / 420.f));
    float phase = cloud - evap;
    a.c += cloud;
    a.q -= phase;
    a.r -= evap;
    a.theta += (lv / cp) * phase / ex;
    d.condensed += pos(phase) * mass;
    d.evaporated += pos(-phase) * mass;
    d.heating += mass * phase * (lv / cp);
    // Bulk conversion and collection. The cold regime is a slower-falling
    // precipitating tracer, with no separate snow, ice or graupel budget.
    if (a.c > 0.f) {
        float conversion = pos(a.c - 0.00025f) / 900.f;
        float collection = a.c * std::min(0.006f, 0.001f * std::sqrt(a.r * 1000.f));
        float amount = std::min(a.c, dt * (conversion + collection));
        a.c -= amount;
        a.r += amount;
    }
}
inline float water(const Layer &a) { return a.q + a.c + a.r; }
constexpr float hpa_to_kg = 100.f / g;
// Bulk entraining updraft with equal return flow in the environment.
// Diagnose the plume parcel at each layer. A compensating return flow,
// including a debit at the source, makes transport telescope to zero.
// Conversion of parcel vapor is credited exactly once as condensed water.
inline bool plume(Layer *air, const Slope *slope, int n, float mass, float interval, float theta_s,
                  float vapor_s, float lift, Record &out) {
    if (vapor_s <= 0 || air[0].q < 0.0003f)
        return true;
    float th[max_layers], q[max_layers], cond[max_layers], heating[max_layers];
    th[0] = air[0].theta + 0.70f * std::clamp(theta_s - air[0].theta, -2.5f, 2.5f);
    q[0] = air[0].q + 0.70f * std::clamp(vapor_s - air[0].q, -0.002f, 0.0025f);
    q[0] = std::clamp(q[0], 0.f, 2.f * air[0].q);
    cond[0] = heating[0] = 0;
    float inhibition = 0, energy = 0, cape = 0, water_loss = 0;
    int last = 0;
    for (int k = 1; k < n; ++k) {
        float p = top + mass * (1 - (k + 0.5f) / n), ex = pi(p);
        float tv = slope[k].tv;
        float depth = rd * tv * mass / (n * g * p);
        float blend = std::clamp(depth * 0.00009f, 0.f, 0.28f);
        th[k] = lerp(th[k - 1], air[k].theta, blend);
        q[k] = lerp(q[k - 1], air[k].q, blend);
        float temp = th[k] * ex;
        float dq = 0;
        if (q[k] > sat(temp, p)) {
            for (int j = 0; j < 3; ++j) {
                float tp = temp + (lv / cp) * dq;
                float qs = sat(tp, p);
                float correction =
                    (q[k] - dq - qs) / (1 + (lv * lv / (cp * 461.5f)) * qs / (tp * tp));
                dq = std::clamp(dq + correction, 0.f, q[k]);
            }
        }
        cond[k] = dq;
        water_loss += dq;
        heating[k] = dq * (lv / cp) / ex;
        th[k] += heating[k];
        q[k] -= dq;
        float parcel = th[k] * ex * (1 + 0.608f * q[k]);
        float work = g * depth * (parcel - tv) / tv;
        if (cape == 0.f && work < 0)
            inhibition -= work;
        energy += work;
        if (water_loss > 0.00005f && work > 0 && energy + inhibition > cape) {
            cape = energy + inhibition;
            last = k;
        }
        if (energy < -400.f || (last > 0 && energy + inhibition < 0.80f * cape && work < 0))
            break;
    }
    if (last < 2 || cape < 35.f)
        return true;
    out.cape = std::max(out.cape, cape);
    float trigger = std::clamp(lift / 0.08f, 0.f, 1.f);
    float drive = std::clamp((cape - 35.f) / 740.f, 0.f, 1.f) * (0.12f + 0.88f * trigger);
    float turn = drive * std::exp(-inhibition / (40.f + 95.f * trigger));
    float fraction = std::min(0.09f, turn * interval / 3600.f);
    if (fraction < 1e-7f)
        return true;
    out.turn += fraction;
    float heat_in = 0, moist_in = 0, kg = mass * hpa_to_kg / n;
    for (int k = 0; k <= last; ++k) {
        float heat_out = k < last ? fraction * (th[k] - air[k + 1].theta) : 0;
        float moist_out = k < last ? fraction * (q[k] - air[k + 1].q) : 0;
        float liquid = fraction * cond[k];
        air[k].theta += heat_in - heat_out + fraction * heating[k];
        air[k].q += moist_in - moist_out - liquid;
        // Transfer part to the faster falling tracer. All must fall
        // through the lower layers and remains subject to evaporation.
        air[k].c += 0.35f * liquid;
        air[k].r += 0.65f * liquid;
        if (!(air[k].q >= 0.f && std::isfinite(air[k].theta)))
            return false;
        heat_in = heat_out;
        moist_in = moist_out;
        out.condensed += liquid * kg;
        out.plume += liquid * kg;
        out.heating += liquid * kg * (lv / cp);
    }
    return true;
}
struct Solve {
    int n, nz, steps, threads;
    float dt, dx, start;
    const Index *nb;
    const Point *geo;
    const float *p0, *p1;
    const Ref *first, *last;
    const float *src0, *src1;
    float *pa, *pb;
    Layer *a, *b;
    Slope *sl;
    float *refm;
    Record *output;
    Barrier *sync;
    std::vector<int> *flags;

    float guide(int i, float r) const { return lerp(p0[i], p1[i], r); }
    // Advect dry mass on faces, obtain interface transport from continuity,
    // and update all tracers with exactly the same air flux. A column's
    // bottom and lid have zero through-flow. At lateral edges use a
    // zero-gradient ghost state with relaxation toward the launch forecast.
    bool column(int i, float r, bool init, bool final, int cycle) {
        const auto [e, w, s, north] = nb[i];
        const auto [xx, yy, f, edge] = geo[i];
        (void)xx;
        (void)yy;
        (void)f;
        auto &d = output[i];
        int z = i * nz;
        float m = pa[i];
        float scale = 0.5f * dt / dx;
        float me = scale * (m + pa[e]), mw = scale * (m + pa[w]);
        float ms = scale * (m + pa[s]), mn = scale * (m + pa[north]);
        float div[max_layers];
        Flux flux[max_layers];
        float mean = 0;
        for (int k = 0; k < nz; ++k) {
            auto &q = flux[k];
            q = {me * a[z + k].u, -mw * a[w * nz + k].u, ms * a[z + k].v,
                 -mn * a[north * nz + k].v};
            mean += (div[k] = (q.e + q.w) + (q.s + q.n));
        }
        mean /= nz;
        float ref = guide(i, r);
        float moved = m - mean;
        float next = lerp(moved, ref, dt * (1.f / 7200.f + edge / 500.f));
        if (!(moved > 100.f && next > 100.f && next < 950.f))
            return false;
        pb[i] = next;
        refm[i] = ref;
        float kg = hpa_to_kg / nz;
        float thick = kg * next;
        float inv = 1.f / moved;
        float lower = 0, phi = 0;
        float current_water = 0, final_water = 0, fluxes = 0, forcing = 0;
        float speed[max_layers];
        float relax = dt * (1.f / 14400.f + edge / 500.f);
        float lift = 0, low = 0;
        for (int k = 0; k < nz; ++k) {
            const auto &v = a[z + k];
            auto &q = b[z + k];
            const auto &c = flux[k];
            float upper = (k + 1 == nz) ? 0 : lower + mean - div[k];
            float courant =
                (pos(c.e) + pos(c.w) + pos(c.n) + pos(c.s) + pos(-lower) + pos(upper)) / m;
            d.max_cfl = std::max(d.max_cfl, courant);
            if (!(courant < 1.f))
                return false;
            const auto &east = a[e * nz + k], &west = a[w * nz + k], &south = a[s * nz + k],
                       &northward = a[north * nz + k];
            const auto &below = a[z + std::max(0, k - 1)], &above = a[z + std::min(nz - 1, k + 1)];
            float l = pos(lower), h = pos(-upper);
            float ie = pos(-c.e), iw = pos(-c.w), is = pos(-c.s), in = pos(-c.n);
            auto advect = [&](float Layer::*key) {
                float v0 = v.*key;
                return v0 + inv * (ie * (east.*key - v0) + iw * (west.*key - v0) +
                                   is * (south.*key - v0) + in * (northward.*key - v0) +
                                   l * (below.*key - v0) + h * (above.*key - v0));
            };
            q.theta = advect(&Layer::theta);
            q.q = advect(&Layer::q);
            q.c = advect(&Layer::c);
            q.r = advect(&Layer::r);
            q.u = advect(&Layer::u);
            q.v = advect(&Layer::v);
            float old = water(v), now = water(q);
            current_water += old;
            // Independent signed horizontal flux for the hourly audit.
            fluxes += -div[k] * old + ie * (water(east) - old) + iw * (water(west) - old) +
                      is * (water(south) - old) + in * (water(northward) - old);
            const auto &lo = first[z + k], &hi = last[z + k];
            float theta0 = lerp(lo.theta, hi.theta, r), q0 = lerp(lo.q, hi.q, r);
            float rate = relax + (k == 0 ? dt / 2700.f : 0.f);
            float dq = rate * (q0 - q.q);
            q.q += dq;
            q.theta = lerp(q.theta, theta0, rate);
            forcing += (next - moved) * now + next * dq;
            float fraction = 1.f - (k + 0.5f) / nz;
            float p = top + fraction * next, pr = top + fraction * ref;
            float ex = pi(p);
            exchange(q, p, ex, dt, thick, d);
            float temp = q.theta * ex;
            if (!(temp > 145.f && temp < 350.f && q.q >= 0 && q.q < 0.1f && q.c >= 0 && q.r >= 0))
                return false;
            float tv = temp * (1.f + 0.608f * q.q - q.c - q.r);
            float tv0 = theta0 * pi(pr) * (1.f + 0.608f * q0);
            // Midpoint hydrostatic integration of anomaly geopotential.
            float dp = rd / nz * (tv * next / p - tv0 * ref / pr);
            sl[z + k] = {phi + 0.5f * dp, tv, tv0};
            phi += dp;
            float depth = rd * tv * next / (nz * g * p);
            speed[k] = std::min(
                1.f, dt * (1.2f + 4.3f * std::clamp((temp - 270.f) / 6.f, 0.f, 1.f)) / depth);
            // Positive for upward motion relative to the pressure layers.
            if (k < nz * 2 / 3)
                lift = std::max(lift, depth * upper / (m * dt));
            if (k < std::max(2, nz / 4))
                low = std::max(low, depth * upper / (m * dt));
            lower = upper;
        }
        // Exchange plume mass once per five simulated minutes (or
        // at the closest shorter interval dividing the forecast hour).
        int every = std::max(1, steps / 12);
        if (cycle % every == 0 &&
            !plume(b + z, sl + z, nz, next, dt * std::min(every, steps - cycle),
                   lerp(src0[2 * i], src1[2 * i], r), lerp(src0[2 * i + 1], src1[2 * i + 1], r),
                   low, d))
            return false;
        // Vertical fallout transfers the same water down one level and
        // removes it from the column only at the surface.
        float falling = 0;
        for (int k = nz - 1; k >= 0; --k) {
            auto &q = b[z + k];
            float sent = speed[k] * q.r;
            q.r += falling - sent;
            falling = sent;
            if (final) {
                d.cloud += thick * q.c;
                d.falling += thick * q.r;
                final_water += water(q);
            }
        }
        d.rain += falling * thick;
        d.flux += fluxes * kg;
        d.external += forcing * kg;
        d.lift += lift / steps;
        d.light = std::max(d.light, lift);
        if (init)
            d.water = current_water * (m * kg);
        if (final) {
            d.remaining = final_water * thick;
            d.dp = next - ref;
        }
        return true;
    }
    bool wind(int i, float r) {
        const auto [east, west, south, north] = nb[i];
        const auto [xx, yy, f, edge] = geo[i];
        const float p = pb[i], p0_here = refm[i];
        float relax = dt * (1.f / 5400.f + edge / 500.f);
        float mx = 0;
        for (int k = 0; k < nz; ++k) {
            int j = i * nz + k;
            const auto &v = a[j];
            auto &q = b[j];
            auto slope = [&](int dest) {
                const auto &a0 = sl[j];
                const auto &a1 = sl[dest * nz + k];
                float sigma = 1.f - (k + 0.5f) / nz;
                float p1d = pb[dest] - p;
                float p0d = refm[dest] - p0_here;
                return a1.phi - a0.phi +
                       rd * sigma *
                           ((a0.tv + a1.tv) * p1d / (2 * top + sigma * (p + pb[dest])) -
                            (a0.t0 + a1.t0) * p0d / (2 * top + sigma * (p0_here + refm[dest])));
            };
            auto ref = [&](int l, float Ref::*key) { return lerp(first[l].*key, last[l].*key, r); };
            float u0 = (ref(j, &Ref::u) + ref(east * nz + k, &Ref::u)) * 0.5f;
            float v0 = (ref(j, &Ref::v) + ref(south * nz + k, &Ref::v)) * 0.5f;
            // Signed map axes point east and south. Rotate perturbations
            // only. Friction, the open edge sponge and weak diffusion
            // prevent unresolvable pressure ripples from accumulating.
            auto smooth = [&](float Layer::*key) {
                return (a[east * nz + k].*key + a[west * nz + k].*key + a[north * nz + k].*key +
                        a[south * nz + k].*key) *
                           0.25f -
                       v.*key;
            };
            float visc = dt * 12.f / dx;
            q.u = q.u + relax * (u0 - v.u) - dt * (f * (v.v - v0) + xx * slope(east) / dx) +
                  visc * smooth(&Layer::u);
            q.v = q.v + relax * (v0 - v.v) + dt * (f * (v.u - u0) - yy * slope(south) / dx) +
                  visc * smooth(&Layer::v);
            if (!(std::abs(q.u) < 175.f && std::abs(q.v) < 175.f))
                return false;
            mx = std::max(mx, std::max(std::abs(q.u - u0), std::abs(q.v - v0)));
        }
        output[i].velocity = std::max(output[i].velocity, mx);
        return true;
    }
    void worker(int rank) {
        int begin = n * rank / threads, end = n * (rank + 1) / threads;
        for (int l = 0; l < steps; ++l) {
            float r = (start + (l + 1.f) / steps) / 3.f;
            bool failed = false;
            for (int i = begin; i < end; ++i) {
                if (!column(i, r, l == 0, l + 1 == steps, l)) {
                    (*flags)[rank] = i + 1;
                    failed = true;
                    break;
                }
            }
            if (!sync->sync(failed))
                return;
            for (int i = begin; i < end; ++i)
                if (!wind(i, r)) {
                    (*flags)[rank] = -i - 1;
                    failed = true;
                    break;
                }
            if (!sync->sync(failed))
                return;
            std::swap(pa, pb);
            std::swap(a, b);
        }
    }
};
} // namespace

// One simulated hour. The even step count leaves state in the input buffers.
extern "C" int advance(int n, int levels, int steps, int threads, int start, float spacing,
                       const Index *nb, const Point *geo, const float *p0, const float *p1,
                       const Ref *first, const Ref *last, const float *src0, const float *src1,
                       float *p, float *spare, Layer *state, Layer *scratch, Slope *slope,
                       float *refm, Record *output) {
    if (n <= 0 || levels < 3 || levels > max_layers || steps < 2 || steps % 2 || threads < 1 ||
        threads > n || start < 0 || start > 2 || spacing < 3000)
        return -1;
    std::fill(output, output + n, Record{});
    Barrier barrier(threads);
    std::vector<int> bad(threads, 0);
    Solve solve{n,     levels, steps,   threads, 3600.f / steps, spacing, (float)start, nb,
                geo,   p0,     p1,      first,   last,           src0,    src1,         p,
                spare, state,  scratch, slope,   refm,           output,  &barrier,     &bad};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([solve, t]() mutable { solve.worker(t); });
    for (auto &worker : pool)
        worker.join();
    for (int x : bad)
        if (x)
            return x;
    return 0;
}
