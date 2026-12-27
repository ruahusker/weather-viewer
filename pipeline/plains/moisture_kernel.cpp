// Five terrain-following water layers for late-hour FART reflectivity.
// The forcing comes from the current FART forecast. No I/O or shared state.
// Public ABI: contiguous row-major floats. See moisture.py for field units.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int layers = 5, forcing = 48, diagnostics = 24;
constexpr float edges[] = {0.f, .14f, .30f, .50f, .78f, 1.f};
constexpr float mandatory[] = {925.f, 850.f, 700.f, 500.f, 400.f};
constexpr float gravity = 9.80665f, cp = 1004.f, latent = 2.5e6f;
constexpr float rd = 287.05f, knot = 1852.f / 3600.f;

float unit(float x) { return std::clamp(x, 0.f, 1.f); }
float sq(float x) { return x * x; }

struct Saturation {
    float q, slope;
};

// Specific humidity (kg/kg) and derivative with respect to deg C at fixed
// pressure (hPa). Reported dewpoints use water. Clouds transition to ice
// between 0 and -25 C. Condensate and fallout are water equivalent.
Saturation saturation(float t, float pressure, bool cloud = true) {
    t = std::clamp(t, -95.f, 60.f);
    const float ew = 6.112f * std::exp(17.67f * t / (t + 243.5f));
    float e = ew, de = ew * (17.67f * 243.5f) / sq(t + 243.5f);
    if (cloud && t < 0.f) {
        const float ei = 6.112f * std::exp(22.46f * t / (t + 272.62f));
        const float weight = unit(-t / 25.f);
        const float di = ei * (22.46f * 272.62f) / sq(t + 272.62f);
        e += weight * (ei - ew);
        de += weight * (di - de) + (weight < 1.f ? (ew - ei) / 25.f : 0.f);
    }
    const float d = pressure - .378f * e;
    return {.622f * e / d, .622f * pressure * de / (d * d)};
}

// Conditional mean squared error of liquid RH fractions, from observed
// 2020–24 balloon pairs. The half-width of a uniform distribution is sqrt(3)
// times its standard deviation. Bound it again by available water at use.
float uncertainty(float hour, float p, float t, float r) {
    const float z = (p - 700.f) / 300.f, a = (t + 5.f) / 25.f, h = hour / 60.f;
    const float variance = .014594f + r * (.184315f - .178935f * r) +
                           z * (.004741f - .002027f * z) + a * (-.021566f - .017914f * a) +
                           h * (.003514f + .009777f * h) + r * (.027702f * a - .033044f * z) +
                           h * (-.013355f * r - .008166f * z + .005320f * a);
    return std::sqrt(3.f * std::clamp(variance, .0064f, .0900f));
}

enum Field { Mass, P, T, Q, U, V, Z, DZ, Width, fields };
static_assert(layers * fields + 3 == forcing);

int prepare(const float *raw, const float *metric, float hour, float *out) {
    // ps, Ts, Tds, us, vs, elevation, then 5 x (T,Td,u,v,z). Ignore any
    // underground or missing mandatory record before vertical interpolation.
    for (int j = 0; j < 6; ++j)
        if (!std::isfinite(raw[j]))
            return 1;
    const float ps = raw[0];
    if (ps < 450.f || ps > 1100.f)
        return 2;
    const float *record[layers + 1] = {raw + 1};
    float level[layers + 1] = {ps};
    int count = 1;
    for (int k = 0; k < layers; ++k) {
        const float *a = raw + 6 + 5 * k;
        if (ps <= mandatory[k] || !(a[4] > raw[5]))
            continue;
        bool ok = true;
        for (int j = 0; j < 5; ++j)
            ok &= std::isfinite(a[j]);
        if (!ok)
            continue;
        if (a[4] <= record[count - 1][4])
            return 3;
        record[count] = a;
        level[count++] = mandatory[k];
    }
    if (level[count - 1] != 400.f)
        return 4;
    int i = 1;
    for (int k = 0; k < layers; ++k) {
        const float bottom = ps - (ps - 400.f) * edges[k];
        const float top = ps - (ps - 400.f) * edges[k + 1];
        const float p = .5f * (bottom + top);
        while (i < count - 1 && level[i] > p)
            ++i;
        const float f = std::log(level[i - 1] / p) / std::log(level[i - 1] / level[i]);
        auto blend = [&](int j) {
            return record[i - 1][j] + f * (record[i][j] - record[i - 1][j]);
        };
        float *a = out + fields * k;
        const float t = blend(0), td = std::min(t, blend(1));
        const float u = knot * blend(2), v = knot * blend(3);
        if (std::fabs(u) > 160.f || std::fabs(v) > 160.f || t < -95.f || t > 65.f)
            return 5;
        const float qs = saturation(t, p, false).q;
        const float q = saturation(td, p, false).q;
        a[Mass] = (bottom - top) * 100.f / gravity;
        a[P] = p;
        a[T] = t;
        a[Q] = q;
        a[U] = u * metric[0] + v * metric[1];
        a[V] = u * metric[2] + v * metric[3];
        a[Z] = blend(4);
        a[DZ] = rd * (273.15f + t) * (1.f + .61f * q) * std::log(bottom / top) / gravity;
        a[Width] = uncertainty(hour, p, t, q / qs) * qs;
    }
    out[45] = raw[1];
    out[46] = saturation(std::min(raw[1], raw[2]), ps, false).q;
    out[47] = raw[5];
    for (int j = 0; j < forcing; ++j)
        if (!std::isfinite(out[j]))
            return 6;
    return 0;
}

// Prognostic mixing ratios and a temperature perturbation relative to FART.
// Each face flux is shared by the two cells meeting at that face.
struct Water {
    float vapor, cloud, rain, heat;
    float total() const { return vapor + cloud + rain; }
    Water &add(float w, const float *q) {
        vapor += w * q[0];
        cloud += w * q[1];
        rain += w * q[2];
        heat += w * q[3];
        return *this;
    }
};

struct Flux {
    float dx, dy;
    float above;       // positive upward, kg m^-2 s^-1
    float exchange;    // two-way convective exchange with layer 0
    float incoming[4]; // left, right, north, south
    float outgoing;
    float outside; // signed total lateral water exchange computed separately
    float theta0, dtheta, exner0, dexner;
};

struct Column {
    int near[4];
    Flux layer[layers];
};

enum Output {
    Fall,
    Condense,
    Evaporate,
    CloudLoss,
    Convert,
    Cloud,
    Rain,
    Vapor,
    CloudFraction,
    Deep,
    Peak,
    Pw,
    LowRh,
    MidRh,
    MaxRh,
    Buoyancy,
    Barrier,
    Lift,
    Transport,
    Exchange,
    Relax,
    Heating,
    Subgrid,
    Frozen
};
static_assert(Frozen + 1 == diagnostics);

struct Parameters {
    float width, nudge_seconds, heat_seconds, convection, conversion, evaporation;
    bool transport, physics, periodic, adiabatic;
};

struct Budget {
    double before = 0, after = 0, sides = 0, top = 0, nudge = 0, fall = 0;
    double condensation = 0, evaporation = 0;
    float minimum = 1.e6f;
};

// Conservatively exchange air between the lowest layer and the free
// troposphere. A saturated static-energy comparison estimates buoyancy
// and the stable barrier. These are internal proxies, not reported CAPE/CIN.
float mixing(const float *profile, float *out, float *shares) {
    auto energy = [](float t, float q, float z) { return cp * t + latent * q + gravity * z; };
    float parcel = .55f * energy(profile[45], profile[46], profile[47]) +
                   .45f * energy(profile[T], profile[Q], profile[Z]);
    float positive = 0, barrier = 0, sum = 0, wet = 0;
    for (int k = 0; k < layers; ++k) {
        const float *b = profile + fields * k;
        const auto qs = saturation(b[T], b[P]);
        const float rh = std::min(b[Q] / qs.q, 1.f);
        out[Pw] += b[Mass] * b[Q];
        out[k < 2 ? LowRh : MidRh] += rh / (k < 2 ? 2.f : 3.f);
        out[MaxRh] = std::max(out[MaxRh], rh);
        wet += rh / layers;
        if (k == 0)
            continue;
        const float temp = (parcel - energy(b[T], qs.q, b[Z])) / (cp + latent * qs.slope);
        const float work = gravity * temp * b[DZ] / (273.15f + b[T]);
        if (positive <= 0.f)
            barrier += std::max(-work, 0.f);
        positive += std::max(work, 0.f);
        shares[k] = std::max(work, 0.f) + .04f;
        sum += shares[k];
    }
    out[Buoyancy] = positive;
    out[Barrier] = barrier;
    for (int k = 1; k < layers; ++k)
        shares[k] /= sum;
    return (positive / (positive + 300.f)) * std::exp(-barrier / 120.f) * unit((wet - .25f) / .50f);
}

// The closed form integral of max(Q+epsilon-qs,0) for uniform subgrid
// variability. Cloud evaporation can never exceed actual condensate.
struct Tail {
    float area, excess;
};
Tail tail(float total, float qs, float width) {
    const float w = std::min(total, width);
    const float d = total - qs;
    if (d >= w)
        return {1.f, d};
    if (d <= -w)
        return {0.f, 0.f};
    const float area = (d + w) / (2.f * w);
    return {area, w * area * area};
}

// Finite-volume fluxes in sigma coordinates. At each interface the vertical
// air flux is the sum of the air flux from below, horizontal convergence
// and minus the change in layer mass. The upper boundary at 400 hPa is open.
float fluxes(int ny, int nx, const std::uint8_t *active, const float *a, const float *b,
             float seconds, const Parameters &par, Column *op, float *diagnostics_out) {
    const int n = ny * nx;
    for (int i = 0; i < n; ++i)
        if (active[i]) {
            Column &c = op[i];
            const int y = i / nx, x = i % nx;
            c.near[0] = x > 0 ? i - 1 : (par.periodic ? i + nx - 1 : -1);
            c.near[1] = x + 1 < nx ? i + 1 : (par.periodic ? i - nx + 1 : -1);
            c.near[2] = y > 0 ? i - nx : (par.periodic ? i + n - nx : -1);
            c.near[3] = y + 1 < ny ? i + nx : (par.periodic ? i - n + nx : -1);
            for (int &j : c.near)
                if (j >= 0 && !active[j])
                    j = -1;
            for (int k = 0; k < layers; ++k) {
                const int idx = i * forcing + k * fields;
                Flux &s = c.layer[k];
                s.dx = .5f * (a[idx + Mass] * a[idx + U] + b[idx + Mass] * b[idx + U]);
                s.dy = .5f * (a[idx + Mass] * a[idx + V] + b[idx + Mass] * b[idx + V]);
                if (par.adiabatic) {
                    // Carry potential temperature relative to 300 K to avoid
                    // cancellation. The base state follows the forecast
                    // exactly at both ends of the forcing interval.
                    s.exner0 = std::pow(a[idx + P] * .001f, rd / cp);
                    const float exner1 = std::pow(b[idx + P] * .001f, rd / cp);
                    s.dexner = exner1 - s.exner0;
                    s.theta0 = (273.15f + a[idx + T]) / s.exner0 - 300.f;
                    s.dtheta = (273.15f + b[idx + T]) / exner1 - 300.f - s.theta0;
                }
            }
        }
    float max_rate = 0;
    for (int i = 0; i < n; ++i)
        if (active[i]) {
            float *out = diagnostics_out + i * diagnostics;
            Column &c = op[i];
            float above = 0, shares[layers] = {};
            const float unstable = mixing(b + i * forcing, out, shares);
            for (int k = 0; k < layers; ++k) {
                Flux &s = c.layer[k];
                const int idx = i * forcing + k * fields;
                float divergence = 0;
                s.outgoing = std::max(0.f, -above);
                s.outside = 0;
                for (int d = 0; d < 4; ++d) {
                    const int j = c.near[d];
                    const Flux &other = (j >= 0 ? op[j].layer[k] : s);
                    const float face = d < 2 ? .5f * (s.dx + other.dx) : .5f * (s.dy + other.dy);
                    const float f = d % 2 == 0 ? -face : face;
                    divergence += f;
                    s.incoming[d] = std::max(-f, 0.f);
                    s.outgoing += std::max(f, 0.f);
                    if (j < 0)
                        s.outside += std::max(f, 0.f);
                }
                above -= divergence + (b[idx + Mass] - a[idx + Mass]) / seconds;
                s.above = above;
                s.outgoing += std::max(above, 0.f);
                if (k == 1)
                    out[Lift] = gravity * above;
            }
            const float exchange =
                par.convection * .065f * unstable * (.55f + .45f * unit(out[Lift] / .4f));
            out[Exchange] = exchange;
            for (int k = 0; k < layers; ++k) {
                Flux &s = c.layer[k];
                const int idx = i * forcing + k * fields;
                s.exchange = k == 0 ? exchange : exchange * shares[k];
                s.outgoing += s.exchange;
                const float m = std::min(a[idx + Mass], b[idx + Mass]);
                max_rate = std::max(max_rate, s.outgoing / m);
            }
        }
    return par.transport ? max_rate : 0.f;
}

inline const float *cell(const float *state, int i, int k) { return state + 4 * (i * layers + k); }

Water move(int i, int k, const Column &col, const float *src, float target, float m0, float m1,
           float dt, bool transport, Budget &budget, float *out, float incoming_theta) {
    const float *old = cell(src, i, k);
    const float total = old[0] + old[1] + old[2];
    Water q{};
    const Flux &flux = col.layer[k];
    if (!transport)
        return q.add(m0 / m1, old);
    q.add((m0 - dt * flux.outgoing) / m1, old);
    float external = 0;
    for (int d = 0; d < 4; ++d) {
        const float f = flux.incoming[d];
        if (f == 0.f)
            continue;
        if (col.near[d] >= 0)
            q.add(dt * f / m1, cell(src, col.near[d], k));
        else
            external += f;
    }
    // Incoming boundary air uses the forecast vapor with no incoming
    // condensate or perturbation temperature. Outflow carries all tracers.
    q.vapor += dt * external * target / m1;
    q.heat += dt * external * incoming_theta / m1;
    budget.sides += double(dt) * (external * target - flux.outside * total);
    if (k > 0) {
        const float below = col.layer[k - 1].above;
        if (below > 0)
            q.add(dt * below / m1, cell(src, i, k - 1));
        if (flux.exchange > 0)
            q.add(dt * flux.exchange / m1, cell(src, i, 0));
    } else if (flux.exchange > 0) {
        for (int j = 1; j < layers; ++j)
            q.add(dt * col.layer[j].exchange / m1, cell(src, i, j));
    }
    if (k == layers - 1) {
        if (flux.above < 0.f) {
            q.vapor -= dt * flux.above * target / m1;
            q.heat -= dt * flux.above * incoming_theta / m1;
        }
        budget.top -= double(dt) * flux.above * (flux.above < 0.f ? target : total);
    } else if (flux.above < 0.f) {
        q.add(-dt * flux.above / m1, cell(src, i, k + 1));
    }
    out[Transport] += m1 * q.total() - m0 * total;
    return q;
}

// Condensation and cloud evaporation include latent heating/cooling.
// Compute falling-water evaporation against available saturation deficit.
// Sedimentation is split after transport and is limited to the mass in the
// layer. A substep moves precipitation by at most one layer.
float microphysics(Water &q, float t, float p, float dz, float width, float dt, float m,
                   const Parameters &par, float *out, float &fraction, float &peak, float &frozen) {
    const float ice = unit(-.25f * (t + q.heat));
    const float heat = (latent + ice * 3.34e5f) / cp;
    const Saturation qs = saturation(t + q.heat, p);
    const Tail moist = tail(q.vapor + q.cloud, qs.q, width * par.width);
    fraction = moist.area;
    const float dc = std::clamp((moist.excess - q.cloud) * (1.f - std::exp(-dt / 75.f)) /
                                    (1.f + heat * qs.slope * fraction),
                                -q.cloud, q.vapor);
    q.vapor -= dc;
    q.cloud += dc;
    q.heat += heat * dc;
    if (dc > 0.f)
        out[Condense] += dc * m;
    else
        out[CloudLoss] -= dc * m;
    // Autoconversion of the in-cloud excess and collection by falling water.
    const float excess = std::max(q.cloud - .0002f * std::max(fraction, .02f), 0.f);
    const float auto_rate = par.conversion / (1200.f + 500.f * ice);
    const float collection = par.conversion * .002f * q.rain / (q.rain + .0002f);
    const float amount = std::min(q.cloud, excess * (1.f - std::exp(-dt * auto_rate)) +
                                               q.cloud * (1.f - std::exp(-dt * collection)));
    q.cloud -= amount;
    q.rain += amount;
    out[Convert] += amount * m;
    if (q.rain <= 0.f) {
        frozen = 0.f;
        return 0.f;
    }
    const auto sat = saturation(t + q.heat, p);
    const float deficit = std::max(sat.q - q.vapor, 0.f);
    const float available = deficit / (1.f + heat * sat.slope);
    const float dry = deficit / std::max(1.e-8f, sat.q);
    const float loss = std::min(
        available, q.rain * (1.f - std::exp(-par.evaporation * dry * dt / (220.f + 340.f * ice))));
    q.vapor += loss;
    q.heat -= heat * loss;
    q.rain -= loss;
    out[Evaporate] += loss * m;
    const float speed = 5.f - 3.8f * ice;
    peak = std::max(peak, 3600.f * q.rain * m * speed / dz);
    const float fallen = q.rain * (1.f - std::exp(-speed * dt / dz));
    q.rain -= fallen;
    frozen = fallen * m * ice;
    return fallen * m;
}

int advance(int ny, int nx, const std::uint8_t *active, const float *a, const float *b,
            float seconds, const Parameters &par, float *state, float *output, double *stats) {
    const int n = ny * nx;
    std::fill(output, output + diagnostics * n, 0.f);
    std::vector<Column> op(n);
    const float rate = fluxes(ny, nx, active, a, b, seconds, par, op.data(), output);
    if (!std::isfinite(rate) || rate * seconds > 150.f)
        return 7;
    const int steps = std::max(1, int(std::ceil(seconds * std::max(rate / .75f, 1.f / 300.f))));
    const float dt = seconds / steps;
    const float relax = par.nudge_seconds > 0.f ? 1.f - std::exp(-dt / par.nudge_seconds) : 0.f;
    const float damping = par.heat_seconds > 0.f ? std::exp(-dt / par.heat_seconds) : 1.f;
    Budget budget;
    std::vector<float> scratch(n * layers * 4);
    float *src = state;
    float *dst = scratch.data();
    // In the adiabatic experiment the fourth transported tracer is
    // potential temperature. Boundaries supply unperturbed local air.
    // The external state is always expressed as a T anomaly in kelvin.
    if (par.adiabatic) {
        for (int i = 0; i < n; ++i)
            if (active[i])
                for (int k = 0; k < layers; ++k) {
                    const Flux &s = op[i].layer[k];
                    float &d = src[(i * layers + k) * 4 + 3];
                    d = s.theta0 + d / s.exner0;
                }
    }
    for (int step = 0; step < steps; ++step) {
        const float before = float(step) / steps, after = float(step + 1) / steps;
        for (int i = 0; i < n; ++i)
            if (active[i]) {
                const Column &col = op[i];
                float *out = output + i * diagnostics;
                float previous_mass = 0.f, low = 0.f, mid = 0.f, peak = 0.f;
                for (int k = 0; k < layers; ++k) {
                    const int off = i * forcing + k * fields;
                    auto at = [&](int j, float tau) {
                        return a[off + j] + tau * (b[off + j] - a[off + j]);
                    };
                    const float m0 = at(Mass, before), m = at(Mass, after), target = at(Q, after);
                    if (step == 0) {
                        const float *start = cell(src, i, k);
                        budget.before += double(m0) * (start[0] + start[1] + start[2]);
                    }
                    const Flux &s = col.layer[k];
                    const float theta = par.adiabatic ? s.theta0 + after * s.dtheta : 0.f;
                    const float exner = par.adiabatic ? s.exner0 + after * s.dexner : 1.f;
                    Water q = move(i, k, col, src, target, m0, m, dt, par.transport, budget, out,
                                   par.adiabatic ? s.theta0 + before * s.dtheta : 0.f);
                    // Subtract the prescribed change. If FART already gave
                    // the parcel its adiabatic cooling, this residual is zero.
                    if (par.adiabatic)
                        q.heat = (q.heat - theta) * exner;
                    const float source = relax * (target - q.vapor);
                    q.vapor += source;
                    q.heat *= damping;
                    out[Relax] += m * source;
                    float frac = 0, snow = 0, falls = 0;
                    if (par.physics)
                        falls = microphysics(q, at(T, after), at(P, after), at(DZ, after),
                                             at(Width, after), dt, m, par, out, frac, peak, snow);
                    if (k == 0) {
                        out[Fall] += falls;
                        out[Frozen] += snow;
                    } else {
                        dst[(i * layers + k - 1) * 4 + 2] += falls / previous_mass;
                    }
                    if (k < 2)
                        low += frac * .5f;
                    else
                        mid += frac / 3.f;
                    previous_mass = m;
                    out[CloudFraction] += frac / (layers * steps);
                    float *next = dst + (i * layers + k) * 4;
                    next[0] = q.vapor;
                    next[1] = q.cloud;
                    next[2] = q.rain;
                    next[3] = par.adiabatic && step + 1 < steps ? theta + q.heat / exner : q.heat;
                }
                out[Deep] += std::sqrt(low * mid) / steps;
                out[Peak] += peak / steps;
            }
        std::swap(src, dst);
    }
    if (src != state)
        std::copy(src, src + n * layers * 4, state);
    for (int i = 0; i < n; ++i)
        if (active[i]) {
            float *out = output + i * diagnostics;
            for (int k = 0; k < layers; ++k) {
                const float *p = b + i * forcing + k * fields;
                const float *cur = cell(state, i, k);
                const float m = p[Mass];
                const float minimum = std::min({cur[0], cur[1], cur[2]});
                if (minimum < 0.f || !std::isfinite(cur[0] + cur[1] + cur[2] + cur[3]))
                    return 8;
                budget.minimum = std::min(budget.minimum, minimum);
                out[Vapor] += cur[0] * m;
                out[Cloud] += cur[1] * m;
                out[Rain] += cur[2] * m;
                out[Heating] += cur[3] / layers;
                out[Subgrid] +=
                    tail(p[Q], saturation(p[T], p[P]).q, par.width * p[Width]).area / layers;
                budget.after += double(m) * (cur[0] + cur[1] + cur[2]);
            }
            budget.nudge += out[Relax];
            budget.fall += out[Fall];
            budget.condensation += out[Condense];
            budget.evaporation += out[Evaporate] + out[CloudLoss];
            for (int j = 0; j < diagnostics; ++j)
                if (!std::isfinite(out[j]))
                    return 9;
        }
    stats[0] = budget.before;
    stats[1] = budget.after;
    stats[2] = budget.sides;
    stats[3] = budget.top;
    stats[4] = budget.nudge;
    stats[5] = budget.fall;
    stats[6] = budget.condensation;
    stats[7] = budget.evaporation;
    stats[8] = steps;
    stats[9] = rate * dt;
    stats[10] = budget.minimum;
    return 0;
}
} // namespace

extern "C" int moisture_version() noexcept { return 2; }

extern "C" int moisture_prepare(int n, const std::uint8_t *active, const float *raw,
                                const float *metric, float hour, float *output) noexcept {
    for (int i = 0; i < n; ++i)
        if (active[i]) {
            const int status = prepare(raw + i * 31, metric + i * 4, hour, output + i * forcing);
            if (status)
                return status;
        }
    return 0;
}

extern "C" int moisture_advance(int ny, int nx, const std::uint8_t *active, const float *a,
                                const float *b, float seconds, const float *options, float *state,
                                float *output, double *stats) noexcept {
    const Parameters p{options[0],      options[1],     options[2],      options[3],
                       options[4],      options[5],     options[6] != 0, options[7] != 0,
                       options[8] != 0, options[9] != 0};
    try {
        return advance(ny, nx, active, a, b, seconds, p, state, output, stats);
    } catch (...) {
        return 10;
    }
}
