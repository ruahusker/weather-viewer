// Private r38 perturbation model. Horizontal velocities in m/s, geopotential
// in m^2/s^2, signed saturation surplus and falling liquid in g/kg.
// The horizontal forcing comes from FART's issued air column. No random
// forcing or prescribed pressure center. See pacific_outflow.py for units.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <new>
#include <vector>

namespace {
constexpr int intervals = 4, fast = 6;
constexpr float dx = 3000.f, dt = 3600.f / (intervals * fast);
constexpr float grad = dt / (2.f * dx);
constexpr float drag = 1.f / (1.f + dt / 3600.f);
constexpr float damping = 1.f / (1.f + dt / 2700.f);
constexpr float depth = 105.f;  // hPa
constexpr float mu = .035f;     // damping of grid-scale pressure oscillations
// Even the fastest dry mode satisfies the 2D centered symplectic CFL limit.
static_assert(2.f * 24.f * 24.f * dt * dt < 4.f * dx * dx);
enum State { U, V, P, Cloud, Drops, Deficit, Cooling, N };
enum Driver { BackX, BackY, F, C2, Ascent, Sensitivity, Env, Subcloud, Mix, M };
enum Report { Rain, Evaporation, Convergence, Heating, Diagnostics };

inline float positive(float z) { return std::max(0.f, z); }

// Approximate the volume-weighted diameter of an exponential distribution
// and integrate a ventilated D^2 law over one subcloud crossing. The
// deficit has already been adjusted for evaporative cooling (g/kg).
// For this 105 hPa slab, hold density, viscosity and water diffusivity
// fixed. This is a warm-rain approximation, with no melting or hail.
inline float evaporate(float deficit, float rain, float falling) {
    if (rain<=0.f || deficit<=0.f) return 0.f;
    constexpr float rho=1.12f, nu=1.45e-5f, diffusivity=2.5e-5f;
    constexpr float dz=depth*100.f/(9.80665f*rho);
    const float diameter=4.f*std::sqrt(std::sqrt(rain*rho/25.13274123f)); // mm
    const float vt=std::max(.1f,9.65f-10.3f*std::exp(-.6f*diameter));
    const float reynolds=vt*diameter*.001f/nu;
    const float vent=std::max(1.f,.78f+.308f*.85f*std::sqrt(reynolds));
    // Convert g/kg to kg/kg, divide by liquid density and convert
    // square metres to square millimetres. The unit factors cancel.
    const float loss2=8.f*diffusivity*rho*deficit*vent*dz/vt;
    const float ratio=positive(1.f-loss2/std::max(1.e-10f,diameter*diameter));
    return std::min(deficit,falling*(1.f-ratio*std::sqrt(ratio)));
}

// Horizon-wide forcing is hourly. Between substeps move the prognostic
// variables in the local mean wind including the perturbation velocity.
// Nonnegative interpolation cannot overshoot a tracer or undershoot zero.
void transport(int ny, int nx, const float *src, const float *a, float *dst) {
    int n = nx * ny;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int i = y * nx + x;
            float fx = x + a[BackX*n+i] - (dt*fast/dx)*src[U*n+i];
            float fy = y + a[BackY*n+i] - (dt*fast/dx)*src[V*n+i];
            // Hold the outer ring at the parent environment on all four
            // sides. Only the interior carries prognostic perturbations.
            if (x==0 || y==0 || x==nx-1 || y==ny-1 ||
                !(fx >= 0 && fy >= 0 && fx < nx - 1 && fy < ny - 1)) {
                for (int k=0; k<N; ++k) dst[k*n+i]=0;
                dst[Cloud*n+i] = a[Env*n+i];
                dst[Deficit*n+i] = a[Subcloud*n+i];
                continue;
            }
            int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
            int j = iy*nx+ix;
            float r = fx-ix, s = fy-iy;
            for (int k=0; k<N; ++k) {
                const float *b = src + k*n + j;
                float f0 = b[0] + r*(b[1]-b[0]);
                float f1 = b[nx] + r*(b[nx+1]-b[nx]);
                dst[k*n+i] = f0 + s*(f1-f0);
            }
        }
    }
}

template<bool finite_rate>
void wave(int ny, int nx, float *state, const float *a, float *diag,
          float warm, float cool, float *work) {
    int n=ny*nx;
    float *__restrict u=state+U*n, *__restrict v=state+V*n;
    float *__restrict p=state+P*n, *__restrict h=work;
    float *__restrict q=state+Cloud*n, *__restrict r=state+Drops*n;
    float *__restrict d=state+Deficit*n, *__restrict b=state+Cooling*n;
    const float conversion=1.f-std::exp(-dt/1800.f);
    const float sediment=1.f-std::exp(-dt/720.f);
    const float fade=std::exp(-dt/3600.f);
    for(int step=0;step<fast;++step) {
        for(int y=1;y<ny-1;++y) {
            for(int i=y*nx+1;i<(y+1)*nx-1;++i) {
                float fdt=a[F*n+i]*dt;
                // North is up, v points down. Split Coriolis update.
                u[i]=drag*(u[i]-grad*(p[i+1]-p[i-1])-fdt*v[i]);
                v[i]=drag*(v[i]-grad*(p[i+nx]-p[i-nx])+fdt*u[i]);
            }
        }
        for(int y=1;y<ny-1;++y) {
            for(int i=y*nx+1;i<(y+1)*nx-1;++i) {
                const float convergence=-grad*(u[i+1]-u[i-1]+v[i+nx]-v[i-nx]);
                const float mix=a[Mix*n+i];
                const float slope=a[Sensitivity*n+i];
                const float c2=a[C2*n+i];
                float w=q[i]+mix*(a[Env*n+i]-q[i]);
                float deficit=d[i]+mix*(a[Subcloud*n+i]-d[i]);
                float lifted=w+slope*((a[Ascent*n+i]+b[i])*dt/3600.f+depth*convergence);
                float condensed=positive(lifted)-positive(w);
                b[i]*=fade;
                float shed=conversion*positive(lifted);
                q[i]=lifted-shed;
                float rain=r[i]+shed;
                float falling=sediment*rain;
                r[i]=rain-falling;
                float evaporated=finite_rate?evaporate(deficit,rain,falling):std::min(deficit,falling);
                d[i]=deficit-evaporated;
                // Latent warming aloft lowers perturbation surface pressure.
                // Limit feedback so the saturated gravity mode stays hyperbolic.
                float heat=std::min(warm,.96f*c2/std::max(.01f,depth*slope));
                float diffusion=mu*(p[i-1]+p[i+1]+p[i-nx]+p[i+nx]-4.f*p[i]);
                h[i]=damping*(p[i]+diffusion + c2*convergence
                              - heat*condensed + cool*evaporated);
                diag[Rain*n+i]+=falling-evaporated;
                diag[Evaporation*n+i]+=evaporated;
                diag[Convergence*n+i]+=convergence;
                diag[Heating*n+i]+=condensed;
            }
        }
        // Preserve the exterior reference pressure between remaps.
        for (int y=1; y<ny-1; ++y)
            std::copy(h+y*nx+1,h+(y+1)*nx-1,p+y*nx+1);
    }
}
}  // namespace

extern "C" int outflow_version() { return 1; }
template<bool finite_rate>
static int advance(int ny, int nx, float *state, const float *weather,
                   float *report, float warm, float cool) {
    if (!state || !weather || !report || ny < 8 || nx < 8 || ny>2048 || nx>2048
        || !(warm>=0 && warm<=200 && cool>=0 && cool<=150)) return 1;
    int n=nx*ny;
    try {
        std::vector<float> tmp((N+1)*n);
        std::fill(report,report+Diagnostics*n,0.f);
        float *src=state, *dst=tmp.data();
        for (int t=0;t<intervals;++t) {
            transport(ny,nx,src,weather,dst);
            wave<finite_rate>(ny,nx,dst,weather,report,warm,cool,tmp.data()+N*n);
            std::swap(src,dst);
        }
        if(src!=state) std::copy(src,src+N*n,state);
    } catch (const std::bad_alloc &) {return 2;}
    for (int i=0;i<n;++i) {
        if (!(std::abs(state[U*n+i])<60 && std::abs(state[V*n+i])<60 &&
              std::abs(state[P*n+i])<1600 && std::abs(state[Cloud*n+i])<100 &&
              state[Drops*n+i]>=0 && state[Drops*n+i]<100 &&
              state[Deficit*n+i]>=0 && state[Deficit*n+i]<100 &&
              std::isfinite(state[Cooling*n+i]))) return 3;
    }
    return 0;
}

extern "C" int advance_outflow(int ny, int nx, float *state, const float *weather,
                                float *report, float warm, float cool) {
    return advance<false>(ny,nx,state,weather,report,warm,cool);
}

extern "C" int advance_drops(int ny, int nx, float *state, const float *weather,
                              float *report, float warm, float cool) {
    return advance<true>(ny,nx,state,weather,report,warm,cool);
}
