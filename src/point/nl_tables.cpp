// Host tables of the NL slice (lane m1b-nl-triad). See nl_tables.h.
#include "point/nl_tables.h"

#include <cmath>
#include <cstring>

#include "abi/swg.h"
#include "math/strict.h"

namespace swg {
namespace {

bool fail(std::string* e, const std::string& m) {
  if (e) *e = m;
  return false;
}

const float* entry_f32(const EntrySource& src, const char* name, int64_t want_min, int64_t* n) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  if (!p || m.dtype != SWG_F32) return nullptr;
  int64_t c = 1;
  for (int r = 0; r < m.rank; ++r) c *= m.shape[r];
  if (c < want_min) return nullptr;
  if (n) *n = c;
  return static_cast<const float*>(p);
}

// gfortran -O expands a constant integer power with the powi table of gcc (trans-expr.c gfc_conv_cst_int_power):
// x**11 = x^5 * x^6, x^5 = x^2 * x^3, x^6 = x^3 * x^3, x^3 = x * x^2.
float pow11(float x) {
  const float x2 = x * x;
  const float x3 = x * x2;
  const float x5 = x2 * x3;
  const float x6 = x3 * x3;
  return x5 * x6;
}
float pow4(float x) {
  const float x2 = x * x;
  return x2 * x2;
}
float pow3(float x) { return x * (x * x); }
// correctly rounded REAL*4 LOG of a compile-time constant (gfortran folds it with MPFR)
float log_const(float c) { return static_cast<float>(std::log(static_cast<double>(c))); }
float maxs(float a, float b) { return a > b ? a : b; }  // [U] per-site operand order of TCOEF MAX (only NaN differs)

}  // namespace

bool nl_load_params(const EntrySource& src, const TInput& in, int32_t tcoll, NlConst* k, std::string* err) {
  *k = NlConst{};
  k->mdc = in.mdc;
  k->msc = in.msc;
  k->iquad = in.iquad;
  k->itriad = in.itriad;
  k->ibiph = in.ibiph;
  k->grav = in.grav;
  k->pi = in.pi;
  k->ddir = in.ddir;
  k->frintf = in.frintf;
  if (in.pwtail.size() < 8) return fail(err, "nl: PWTAIL needs 8 entries");
  for (int i = 0; i < 8; ++i) k->pwtail[i] = in.pwtail[static_cast<size_t>(i)];
  const float* pq = entry_f32(src, "PQUAD", 5, nullptr);
  const float* pt = entry_f32(src, "PTRIAD", 10, nullptr);
  if (!pq) return fail(err, "nl: PQUAD (5) missing in the normalized state");
  if (!pt) return fail(err, "nl: PTRIAD (10) missing in the normalized state");
  for (int i = 0; i < 10; ++i) k->t.ptriad[i] = pt[i];
  k->q.pquad2 = pq[1];
  k->q.snlcs1 = pq[2];
  k->q.snlcs2 = pq[3];
  k->q.snlcs3 = pq[4];
  k->t.itriad = in.itriad;
  k->t.pi = in.pi;
  k->t.grav = in.grav;
  k->t.ddir = in.ddir;
  k->t.frintf = in.frintf;
  k->t.fulcir = in.fulcir;
  (void)tcoll;
  // keep PQUAD(1) (lambda) for FAC4WW in the snl2 constant block's spare slot: rebuilt in nl_build_tables
  k->q.dal1 = pq[0];
  return true;
}

bool nl_admissible(const TInput& in, const NlConst& k, int32_t tcoll, std::string* why) {
  auto no = [&](const std::string& m) { return fail(why, m); };
  if (in.iquad != 0 && in.iquad != 2) return no("IQUAD = " + std::to_string(in.iquad) + " (only 0 and 2 = SWSNL2 are ported)");
  if (in.itriad != 0 && in.itriad != 1 && in.itriad != 5) return no("ITRIAD = " + std::to_string(in.itriad) + " (only 1 = LTA, 5 = DCTA)");
  if (in.itriad == 5 && tcoll != 1) return no("ITRIAD = 5 needs TCOLL = collinear attested (the host does not export TCOLL)");
  if (in.itriad > 0 && in.ibiph != 1) return no("IBIPH = " + std::to_string(in.ibiph) + " (only 1 is ported)");
  if (in.itriad > 0 && in.isurf == 7) return no("ISURF = 7 with triads (URSELL from the breaker branch) is not ported");
  if (in.icur != 0) return no("ICUR != 0 (triads are skipped in iteration 1 only with currents; not validated)");
  if (in.dyndep) return no("DYNDEP (FAC3WW rebuilt per iteration) is not ported");
  if (in.itriad == 1) {
    const int itrf = static_cast<int>(k.t.ptriad[9]);
    if (itrf < 1 || itrf > 4) return no("PTRIAD(10) = " + std::to_string(itrf) + " (TCOEF transfer 1..4 only)");
  }
  if (in.mdc < 2 || in.msc < 4) return no("spectral grid too small for FAC4WW");
  return true;
}

// SWAN 41.51 swancom4.ftn:2999 TCOEF
void nl_tcoef(const NlConst& k, real w1, real w2, real w12, real k1, real k2, real k12, real dep, real* r, real* s) {
  *r = 0.f;
  *s = 1.f;
  if (!(w1 != 0.f) || !(k1 != 0.f)) return;
  const int itrf = static_cast<int>(k.t.ptriad[9]);
  const float grav = k.grav;
  const float dep_2 = dep * dep;
  const float dep_3 = pow3(dep);
  const float b = 1.f / 15.f;
  const float b2 = 2.f * b;
  const float b3 = b + 1.f / 3.f;
  if (itrf == 1) {
    *r = 0.75f * w1;
    *s = -dep * std::sqrt(grav * dep);
  } else if (itrf == 2) {
    const float p = std::copysign(maxs(std::fabs(k2 * k12), 1.e-20f), k2 * k12);
    const float kk = k2 + k12;
    *r = (0.5f + ((w2 * w12) / (grav * dep * p))) * (kk * kk);
    *s = (-2.f / grav) * ((grav * dep * k1) + (b2 * grav * dep_3 * pow3(k1)) - (b3 * dep_2 * k1 * (w1 * w1)));
  } else if (itrf == 3 || itrf == 4) {
    const float klm = k2 + k12;
    const float wlm2 = grav * klm * std::tanh(klm * dep);
    const float fac1 = std::fabs(klm) * dep * (std::fabs(klm) / std::fabs(k1));  // (..)**A1, A1 = 1. folds to x
    float fac2 = std::exp(-std::pow(fac1 / 5.5f, 0.4f));
    if (itrf == 3) fac2 = 1.f;
    const float p = std::copysign(maxs(std::fabs(w2 * w12), 1.e-20f), w2 * w12);
    *r = -(0.5f * fac2 * grav / p * (wlm2 * k2 * k12 + w1 * klm * (k2 * w12 + k12 * w2))) - 0.5f * fac2 * wlm2 / grav * (w2 * w12 - w1 * w1);
    *s = (w1 * w1 - wlm2) / (k1 - klm);
  }
}

bool nl_build_tables(const TInput& in, NlTables* tab, std::string* err) {
  NlConst& k = tab->k;
  const int32_t msc = in.msc, mdc = in.mdc;
  const float* sig = in.spcsig;
  Snl2Const& q = k.q;
  const float lam = q.dal1;  // PQUAD(1), parked there by nl_load_params
  if (in.iquad >= 1) {
    // SWAN 41.51 swancom4.ftn:60 FAC4WW
    const int32_t msc2 = static_cast<int32_t>(static_cast<float>(msc) / 2.0f);
    const int32_t msc1 = msc2 - 1;
    const float xis = sig[msc2 - 1] / sig[msc1 - 1];
    tab->xis = xis;
    q.snlc1 = 1.f / pow4(in.grav);
    const float lamm2 = (1.f - lam) * (1.f - lam);
    const float lamp2 = (1.f + lam) * (1.f + lam);
    const float delth3 = std::acos((lamm2 * lamm2 + 4.f - lamp2 * lamp2) / (4.f * lamm2));
    const float aux1 = std::sin(delth3);
    const float delth4 = std::asin(-aux1 * lamm2 / lamp2);
    q.dal1 = 1.f / pow4(1.f + lam);
    q.dal2 = 1.f / pow4(1.f - lam);
    q.dal3 = 2.f * q.dal1 * q.dal2;
    const float cidp = std::fabs(delth4 / in.ddir);
    q.idp = static_cast<int32_t>(cidp);
    q.idp1 = q.idp + 1;
    const float widp = cidp - static_cast<float>(q.idp);
    const float widp1 = 1.f - widp;
    const float cidm = std::fabs(delth3 / in.ddir);
    q.idm = static_cast<int32_t>(cidm);
    q.idm1 = q.idm + 1;
    const float widm = cidm - static_cast<float>(q.idm);
    const float widm1 = 1.f - widm;
    const float xisln = std::log(xis);
    q.isp = static_cast<int32_t>(std::log(1.f + lam) / xisln);
    q.isp1 = q.isp + 1;
    const float wisp = (1.f + lam - math::strict::powi(xis, q.isp)) / (math::strict::powi(xis, q.isp1) - math::strict::powi(xis, q.isp));
    const float wisp1 = 1.f - wisp;
    q.ism = static_cast<int32_t>(std::log(1.f - lam) / xisln);
    q.ism1 = q.ism - 1;
    const float wism = (math::strict::powi(xis, q.ism) - (1.f - lam)) / (math::strict::powi(xis, q.ism) - math::strict::powi(xis, q.ism1));
    const float wism1 = 1.f - wism;
    q.islow = 1 + q.ism1;
    q.ishgh = msc + q.isp1 - q.ism1;
    q.isclw = 1;
    q.ischg = msc - q.ism1;
    const int32_t mx = q.idm1 > q.idp1 ? q.idm1 : q.idp1;
    q.msc4mi = q.islow;
    q.msc4ma = q.ishgh;
    q.mdc4mi = 1 - mdc - mx;
    q.mdc4ma = mdc + mdc + mx;
    q.mscmax = q.msc4ma - q.msc4mi + 1;
    q.mdcmax = q.mdc4ma - q.mdc4mi + 1;
    q.awg[0] = widp * wisp;
    q.awg[1] = widp1 * wisp;
    q.awg[2] = widp * wisp1;
    q.awg[3] = widp1 * wisp1;
    q.awg[4] = widm * wism;
    q.awg[5] = widm1 * wism;
    q.awg[6] = widm * wism1;
    q.awg[7] = widm1 * wism1;
    tab->af11.assign(static_cast<size_t>(q.mscmax), 0.f);
    auto af = [&](int32_t is) -> float& { return tab->af11[static_cast<size_t>(is - q.msc4mi)]; };
    const float twopi = 2.f * in.pi;
    for (int32_t is = 1; is <= msc; ++is) af(is) = pow11(sig[is - 1] / twopi);
    float freq = sig[msc - 1] / twopi;
    for (int32_t is = msc + 1; is <= q.ishgh; ++is) {
      freq = freq * xis;
      af(is) = pow11(freq);
    }
    freq = sig[0] / twopi;
    for (int32_t is = 0; is >= q.islow; --is) {
      freq = freq / xis;
      af(is) = pow11(freq);
    }
    // swancom1.ftn:7601 FACHFR = 1. / XIS ** PWTAIL(1)
    q.fachfr = 1.f / std::pow(xis, in.pwtail[0]);
    q.jacobi = 2.f * in.pi;  // swancom4.ftn:1427
  }
  TriadConst& t = k.t;
  if (in.itriad == 1) {
    // SWAN 41.51 swancom4.ftn:3306-3345 FAC3WW ITRIAD = 1 interpolation sets
    const int32_t i2 = static_cast<int32_t>(static_cast<float>(msc) / 2.f);
    const int32_t i1 = i2 - 1;
    const float xis = sig[i2 - 1] / sig[i1 - 1];
    const float xisln = std::log(xis);
    auto P = [&](int n) { return math::strict::powi(xis, n); };
    t.isp[0] = static_cast<int32_t>(log_const(2.f) / xisln);
    t.isp1[0] = t.isp[0] + 1;
    t.wisp[0] = (2.f - P(t.isp[0])) / (P(t.isp1[0]) - P(t.isp[0]));
    t.wisp1[0] = 1.f - t.wisp[0];
    t.ism[0] = static_cast<int32_t>(log_const(0.5f) / xisln);
    t.ism1[0] = t.ism[0] - 1;
    t.wism[0] = (P(t.ism[0]) - 0.5f) / (P(t.ism[0]) - P(t.ism1[0]));
    t.wism1[0] = 1.f - t.wism[0];
    t.isp[1] = static_cast<int32_t>(log_const(3.f) / xisln);
    t.isp1[1] = t.isp[1] + 1;
    t.wisp[1] = (3.f - P(t.isp[1])) / (P(t.isp1[1]) - P(t.isp[1]));
    t.wisp1[1] = 1.f - t.wisp[1];
    const float third = 1.f / 3.f, twothird = 2.f / 3.f;
    t.ism[1] = static_cast<int32_t>(log_const(third) / xisln);
    t.ism1[1] = t.ism[1] - 1;
    t.wism[1] = (P(t.ism[1]) - third) / (P(t.ism[1]) - P(t.ism1[1]));
    t.wism1[1] = 1.f - t.wism[1];
    t.ism[2] = static_cast<int32_t>(log_const(twothird) / xisln);
    t.ism1[2] = t.ism[2] - 1;
    t.wism[2] = (P(t.ism[2]) - twothird) / (P(t.ism[2]) - P(t.ism1[2]));
    t.wism1[2] = 1.f - t.wism[2];
    t.lta_rows = msc + (t.isp1[0] > t.isp1[1] ? t.isp1[0] : t.isp1[1]);
    // SWLTA 3968-3974 directional window
    if (t.ptriad[7] != -1.f) {
      const float pwdth = t.ptriad[7] * in.pi / 180.f;
      t.idw = static_cast<int32_t>(std::lround(pwdth / (2.f * in.ddir)));
    } else {
      t.idw = -1;
    }
    tab->qtl2_len = 2 * msc;
  } else if (in.itriad == 5) {
    t.msc4d = msc * (msc - 1) / 2;
    tab->qtl1.assign(static_cast<size_t>(2 * t.msc4d), 0.f);  // QTRI1 = 0. (3615)
    int32_t j = 0;
    for (int32_t is1 = 1; is1 <= msc; ++is1)
      for (int32_t is2 = is1 + 1; is2 <= msc; ++is2) {
        const float sig3 = std::fabs(sig[is2 - 1] - sig[is1 - 1]);
        ++j;
        if (sig3 > sig[0]) {
          const float isb = std::log(sig3 / sig[0]) / in.frintf;
          int32_t is3 = static_cast<int32_t>(isb);
          const float wis = isb - static_cast<float>(is3);
          is3 = is3 + 1;
          tab->qtl1[static_cast<size_t>(j - 1)] = wis;
          tab->qtl1[static_cast<size_t>(j - 1 + t.msc4d)] = static_cast<float>(is3);
          if (is3 + 1 > msc) return fail(err, "FAC3WW: IS3+1 > MSC");
        }
      }
    tab->qtl2_len = 2 * t.msc4d;
  }
  return true;
}

int64_t nl_qtl2_point(const TInput& in, const NlTables& tab, real dep, real* out) {
  const NlConst& k = tab.k;
  const int32_t msc = in.msc;
  const float* sig = in.spcsig;
  std::vector<float> kw(static_cast<size_t>(msc)), cg(static_cast<size_t>(msc));
  const bool wet = dep > in.depmin;
  if (wet) {
    kscip1(msc, sig, dep, in.grav, kw.data(), cg.data());
  } else {
    for (int32_t i = 0; i < msc; ++i) {
      kw[static_cast<size_t>(i)] = -1.f;
      cg[static_cast<size_t>(i)] = 0.f;
    }
  }
  auto K = [&](int32_t is) { return kw[static_cast<size_t>(is - 1)]; };
  int64_t nan = 0;
  if (k.itriad == 1) {
    const TriadConst& t = k.t;
    for (int32_t i = 0; i < 2 * msc; ++i) out[i] = 0.f;
    const float cg1 = 1.f;
    for (int32_t is = 1; is <= msc; ++is) {
      const float w0 = sig[is - 1], wn0 = K(is);
      const float c0 = w0 / wn0;
      float wm, wnm, wpm, wnpm, r, s, rint;
      if (is > -t.ism1[0]) {
        wm = t.wism[0] * sig[is + t.ism1[0] - 1] + t.wism1[0] * sig[is + t.ism[0] - 1];
        wnm = t.wism[0] * K(is + t.ism1[0]) + t.wism1[0] * K(is + t.ism[0]);
      } else {
        wm = 0.f;
        wnm = 0.f;
      }
      if (wet) {
        nl_tcoef(k, w0, wm, wm, wn0, wnm, wnm, dep, &r, &s);
        rint = r / s;
      } else {
        rint = 0.f;
      }
      out[is - 1] = k.t.ptriad[0] * cg1 * c0 * (rint * rint);
      if (is > -t.ism1[1]) {
        wpm = t.wism[1] * sig[is + t.ism1[1] - 1] + t.wism1[1] * sig[is + t.ism[1] - 1];
        wnpm = t.wism[1] * K(is + t.ism1[1]) + t.wism1[1] * K(is + t.ism[1]);
      } else {
        wpm = 0.f;
        wnpm = 0.f;
      }
      if (is > -t.ism1[2]) {
        wm = t.wism[2] * sig[is + t.ism1[2] - 1] + t.wism1[2] * sig[is + t.ism[2] - 1];
        wnm = t.wism[2] * K(is + t.ism1[2]) + t.wism1[2] * K(is + t.ism[2]);
      } else {
        wm = 0.f;
        wnm = 0.f;
      }
      if (wet) {
        nl_tcoef(k, w0, wm, wpm, wn0, wnm, wnpm, dep, &r, &s);
        rint = r / s;
      } else {
        rint = 0.f;
      }
      out[msc + is - 1] = k.t.ptriad[0] * cg1 * c0 * (rint * rint);
    }
  } else if (k.itriad == 5) {
    const int32_t m4 = k.t.msc4d;
    const float p = k.t.ptriad[1];
    for (int32_t i = 0; i < 2 * m4; ++i) out[i] = 0.f;  // QTRI2 = 0. (3304)
    int32_t j = 0;
    for (int32_t is1 = 1; is1 <= msc; ++is1) {
      const float k1 = K(is1), cg1 = cg[static_cast<size_t>(is1 - 1)];
      for (int32_t is2 = is1 + 1; is2 <= msc; ++is2) {
        const float k2 = K(is2), cg2 = cg[static_cast<size_t>(is2 - 1)];
        ++j;
        const float wis = tab.qtl1[static_cast<size_t>(j - 1)];
        const int32_t is3 = static_cast<int32_t>(tab.qtl1[static_cast<size_t>(j - 1 + m4)]);
        if (is3 == 0) continue;  // SIG3 <= SPCSIG(1): QTRI1 / QTRI2 stay 0
        const float k3 = (1.f - wis) * K(is3) + wis * K(is3 + 1);
        const float km = (k1 + k2 + k3) / 3.f;
        float a = km * dep;
        float ft;
        if (a > 6.f) {
          ft = 1.f / a;
        } else {
          a = a * a;
          ft = 1.f / (1.f + a / (3.f + a / (5.f + a / (7.f + a / (9.f + a / 11.f)))));
        }
        const float f4 = pow4(ft);
        out[j - 1] = f4 * cg1 * std::pow(k1, p);
        out[j - 1 + m4] = f4 * cg2 * std::pow(k2, p);
        nan += std::isnan(out[j - 1]) + std::isnan(out[j - 1 + m4]);
      }
    }
  }
  return nan;
}

}  // namespace swg
