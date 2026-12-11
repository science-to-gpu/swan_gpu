// Stage-2 Full-SWAN Structured Executor test harness (lane stage2-s2-structured, M-S2W1).
// Supports:
//   --smoke                       : direct-API CPU+CUDA parity + fail-closed sentinel-immutability suite
//   --capsule <pre.0001.swgc>     : full capsule solve (CPU + CUDA) with optional --hot, --aux,
//                                   --srfb-pass2, --perms <N>, --mutant <id>, --json <path>
// Exit codes:
//   0 = PASS (exact 0-bit-diff parity)
//   1 = Numerical mismatch (exec ran cleanly, bit diffs > 0; expected for killed mutants)
//   2 = Load, admission, or runtime execution/CUDA error
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "abi/swg.h"
#include "s2/s2_case.h"
#include "s2/s2_exec.h"
#include "s2/s2_model.h"
#include "s2/s2_point.h"

#ifndef SWG_S2_MUTANTS
#define SWG_S2_MUTANTS 0
#endif

namespace {

using swg::real;
using namespace swg::s2;

uint32_t fbits(real x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

real u2f(uint32_t u) {
  real x = real(0.0f);
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

// Self-contained FIPS 180-4 SHA-256 (for echoing exact raw hotfile identity into JSON receipts).
std::string sha256_bytes_hex(const uint8_t* data, size_t len) {
  static constexpr uint32_t kK[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
  const size_t pad_len = ((len + 9u + 63u) / 64u) * 64u;
  std::vector<uint8_t> buf(pad_len, 0u);
  if (len > 0u) std::memcpy(buf.data(), data, len);
  buf[len] = 0x80u;
  for (int i = 0; i < 8; ++i) buf[pad_len - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xffu);
  for (size_t off = 0; off < pad_len; off += 64u) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      const size_t p = off + static_cast<size_t>(i) * 4u;
      w[i] = (static_cast<uint32_t>(buf[p]) << 24) | (static_cast<uint32_t>(buf[p + 1]) << 16) |
             (static_cast<uint32_t>(buf[p + 2]) << 8) | static_cast<uint32_t>(buf[p + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (int i = 0; i < 8; ++i) {
    for (int shift = 28; shift >= 0; shift -= 4) {
      out.push_back(kHex[(h[i] >> shift) & 0xfu]);
    }
  }
  return out;
}

bool sha256_file_hex(const std::string& path, std::string* hex_out, std::string* err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "sha256_file_hex: cannot open " + path;
    return false;
  }
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (in.bad()) {
    if (err) *err = "sha256_file_hex: read error on " + path;
    return false;
  }
  *hex_out = sha256_bytes_hex(bytes.data(), bytes.size());
  return true;
}

struct DiffSummary {
  int64_t bit_diffs = 0;
  int64_t nonfinite = 0;
  int64_t first_idx = -1;
  double max_abs = 0.0;
  real first_a = real(0.0f);
  real first_b = real(0.0f);
};

// Strict NaN/Inf-safe bit comparator: empty vectors fail and non-finite values NEVER match (NaN != NaN).
DiffSummary compare_vec(const std::vector<real>& a, const std::vector<real>& b) {
  DiffSummary d{};
  if (a.empty() || b.empty()) {
    d.bit_diffs = 1;
    return d;
  }
  const size_t n = (a.size() < b.size()) ? a.size() : b.size();
  if (a.size() != b.size()) {
    d.bit_diffs = static_cast<int64_t>(a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
  }
  for (size_t i = 0; i < n; ++i) {
    const bool fin = std::isfinite(a[i]) && std::isfinite(b[i]);
    if (!fin) ++d.nonfinite;
    if (!fin || fbits(a[i]) != fbits(b[i])) {
      ++d.bit_diffs;
      if (d.first_idx < 0) {
        d.first_idx = static_cast<int64_t>(i);
        d.first_a = a[i];
        d.first_b = b[i];
      }
      if (fin) {
        const double ad = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (ad > d.max_abs) d.max_abs = ad;
      }
    }
  }
  return d;
}

int64_t count_nonfinite(const std::vector<real>& a) {
  int64_t n = 0;
  for (real v : a) {
    if (!std::isfinite(v)) ++n;
  }
  return n;
}

// Build a valid, clean synthetic structured S2Case for direct-API smoke and fail-closed testing.
S2Case make_synthetic_case(int32_t mxc = 6, int32_t myc = 5, int32_t mdc = 12, int32_t msc = 8) {
  S2Case c{};
  S2Params& p = c.p;
  p.optg = 1;
  p.mxc = mxc;
  p.myc = myc;
  p.mcgrd = mxc * myc + 1;
  p.mdc = mdc;
  p.msc = msc;
  p.nb = mdc * msc;
  p.mcmvar = 45;
  p.icond = 0;
  p.itermx = 4;
  p.nstatc = 0;
  p.nstatm = 0;
  p.propsc = 1;
  p.propfl = 0;
  p.kspher = 0;
  p.kreptx = 0;
  p.oned = (myc == 1) ? 1 : 0;
  p.fulcir = 1;
  p.acupda = 1;
  p.brescl = 1;
  p.ladds = 0;
  p.igen = 3;
  p.iwind = 3;
  p.idrag = 1;
  p.iwcap = 1;
  p.iquad = 2;
  p.itriad = 0;
  p.ibiph = 1;
  p.isurf = 1;
  p.ibot = 1;
  p.icur = 0;
  p.idiffr = 0;
  p.lsetup = 0;
  p.lsrfb = 0;
  p.numobs = 0;
  p.irefr = 1;
  p.itfre = 1;
  p.have_wavage = true;
  p.wavage = real(0.0f);
  p.have_xnl_iq_search = true;
  p.xnl_iq_search = 0;
  p.have_xnl_cfg_present = true;
  p.xnl_cfg_present = 0;
  p.have_varwi = true;
  p.have_varfr = true;
  p.have_varwlv = true;
  p.have_varaice = true;
  p.have_varhice = true;
  p.have_varnpl = true;
  p.have_varmud = true;
  p.have_vartur = true;

  p.depmin = real(0.05f);
  p.dx = real(500.0f);
  p.dy = real(500.0f);
  p.pi = real(3.14159265358979323846f);
  p.pi2 = real(2.0f) * p.pi;
  p.ddir = p.pi2 / static_cast<real>(mdc);
  p.grav = real(9.81f);
  p.rho = real(1025.0f);
  p.u10 = real(12.0f);
  p.wdic = real(0.25f);
  p.alpc = real(0.0f);
  p.cospc = real(1.0f);
  p.sinpc = real(0.0f);
  p.xclen = p.dx * static_cast<real>(mxc - 1);
  p.yclen = p.dy * static_cast<real>(myc - 1);
  p.cdcap = real(99999.0f);
  p.uscap = real(99999.0f);
  p.cdfac = real(1.0f);

  // SWAN default parameter arrays
  p.pnums[0] = real(0.02f);
  p.pnums[1] = real(0.02f);
  p.pnums[2] = real(0.02f);
  p.pnums[3] = real(98.0f);
  p.pnums[14] = real(0.005f);
  p.pnums[15] = real(0.005f);
  p.pnums[19] = real(0.1f);
  p.pnums[20] = real(1.0f);  // SWSTPC
  p.pnums[22] = real(1.0e-6f);
  p.pnums[24] = real(1000.0f);
  p.pnums[29] = real(0.01f);
  p.pnums[36] = real(98.0f);

  p.pwind[0] = real(188.0f);
  p.pwind[1] = real(0.59f);
  p.pwind[2] = real(0.12f);
  p.pwind[3] = real(250.0f);
  p.pwind[4] = real(0.0023f);
  p.pwind[5] = real(-0.223f);
  p.pwind[6] = real(0.0f);
  p.pwind[7] = real(-0.56f);
  p.pwind[8] = real(0.13f);
  p.pwind[9] = real(0.0036f);
  p.pwind[10] = real(0.01f);
  p.pwind[11] = real(0.00123f);
  p.pwind[12] = real(0.28f);
  p.pwind[13] = real(0.011f);
  p.pwind[14] = real(1.28f);
  p.pwind[15] = real(1025.0f);
  p.pwind[16] = real(0.41f);
  p.pwind[17] = real(0.01f);
  p.pwind[18] = real(0.0015f);
  p.pwind[30] = real(0.0015f);

  p.pwcap[0] = real(2.36e-5f);
  p.pwcap[1] = real(3.02e-3f);
  p.pwcap[2] = real(2.0f);
  p.pwcap[3] = real(1.0f);
  p.pwcap[4] = real(0.0f);
  p.pwcap[8] = real(0.5f);
  p.pwcap[9] = real(1.0f);

  p.pbot[2] = real(0.038f);
  p.psurf[0] = real(1.0f);
  p.psurf[1] = real(0.73f);
  p.pquad[0] = real(0.25f);
  p.pquad[1] = real(3.0e7f);
  p.pquad[2] = real(5.5f);
  p.pquad[3] = real(0.833f);
  p.pquad[4] = real(-1.25f);
  p.pwtail[0] = real(4.0f);
  p.pwtail[1] = real(2.5f);
  p.pwtail[2] = real(5.0f);
  p.pwtail[3] = real(3.0f);
  p.pwtail[4] = real(0.33333334f);
  p.pwtail[5] = real(0.25f);
  p.pwtail[6] = real(0.5f);
  p.pwtail[7] = real(0.33333334f);
  p.ptriad[2] = real(10.0f);

  // COMPDA column assignments (exact SWAN 41.51 convention: slot 0 = Fortran dummy 1 for unused
  // dynamic columns; all allocated fixed columns are pairwise distinct and > 0).
  p.jdp1 = 1; p.jdp2 = 2; p.jdpsav = 3; p.jhs = 4; p.jhsibc = 5; p.jqb = 6;
  p.jubot = 7; p.jpbot = 8; p.jursel = 9; p.jbiph = 10; p.jbotlv = 11; p.jgamma = 12;
  p.justar = 13; p.jzel = 14; p.jtauw = 15; p.jwx2 = 16; p.jwy2 = 17;
  p.jvx1 = 18; p.jvx2 = 19; p.jvy1 = 20; p.jvy2 = 21; p.jwlv2 = 22;
  p.jdhs = 23; p.jdtm = 24; p.jsetup = 25;
  p.jfrc2 = 0; p.jnpla2 = 0; p.jturb2 = 0; p.jmudl1 = 0; p.jmudl2 = 0; p.jaice2 = 0; p.jhice2 = 0;

  // Spectral grid
  const real flow = p.pi2 * real(0.05f);
  const real fhig = p.pi2 * real(0.50f);
  p.frintf = std::log(fhig / flow) / static_cast<real>(msc - 1);
  p.xis = std::exp(p.frintf);
  p.frinth = std::sqrt(p.xis);
  c.spcsig.resize(static_cast<size_t>(msc));
  c.sigpow.resize(static_cast<size_t>(6 * msc));
  for (int32_t is = 0; is < msc; ++is) {
    const real s = (is == 0) ? flow : (c.spcsig[static_cast<size_t>(is - 1)] * p.xis);
    c.spcsig[static_cast<size_t>(is)] = s;
    real pw = s;
    for (int32_t k = 0; k < 6; ++k) {
      c.sigpow[static_cast<size_t>(k * msc + is)] = pw;
      pw = pw * s;
    }
  }
  c.spcdir.resize(static_cast<size_t>(6 * mdc));
  for (int32_t id = 0; id < mdc; ++id) {
    const real th = (static_cast<real>(id) + real(0.5f)) * p.ddir;
    const real ec = std::cos(th);
    const real es = std::sin(th);
    const size_t mdcu = static_cast<size_t>(mdc);
    const size_t idu = static_cast<size_t>(id);
    c.spcdir[0 * mdcu + idu] = th;
    c.spcdir[1 * mdcu + idu] = ec;
    c.spcdir[2 * mdcu + idu] = es;
    c.spcdir[3 * mdcu + idu] = ec * ec;
    c.spcdir[4 * mdcu + idu] = ec * es;
    c.spcdir[5 * mdcu + idu] = es * es;
  }

  // Grid & depth
  c.kgrpnt.resize(static_cast<size_t>(mxc * myc));
  c.xcgrid.resize(static_cast<size_t>(mxc * myc));
  c.ycgrid.resize(static_cast<size_t>(mxc * myc));
  c.compda_init.assign(static_cast<size_t>(p.mcmvar * p.mcgrd), real(0.0f));
  int32_t k = 2;
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      c.kgrpnt[static_cast<size_t>(iy * mxc + ix)] = k;
      c.xcgrid[static_cast<size_t>(iy * mxc + ix)] = static_cast<real>(ix) * p.dx;
      c.ycgrid[static_cast<size_t>(iy * mxc + ix)] = static_cast<real>(iy) * p.dy;
      const real dep = real(20.0f) - real(2.0f) * static_cast<real>(ix);
      c.compda_init[static_cast<size_t>(p.jdp1 * p.mcgrd + (k - 1))] = dep;
      c.compda_init[static_cast<size_t>(p.jdp2 * p.mcgrd + (k - 1))] = dep;
      c.compda_init[static_cast<size_t>(p.jdpsav * p.mcgrd + (k - 1))] = dep;
      c.compda_init[static_cast<size_t>(p.jbotlv * p.mcgrd + (k - 1))] = dep;
      c.compda_init[static_cast<size_t>(p.jgamma * p.mcgrd + (k - 1))] = p.psurf[1];
      if (ix == 0) c.compda_init[static_cast<size_t>(p.jhsibc * p.mcgrd + (k - 1))] = real(1.5f);
      ++k;
    }
  }

  // Initial boundary spectrum on West edge
  c.ac2_init.assign(static_cast<size_t>(p.mcgrd * p.nb), real(0.0f));
  for (int32_t iy = 0; iy < myc; ++iy) {
    const int32_t k1 = c.kgrpnt[static_cast<size_t>(iy * mxc + 0)];
    for (int32_t is = 0; is < msc; ++is) {
      const real s = c.spcsig[static_cast<size_t>(is)];
      const real e = real(0.05f) * std::exp(-real(2.0f) * (s - real(0.8f)) * (s - real(0.8f)));
      for (int32_t id = 0; id < mdc; ++id) {
        const real ec = c.spcdir[static_cast<size_t>(mdc + id)];
        if (ec > real(0.0f)) {
          c.ac2_init[static_cast<size_t>((k1 - 1) * p.nb + is * mdc + id)] = e * ec * ec;
        }
      }
    }
  }

  std::string err;
  if (!s2_finalize_host_tables(&c, &err)) {
    std::cerr << "make_synthetic_case finalize error: " << err << "\n";
    std::exit(2);
  }
  return c;
}

bool assert_refused_and_immutable(const S2Case& bad, const char* label, bool test_cuda) {
  const real sent_ac = u2f(0x3f123456u);
  const real sent_cd = u2f(0xbf654321u);
  S2State st{};
  st.ac2.assign(17, sent_ac);
  st.compda.assign(13, sent_cd);
  st.stats.iters_run = 777;
  const std::vector<real> orig_ac = st.ac2;
  const std::vector<real> orig_cd = st.compda;

  std::string err;
  if (s2_solve_cpu(bad, &st, &err)) {
    std::cerr << "FAIL [refusal CPU]: expected refusal for " << label << " but succeeded!\n";
    return false;
  }
  if (compare_vec(st.ac2, orig_ac).bit_diffs != 0 || compare_vec(st.compda, orig_cd).bit_diffs != 0 ||
      st.stats.iters_run != 777) {
    std::cerr << "FAIL [immutability CPU]: caller state mutated on refusal for " << label << "!\n";
    return false;
  }
  if (test_cuda) {
    err.clear();
    if (s2_solve_cuda(bad, &st, &err)) {
      std::cerr << "FAIL [refusal CUDA]: expected refusal for " << label << " but succeeded!\n";
      return false;
    }
    if (compare_vec(st.ac2, orig_ac).bit_diffs != 0 || compare_vec(st.compda, orig_cd).bit_diffs != 0 ||
        st.stats.iters_run != 777) {
      std::cerr << "FAIL [immutability CUDA]: caller state mutated on refusal for " << label << "!\n";
      return false;
    }
  }
  return true;
}

bool verify_cpu_cuda_and_perms(const S2Case& c, const char* label, bool has_cuda) {
  S2State st_cpu{}, st_gpu{};
  std::string err;
  if (!s2_solve_cpu(c, &st_cpu, &err, 0u)) {
    std::cerr << "FAIL [" << label << "] CPU solve error: " << err << "\n";
    return false;
  }
  if (has_cuda) {
    if (!s2_solve_cuda(c, &st_gpu, &err, 0u)) {
      std::cerr << "FAIL [" << label << "] CUDA solve error: " << err << "\n";
      return false;
    }
    const DiffSummary da = compare_vec(st_cpu.ac2, st_gpu.ac2);
    const DiffSummary dc = compare_vec(st_cpu.compda, st_gpu.compda);
    if (da.bit_diffs != 0 || dc.bit_diffs != 0) {
      std::cerr << "FAIL [" << label << "] CPU vs CUDA bit diffs: ac2=" << da.bit_diffs
                << " compda=" << dc.bit_diffs << "\n";
      return false;
    }
  }
  // 3-seed permuted-within-level DAG parity (BOTH AC2 AND COMPDA!)
  const uint32_t seeds[3] = {101u, 202u, 303u};
  for (uint32_t sd : seeds) {
    S2State sp{};
    if (!s2_solve_cpu(c, &sp, &err, sd) ||
        compare_vec(st_cpu.ac2, sp.ac2).bit_diffs != 0 ||
        compare_vec(st_cpu.compda, sp.compda).bit_diffs != 0) {
      std::cerr << "FAIL [" << label << "] CPU perm seed " << sd << " diverged!\n";
      return false;
    }
    if (has_cuda) {
      S2State sg{};
      if (!s2_solve_cuda(c, &sg, &err, sd) ||
          compare_vec(st_cpu.ac2, sg.ac2).bit_diffs != 0 ||
          compare_vec(st_cpu.compda, sg.compda).bit_diffs != 0) {
        std::cerr << "FAIL [" << label << "] CUDA perm seed " << sd << " diverged!\n";
        return false;
      }
    }
  }
  return true;
}

int run_smoke() {
  const bool has_cuda = s2_cuda_available();
  std::cout << "s2_exec_smoke: cuda=" << (has_cuda ? "yes" : "no") << "\n";

  // 1. Base 2D synthetic case + 3-seed perm parity
  S2Case base = make_synthetic_case(6, 5, 12, 8);
  if (!verify_cpu_cuda_and_perms(base, "base_2d", has_cuda)) return 1;

  // 2. Fail-closed admission + sentinel output immutability tests across EVERY boundary
  {
    S2Case b = base; b.p.have_wavage = false;
    if (!assert_refused_and_immutable(b, "missing_wavage", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.wavage = real(3600.0f);
    if (!assert_refused_and_immutable(b, "wavage_3600", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.wavage = std::numeric_limits<real>::quiet_NaN();
    if (!assert_refused_and_immutable(b, "wavage_nan", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.wavage = real(-1.0f);
    if (!assert_refused_and_immutable(b, "wavage_neg", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.xnl_iq_search = 1;
    if (!assert_refused_and_immutable(b, "xnl_iq_search_1", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.optg = 5;
    if (!assert_refused_and_immutable(b, "optg_5", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.propfl = 1;
    if (!assert_refused_and_immutable(b, "propfl_1", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iwind = 99;
    if (!assert_refused_and_immutable(b, "iwind_99", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iwcap = 99;
    if (!assert_refused_and_immutable(b, "iwcap_99", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iquad = 99;
    if (!assert_refused_and_immutable(b, "iquad_99", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.itriad = 99;
    if (!assert_refused_and_immutable(b, "itriad_99", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.isurf = 99;
    if (!assert_refused_and_immutable(b, "isurf_99", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.ibot = 99;
    if (!assert_refused_and_immutable(b, "ibot_99", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iwind = 8; b.p.have_aux_st6 = false;
    if (!assert_refused_and_immutable(b, "st6_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iveg = 1; b.p.have_aux_veg = false;
    if (!assert_refused_and_immutable(b, "veg_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iturbv = 1; b.p.have_aux_turb = false;
    if (!assert_refused_and_immutable(b, "turb_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.imud = 1; b.p.have_aux_mud = false;
    if (!assert_refused_and_immutable(b, "mud_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iice = 3; b.p.have_aux_ice = false;
    if (!assert_refused_and_immutable(b, "ice_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.ibrag = 1; b.p.have_aux_brag = false;
    if (!assert_refused_and_immutable(b, "brag_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iqcm = 1; b.p.have_aux_qcm = false;
    if (!assert_refused_and_immutable(b, "qcm_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.numobs = 1; b.p.have_aux_obs = false;
    if (!assert_refused_and_immutable(b, "obs_missing_aux", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.lsetup = 3;
    if (!assert_refused_and_immutable(b, "lsetup_3", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.nstatc = 1; b.p.dt = real(0.0f);
    if (!assert_refused_and_immutable(b, "nstatc_dt_zero", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.lsrfb = 1; b.p.srfb_ntf = 5; b.p.srfb_dfiem = real(0.01f); b.p.srfb_nmax = 100;
    if (!assert_refused_and_immutable(b, "lsrfb_pass2_missing_ebig", has_cuda)) return 1;
  }
#if !defined(SWG_S2_MUTANTS) || !SWG_S2_MUTANTS
  {
    S2Case b = base; b.p.mutant = 1;
    if (!assert_refused_and_immutable(b, "release_mutant_refused", has_cuda)) return 1;
  }
#endif

  // 2b. A3 direct-entry malformed schedule, switch & column-index refusal probes (CPU+CUDA)
  {
    S2Case b = base;
    for (int32_t s = 0; s < 4; ++s) {
      b.sched[s].level_ptr.assign(1, 0);
      b.sched[s].level_ix.clear();
      b.sched[s].level_iy.clear();
    }
    if (!assert_refused_and_immutable(b, "sched_empty_level_ptr", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.acupda = 7;
    if (!assert_refused_and_immutable(b, "acupda_7", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.jhs = b.p.mcmvar;
    if (!assert_refused_and_immutable(b, "jhs_eq_mcmvar", has_cuda)) return 1;
  }
  {
    S2Case b = base;
    if (b.sched[0].level_ix.size() >= 2) {
      b.sched[0].level_ix[1] = b.sched[0].level_ix[0];
      b.sched[0].level_iy[1] = b.sched[0].level_iy[0];
    }
    if (!assert_refused_and_immutable(b, "sched_dup_task", has_cuda)) return 1;
  }
  {
    S2Case b = base;
    // Reverse task order across levels to violate RAW upwind dependency
    std::reverse(b.sched[0].level_ix.begin(), b.sched[0].level_ix.end());
    std::reverse(b.sched[0].level_iy.begin(), b.sched[0].level_iy.end());
    if (!assert_refused_and_immutable(b, "sched_reversed_raw_violation", has_cuda)) return 1;
  }
  // 2c. A1/A2 authoritative missingness & VAR*<->column consistency refusal probes
  {
    S2Case b = base; b.p.iquad = 51; b.p.have_xnl_iq_search = false; b.p.xnl_iq_search = 0;
    b.p.have_xnl_cfg_present = true; b.p.xnl_cfg_present = 0;
    if (!assert_refused_and_immutable(b, "xnl_missing_iq_search", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iquad = 51; b.p.have_xnl_iq_search = true; b.p.xnl_iq_search = 0;
    b.p.have_xnl_cfg_present = false; b.p.xnl_cfg_present = 0;
    if (!assert_refused_and_immutable(b, "xnl_missing_cfg_exists", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iquad = 51; b.p.have_xnl_iq_search = true; b.p.xnl_iq_search = 1;
    b.p.have_xnl_cfg_present = true; b.p.xnl_cfg_present = 0;
    if (!assert_refused_and_immutable(b, "xnl_iq_search_nonzero", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iquad = 51; b.p.have_xnl_iq_search = true; b.p.xnl_iq_search = 0;
    b.p.have_xnl_cfg_present = true; b.p.xnl_cfg_present = 1;
    if (!assert_refused_and_immutable(b, "xnl_cfg_present_nonzero", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iice = 2; b.p.have_varaice = false;
    if (!assert_refused_and_immutable(b, "iice2_missing_varaice", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iice = 0; b.p.jaice2 = 29; b.p.have_varaice = false;
    if (!assert_refused_and_immutable(b, "jaice2_alloc_missing_varaice", has_cuda)) return 1;
  }
  {
    // A2 sibling: VARAICE=0 while JAICE2>0 allocated (swanpre1.ftn:4510-4513)
    S2Case b = base; b.p.iice = 2; b.p.have_varaice = true; b.p.varaice = 0; b.p.jaice2 = 29;
    if (!assert_refused_and_immutable(b, "varaice0_jaice2_alloc", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iice = 3; b.p.have_aux_ice = true; b.p.have_varhice = false;
    if (!assert_refused_and_immutable(b, "iice3_missing_varhice", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iice = 3; b.p.have_aux_ice = true; b.p.have_varhice = true;
    b.p.varhice = 0; b.p.jhice2 = 30;
    if (!assert_refused_and_immutable(b, "varhice0_jhice2_alloc", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iveg = 1; b.p.have_aux_veg = true; b.p.veg_ilmax = 1;
    b.veg_layers = {swg::phys::VegLayer{real(1.0f), real(0.02f), real(50.0f), real(1.0f)}};
    b.p.have_varnpl = false;
    if (!assert_refused_and_immutable(b, "iveg1_missing_varnpl", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iveg = 1; b.p.have_aux_veg = true; b.p.veg_ilmax = 1;
    b.veg_layers = {swg::phys::VegLayer{real(1.0f), real(0.02f), real(50.0f), real(1.0f)}};
    b.p.have_varnpl = true; b.p.varnpl = 0; b.p.jnpla2 = 31;
    if (!assert_refused_and_immutable(b, "varnpl0_jnpla2_alloc", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.imud = 1; b.p.have_aux_mud = true; b.p.have_varmud = false;
    if (!assert_refused_and_immutable(b, "imud1_missing_varmud", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.imud = 1; b.p.have_aux_mud = true; b.p.have_varmud = true;
    b.p.varmud = 0; b.p.jmudl1 = 32; b.p.jmudl2 = 33;
    if (!assert_refused_and_immutable(b, "varmud0_jmudl2_alloc", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iturbv = 1; b.p.have_aux_turb = true; b.p.have_vartur = false;
    if (!assert_refused_and_immutable(b, "iturbv1_missing_vartur", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iturbv = 1; b.p.have_aux_turb = true; b.p.have_vartur = true;
    b.p.vartur = 0; b.p.turb.vartur = 0; b.p.jturb2 = 34;
    if (!assert_refused_and_immutable(b, "vartur0_jturb2_alloc", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.ibot = 1; b.p.have_varfr = true; b.p.varfr = 0; b.p.jfrc2 = 35;
    if (!assert_refused_and_immutable(b, "varfr0_jfrc2_alloc", has_cuda)) return 1;
  }

  // 2c-ii. A3 Pass-2 direct-entry family checks: duplicate active J* columns + short active arrays
  {
    S2Case b = base; b.p.jhs = b.p.jdp2;
    if (!assert_refused_and_immutable(b, "dup_col_jhs_eq_jdp2", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.jqb = b.p.jubot;
    if (!assert_refused_and_immutable(b, "dup_col_jqb_eq_jubot", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.af11.resize(1);
    if (!assert_refused_and_immutable(b, "dia_short_af11", has_cuda)) return 1;
  }
  {
    // Pass-3 Facet 1(d) #1: mutated snl2.ischg after finalize (must be caught by re-derivation)
    S2Case b = base; b.p.snl2.ischg = b.p.msc + 40;
    if (!assert_refused_and_immutable(b, "snl2_mutated_ischg", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.p.iquad = 4;
    std::string ferr;
    if (!s2_finalize_host_tables(&b, &ferr)) {
      std::cerr << "FAIL [setup mdia4]: " << ferr << "\n";
      return 1;
    }
    {
      S2Case b1 = b; b1.dia4_af11_pool.resize(1);
      if (!assert_refused_and_immutable(b1, "mdia4_short_pool", has_cuda)) return 1;
    }
    {
      S2Case b2 = b; b2.dia4_comps[0].islow -= 50;
      if (!assert_refused_and_immutable(b2, "mdia4_mutated_islow", has_cuda)) return 1;
    }
  }
  {
    S2Case b = base; b.p.iquad = 51; b.p.have_xnl_iq_search = true; b.p.xnl_iq_search = 0;
    b.p.have_xnl_cfg_present = true; b.p.xnl_cfg_present = 0;
    std::string ferr;
    if (!s2_finalize_host_tables(&b, &ferr)) {
      std::cerr << "FAIL [setup xnl51]: " << ferr << "\n";
      return 1;
    }
    {
      S2Case b1 = b; b1.xnl_db.tables[0].quad_nloc.resize(1);
      if (!assert_refused_and_immutable(b1, "xnl_short_quad_nloc", has_cuda)) return 1;
    }
    {
      // Pass-3 Facet 1(d) #3: mutated XNL quad_ik2 index entry
      S2Case b2 = b;
      if (!b2.xnl_db.tables[0].quad_ik2.empty()) b2.xnl_db.tables[0].quad_ik2[0] = (1 << 20);
      if (!assert_refused_and_immutable(b2, "xnl_mutated_quad_ik2", has_cuda)) return 1;
    }
  }
  {
    S2Case b = base; b.p.itriad = 1;
    std::string ferr;
    if (!s2_finalize_host_tables(&b, &ferr)) {
      std::cerr << "FAIL [setup lta1]: " << ferr << "\n";
      return 1;
    }
    {
      S2Case b1 = b; b1.qtl2.resize(1);
      if (!assert_refused_and_immutable(b1, "lta_short_qtl2", has_cuda)) return 1;
    }
    {
      S2Case b2 = b; b2.p.triad.lta_rows += 100;
      if (!assert_refused_and_immutable(b2, "lta_mutated_rows", has_cuda)) return 1;
    }
  }
  {
    S2Case b = base; b.p.itriad = 2;
    std::string ferr;
    if (!s2_finalize_host_tables(&b, &ferr)) {
      std::cerr << "FAIL [setup spb2]: " << ferr << "\n";
      return 1;
    }
    {
      S2Case b1 = b; b1.qtl1_is3.resize(1);
      if (!assert_refused_and_immutable(b1, "spb_short_qtl1_is3", has_cuda)) return 1;
    }
    {
      // Pass-3 Facet 1(d) #2: mutated qtl1_is3 entry to 100000 (would SEGV in swftim_point)
      S2Case b2 = b; b2.qtl1_is3[0] = 100000;
      if (!assert_refused_and_immutable(b2, "spb_mutated_qtl1_is3", has_cuda)) return 1;
    }
  }
  {
    S2Case b = base; b.p.itriad = 5; b.p.tcoll = 1;
    std::string ferr;
    if (!s2_finalize_host_tables(&b, &ferr)) {
      std::cerr << "FAIL [setup dcta5]: " << ferr << "\n";
      return 1;
    }
    b.qtl1.resize(1);
    if (!assert_refused_and_immutable(b, "dcta_short_qtl1", has_cuda)) return 1;
  }
  {
    S2Case b = base; b.nbgrpt = 2; b.bgridp.assign(6, 2);
    if (!assert_refused_and_immutable(b, "bgridp_short", has_cuda)) return 1;
  }
  {
    // Pass-3 Facet 1(c): BGRIDP int32 wrap (6 * 715827883 == 2 mod 2^32)
    S2Case b = base; b.nbgrpt = 715827883; b.bgridp.assign(2, 1);
    if (!assert_refused_and_immutable(b, "bgridp_i32_wrap", has_cuda)) return 1;
  }
  {
    // Pass-3 Nits 1 & 2: absurd msc / mcmvar must fail in Phase 1 before ANY overflow or allocation
    S2Case b1 = base; b1.p.msc = 100000000; b1.p.itriad = 5;
    if (!assert_refused_and_immutable(b1, "absurd_msc_overflow", has_cuda)) return 1;
    S2Case b2 = base; b2.p.mcmvar = 2000000000;
    if (!assert_refused_and_immutable(b2, "absurd_mcmvar_overflow", has_cuda)) return 1;
  }
  {
    S2Case b = base;
    swg::phys::ObstacleDesc ob{};
    ob.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kConst);
    ob.trcoef[0] = real(0.5f);
    s2_attach_obstacles(&b, {ob}, {{real(250.0f), real(250.0f)}}, {{real(-10.0f), real(500.0f)}});
    S2Case b_x = b; b_x.obst_xcrp[0].resize(1);
    if (!assert_refused_and_immutable(b_x, "obst_short_xcrp", has_cuda)) return 1;
    S2Case b_c = b; b_c.cross[0] = 2;
    if (!assert_refused_and_immutable(b_c, "obst_cross_oob", has_cuda)) return 1;
  }
  {
    // QCM/GEN4 short array family probes (exact Pass-2 memory-safety reproducer: qcm_kx/wsave/xpd/depth)
    S2Case qbase = make_synthetic_case(6, 5, 12, 8);
    qbase.p.igen = 4; qbase.p.iqcm = 1; qbase.p.isurf = 1; qbase.p.iwind = 0; qbase.p.iwcap = 0; qbase.p.iquad = 0;
    qbase.nbgrpt = 5;
    qbase.bgridp.assign(30, 0);
    for (int32_t iy = 0; iy < 5; ++iy) {
      qbase.bgridp[static_cast<size_t>(6 * iy + 0)] = qbase.kgrpnt[static_cast<size_t>(iy * 6 + 0)];
      qbase.bgridp[static_cast<size_t>(6 * iy + 1)] = 1;
    }
    std::vector<real> qdep(30, real(12.0f));
    swg::phys::qcm::InGrid gd{}, gempty{};
    gd.igtype = 1; gd.mxg = 6; gd.myg = 5;
    gd.xpg = real(0.0f); gd.ypg = real(0.0f); gd.cospg = real(1.0f); gd.sinpg = real(0.0f);
    gd.dxg = qbase.p.dx; gd.dyg = qbase.p.dy; gd.excfld = real(-99.0f); gd.arr = qdep.data();
    swg::phys::qcm::QcmInitIn qin{};
    qin.mdc = qbase.p.mdc; qin.msc = qbase.p.msc; qin.mcgrd = qbase.p.mcgrd;
    qin.nbgrpt = qbase.nbgrpt; qin.bgridp = qbase.bgridp.data();
    qin.ac2 = qbase.ac2_init.data();
    qin.dep2 = qbase.compda_init.data() + static_cast<size_t>(qbase.p.jdp2) * static_cast<size_t>(qbase.p.mcgrd);
    qin.spcsig = qbase.spcsig.data(); qin.spcdir = qbase.spcdir.data();
    qin.frintf = qbase.p.frintf; qin.ddir = qbase.p.ddir; qin.grav = qbase.p.grav;
    qin.depmin = qbase.p.depmin; qin.pi = qbase.p.pi; qin.pi2 = qbase.p.pi2; qin.fulcir = true;
    qin.pscat[0] = real(1.0f); qin.pscat[1] = real(99999.0f); qin.pscat[6] = real(1.5f);
    qin.mkxc = -1; qin.mkyc = -1; qin.isurf = qbase.p.isurf; qin.igen = qbase.p.igen;
    qin.pnums2 = qbase.p.pnums[1];
    std::string qerr;
    // Pass-3 Facet 1(a) #1: s2_attach_qcm MUST refuse mxg == 1 (1x5 depth grid)
    {
      S2Case qbad_mxg1 = qbase;
      std::vector<real> qdep_1x5(5, real(12.0f));
      swg::phys::qcm::InGrid gd1 = gd;
      gd1.mxg = 1; gd1.myg = 5; gd1.arr = qdep_1x5.data();
      std::string aerr;
      if (s2_attach_qcm(&qbad_mxg1, qin, gd1, gempty, gempty, gempty, &aerr)) {
        std::cerr << "FAIL [qcm_attach_mxg1]: expected s2_attach_qcm refusal for mxg==1\n";
        return 1;
      }
    }
    // Pass-4 Class A: s2_attach_qcm MUST refuse out-of-range cospg/sinpg (3e38/-3e38 -> svalqi NaN, and 2.0)
    {
      S2Case qbad = qbase;
      swg::phys::qcm::InGrid grot = gd;
      grot.cospg = real(3.0e38f); grot.sinpg = real(-3.0e38f);
      std::string aerr;
      if (s2_attach_qcm(&qbad, qin, grot, gempty, gempty, gempty, &aerr)) {
        std::cerr << "FAIL [qcm_attach_cospg_3e38]: expected s2_attach_qcm refusal\n";
        return 1;
      }
      grot.cospg = real(2.0f); grot.sinpg = real(0.0f);
      if (s2_attach_qcm(&qbad, qin, grot, gempty, gempty, gempty, &aerr)) {
        std::cerr << "FAIL [qcm_attach_cospg_2]: expected s2_attach_qcm refusal\n";
        return 1;
      }
    }
    if (!s2_attach_qcm(&qbase, qin, gd, gempty, gempty, gempty, &qerr) || !s2_admissible(qbase, &qerr)) {
      std::cerr << "FAIL [setup qcm_base]: " << qerr << "\n";
      return 1;
    }
    { S2Case b = qbase; b.qcm_kx.resize(1);
      if (!assert_refused_and_immutable(b, "qcm_short_kx", has_cuda)) return 1; }
    { S2Case b = qbase; b.qcm_wsave.resize(1);
      if (!assert_refused_and_immutable(b, "qcm_short_wsave", has_cuda)) return 1; }
    { S2Case b = qbase; b.qcm_xpd.resize(1);
      if (!assert_refused_and_immutable(b, "qcm_short_xpd", has_cuda)) return 1; }
    { S2Case b = qbase; b.qcm_depth_arr.resize(1);
      if (!assert_refused_and_immutable(b, "qcm_short_depth_arr", has_cuda)) return 1; }
    // Pass-3 Facet 1(a) #2 & #3: post-attach g_depth.mxg=1,myg=30 & dxg=0
    { S2Case b = qbase; b.qcm.g_depth.mxg = 1; b.qcm.g_depth.myg = 30;
      if (!assert_refused_and_immutable(b, "qcm_post_attach_mxg1", has_cuda)) return 1; }
    { S2Case b = qbase; b.qcm.g_depth.dxg = real(0.0f);
      if (!assert_refused_and_immutable(b, "qcm_post_attach_dxg0", has_cuda)) return 1; }
    // Pass-3 Facet 1(b): stale p.isurf=0 after ISURF=1 attach, mutated plan_ft.iw, missing qcm_init_in
    { S2Case b = qbase; b.p.isurf = 0;
      if (!assert_refused_and_immutable(b, "qcm_stale_isurf0", has_cuda)) return 1; }
    { S2Case b = qbase; b.qcm.plan_ft.iw += 1;
      if (!assert_refused_and_immutable(b, "qcm_mutated_plan_iw", has_cuda)) return 1; }
    { S2Case b = qbase; b.has_qcm_init_in = false;
      if (!assert_refused_and_immutable(b, "qcm_missing_init_in", has_cuda)) return 1; }
    // Pass-4 Class A: post-attach cospg/sinpg out of [-1, 1] & huge svalqi coordinates (> 1e17)
    { S2Case b = qbase; b.qcm.g_depth.cospg = real(3.0e38f); b.qcm.g_depth.sinpg = real(-3.0e38f);
      if (!assert_refused_and_immutable(b, "qcm_post_attach_cospg_3e38", has_cuda)) return 1; }
    { S2Case b = qbase; b.qcm.g_depth.cospg = real(2.0f);
      if (!assert_refused_and_immutable(b, "qcm_post_attach_cospg_2", has_cuda)) return 1; }
    { S2Case b = qbase; b.qcm.g_depth.xpg = real(-3.0e38f);
      if (!assert_refused_and_immutable(b, "qcm_post_attach_xpg_huge", has_cuda)) return 1; }
    { S2Case b = qbase; b.xcgrid[0] = real(3.0e38f);
      if (!assert_refused_and_immutable(b, "qcm_xcgrid_huge", has_cuda)) return 1; }
    { S2Case b = qbase; b.p.xpc = real(3.0e38f); b.qcm.xpc = real(3.0e38f);
      if (!assert_refused_and_immutable(b, "qcm_xpc_huge", has_cuda)) return 1; }
  }
  {
    // SHA-256 self-check ("abc" -> FIPS 180-4 test vector)
    const uint8_t abc[3] = {'a', 'b', 'c'};
    if (sha256_bytes_hex(abc, 3) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
      std::cerr << "FAIL [sha256 self-check]\n";
      return 1;
    }
  }

  // 2d. A3 loader length-1 PNUMS refusal probe via minimal in-memory EntrySource
  {
    class ShortPnumsSource final : public swg::EntrySource {
     public:
      int32_t i_one = 1, i_six = 6, i_five = 5, i_mc = 31, i_mdc = 12, i_msc = 8, i_mv = 45, i_zero = 0, i_three = 3;
      float f_one = 1.0f, f_zero = 0.0f, f_pnums_short[1] = {0.02f};
      const void* find(const std::string& name, swg::EntryMeta* m) const override {
        auto set_i = [&](const int32_t* p) -> const void* {
          *m = swg::EntryMeta{}; m->name = name; m->klass = SWG_CASE; m->dtype = SWG_I32; m->rank = 0; return p;
        };
        auto set_f = [&](const float* p) -> const void* {
          *m = swg::EntryMeta{}; m->name = name; m->klass = SWG_CASE; m->dtype = SWG_F32; m->rank = 0; return p;
        };
        if (name == "OPTG" || name == "ITERMX" || name == "PROPSC" || name == "FULCIR" ||
            name == "ACUPDA" || name == "BRESCL" || name == "IREFR" || name == "ITFRE" ||
            name == "IBIPH") return set_i(&i_one);
        if (name == "MXC") return set_i(&i_six);
        if (name == "MYC") return set_i(&i_five);
        if (name == "MCGRD") return set_i(&i_mc);
        if (name == "MDC") return set_i(&i_mdc);
        if (name == "MSC") return set_i(&i_msc);
        if (name == "MCMVAR") return set_i(&i_mv);
        if (name == "IGEN") return set_i(&i_three);
        if (name == "ICOND" || name == "NSTATC" || name == "KSPHER" || name == "KREPTX" ||
            name == "ONED" || name == "IWIND" || name == "IWCAP" || name == "IQUAD" ||
            name == "ITRIAD" || name == "ISURF" || name == "IBOT" || name == "ICUR" ||
            name == "IDIFFR" || name == "LSETUP" || name == "NUMOBS") return set_i(&i_zero);
        if (name == "WAVAGE") return set_f(&f_zero);
        if (name == "DEPMIN" || name == "DX" || name == "DY" || name == "DDIR" ||
            name == "FRINTF" || name == "FRINTH" || name == "GRAV" || name == "PI") return set_f(&f_one);
        if (name == "PNUMS") {
          *m = swg::EntryMeta{}; m->name = name; m->klass = SWG_CASE; m->dtype = SWG_F32; m->rank = 1; m->shape[0] = 1; m->lbound[0] = 1;
          return f_pnums_short;
        }
        return nullptr;
      }
    };
    ShortPnumsSource src;
    S2Case bad_cap{};
    std::string lerr;
    if (s2_load_capsule(src, &bad_cap, &lerr) || lerr.find("short f32 array PNUMS") == std::string::npos) {
      std::cerr << "FAIL [A3 short PNUMS]: expected refusal with short f32 array PNUMS, got err=" << lerr << "\n";
      return 1;
    }
  }

  // 2e. A5 NaN-safe comparator self-check (NaN == NaN MUST be rejected!)
  {
    const real nan_v = std::numeric_limits<real>::quiet_NaN();
    const DiffSummary dn = compare_vec({nan_v}, {nan_v});
    if (dn.bit_diffs != 1 || dn.nonfinite != 1) {
      std::cerr << "FAIL [A5 NaN comparator]: identical NaNs must report bit_diffs=1 nonfinite=1\n";
      return 1;
    }
    if (compare_vec({}, {}).bit_diffs == 0) {
      std::cerr << "FAIL [A5 empty comparator]: empty vectors must fail\n";
      return 1;
    }
  }

  // 2f. A7 exact REAL*8 DT HJLIM C_HJ bit-pattern proof (SWAN 41.51 swancom1.ftn:8117, DT=60s, sigma=5.50)
  {
    const real pi2_f = u2f(0x40c90fdbu);
    const real c_hj = s2_hjlim_c_hj(pi2_f, 60.0, real(5.50f));
    if (fbits(c_hj) != 0x3B8011BBu) {
      std::cerr << "FAIL [A7 HJLIM REAL*8 DT]: expected 0x3B8011BB, got 0x"
                << std::hex << fbits(c_hj) << std::dec << "\n";
      return 1;
    }
  }

  // 2g. A4 S2Case copy/move pointer-isolation proof (obstacles + QCM + XNL views; mutate & destroy source)
  {
    S2Case orig = make_synthetic_case(6, 5, 12, 8);
    swg::phys::ObstacleDesc ob{};
    ob.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kConst);
    ob.trcoef[0] = real(0.5f);
    ob.rftyp1 = 1; ob.rfcoef[0] = real(0.3f);
    s2_attach_obstacles(&orig, {ob}, {{real(250.0f), real(250.0f)}}, {{real(-10.0f), real(500.0f)}});
    orig.qcm_kx = {real(0.1f), real(0.2f)};
    orig.qcm_ky = {real(0.3f), real(0.4f)};
    orig.qcm_wsave = {1.0, 2.0};
    orig.qcm_depth_arr = {real(5.0f), real(6.0f)};
    swg::phys::xnl::XnlSpectralHost gs{};
    gs.q_sig = orig.spcsig;
    gs.q_f = orig.spcsig;
    orig.xnl_db.grid_specs.push_back(std::move(gs));
    orig.rebind_views();

    S2State st_orig{};
    std::string err;
    if (!s2_solve_cpu(orig, &st_orig, &err, 0u)) {
      std::cerr << "FAIL [A4 orig solve]: " << err << "\n";
      return 1;
    }
    S2Case moved_case{};
    {
      S2Case copy_case(orig);
      // Mutate and wipe source completely to prove zero pointer aliasing (incl. QCM kx *= 1.125!)
      orig.obst_xcrp[0][0] = real(99999.0f);
      orig.obst_ycrp[0][0] = real(-99999.0f);
      orig.qcm_kx[0] = orig.qcm_kx[0] * real(1.125f);
      orig.xnl_db.grid_specs[0].q_sig[0] = real(123.0f);
      orig = S2Case{};
      moved_case = std::move(copy_case);
    }
    if (moved_case.obsts[0].xcrp != moved_case.obst_xcrp[0].data() ||
        moved_case.obsts[0].ycrp != moved_case.obst_ycrp[0].data() ||
        moved_case.qcm.kx != moved_case.qcm_kx.data() ||
        moved_case.qcm.ky != moved_case.qcm_ky.data() ||
        moved_case.qcm.wsave != moved_case.qcm_wsave.data() ||
        moved_case.qcm.g_depth.arr != moved_case.qcm_depth_arr.data() ||
        moved_case.qcm.spcsig != moved_case.spcsig.data() ||
        moved_case.qcm_kx[0] != real(0.1f) ||
        moved_case.xnl_db.grid_specs[0].view.q_sig != moved_case.xnl_db.grid_specs[0].q_sig.data() ||
        moved_case.xnl_db.grid_specs[0].q_sig[0] != moved_case.spcsig[0]) {
      std::cerr << "FAIL [A4 pointer rebind]: internal views not rebound to owning case\n";
      return 1;
    }
    S2State st_moved{};
    if (!s2_solve_cpu(moved_case, &st_moved, &err, 0u) ||
        compare_vec(st_orig.ac2, st_moved.ac2).bit_diffs != 0 ||
        compare_vec(st_orig.compda, st_moved.compda).bit_diffs != 0) {
      std::cerr << "FAIL [A4 copy/move isolation]: copied/moved case diverged after source mutation/destruction\n";
      return 1;
    }
    if (has_cuda) {
      S2State st_moved_gpu{};
      if (!s2_solve_cuda(moved_case, &st_moved_gpu, &err, 0u) ||
          compare_vec(st_orig.ac2, st_moved_gpu.ac2).bit_diffs != 0 ||
          compare_vec(st_orig.compda, st_moved_gpu.compda).bit_diffs != 0) {
        std::cerr << "FAIL [A4 CUDA copy/move isolation]: GPU moved case diverged\n";
        return 1;
      }
    }
  }

  // 3. Synthetic option coverage smoke (ONED=1, KREPTX=1, IREFR=0, ITFRE=0, BRESCL=0, IGEN=1/2, ITURBV=1, IBRAG=1..4)
  {
    S2Case c = make_synthetic_case(8, 1, 12, 8);
    c.p.oned = 1;
    std::string err;
    if (!s2_finalize_host_tables(&c, &err) || !verify_cpu_cuda_and_perms(c, "oned_1", has_cuda)) return 1;
  }
  {
    S2Case c = make_synthetic_case(6, 5, 12, 8);
    c.p.kreptx = 1; c.p.irefr = 0; c.p.itfre = 0; c.p.brescl = 0;
    std::string err;
    if (!s2_finalize_host_tables(&c, &err) || !verify_cpu_cuda_and_perms(c, "kreptx_norefr_nobrescl", has_cuda)) return 1;
  }
  {
    S2Case c = make_synthetic_case(6, 5, 12, 8);
    c.p.igen = 1; c.p.iwind = 1; c.p.iwcap = 0; c.p.iquad = 0;
    std::string err;
    if (!s2_finalize_host_tables(&c, &err) || !verify_cpu_cuda_and_perms(c, "igen1_iwind1", has_cuda)) return 1;
  }
  {
    S2Case c = make_synthetic_case(6, 5, 12, 8);
    c.p.igen = 2; c.p.iwind = 2; c.p.iwcap = 0; c.p.iquad = 0;
    std::string err;
    if (!s2_finalize_host_tables(&c, &err) || !verify_cpu_cuda_and_perms(c, "igen2_iwind2", has_cuda)) return 1;
  }
  {
    S2Case c = make_synthetic_case(6, 5, 12, 8);
    c.p.iturbv = 1; c.p.have_aux_turb = true;
    c.p.turb.pturbv1 = real(0.01f); c.p.turb.pturbv2 = real(0.004f);
    c.p.turb.vartur = 0; c.p.turb.turb_const = real(0.005f);
    std::string err;
    if (!s2_finalize_host_tables(&c, &err) || !verify_cpu_cuda_and_perms(c, "iturbv_1", has_cuda)) return 1;
  }
  {
    S2Case c = make_synthetic_case(5, 4, 8, 6);
    c.p.ibrag = 2; c.p.have_aux_brag = true;
    c.p.brag.ibrag = 2; c.p.brag.pbrag1 = real(1.0f); c.p.brag.pbrag2 = real(2.0f);
    c.p.brag.mkbx = 4; c.p.brag.mkby = 4; c.p.brag.dkbx = real(0.05f); c.p.brag.dkby = real(0.05f);
    c.fb.assign(static_cast<size_t>(4 * 4 * c.p.mcgrd), real(1.0e-3f));
    std::string err;
    if (!s2_finalize_host_tables(&c, &err) || !verify_cpu_cuda_and_perms(c, "ibrag_2", has_cuda)) return 1;
  }
  {
    S2Case c = make_synthetic_case(5, 4, 8, 6);
    c.p.ibrag = 3; c.p.have_aux_brag = true;
    c.p.brag.ibrag = 3; c.p.brag.pbrag1 = real(1.0f); c.p.brag.pbrag2 = real(2.0f);
    c.p.brag.mkbx = 4; c.p.brag.mkby = 4; c.p.brag.dkbx = real(0.05f); c.p.brag.dkby = real(0.05f);
    c.fb.assign(static_cast<size_t>(4 * 4 * c.p.mcgrd), real(1.0e-3f));
    std::string err;
    if (!s2_finalize_host_tables(&c, &err) || !verify_cpu_cuda_and_perms(c, "ibrag_3", has_cuda)) return 1;
  }

  std::cout << "s2_exec_smoke: ALL CHECKS PASS\n";
  return 0;
}

// Read flat ASCII grid of N floats (SWAN IDLA=3 free format).
bool read_ascii_floats(const std::string& path, size_t n, std::vector<real>* out, std::string* err) {
  std::ifstream in(path);
  if (!in) {
    if (err) *err = "cannot open aux grid file: " + path;
    return false;
  }
  out->resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (!(in >> (*out)[i])) {
      if (err) *err = "short read in aux grid file: " + path + " at index " + std::to_string(i);
      return false;
    }
  }
  return true;
}

// Optional auxiliary profile attachment for legacy capsules missing extended host fields.
bool apply_aux_profile(S2Case* c, const std::string& prof, const std::string& aux_dir, std::string* err) {
  if (prof.empty()) return true;
  S2Params& p = c->p;
  if (prof == "st6_default" || prof == "m5_st6_full") {
    p.have_aux_st6 = true;
    p.st6 = swg::phys::St6Const{};
    p.st6.grav = p.grav;
    p.st6.pi = p.pi;
    p.st6.ddir = p.ddir;
    p.st6.frintf = p.frintf;
    p.st6.rhoa = p.pwind[15];
    p.st6.rhow = p.pwind[16];
    p.st6.rhoaw = p.pwind[8];
    p.st6.pwind31 = p.pwind[30];
    p.st6.icewind = p.icewind;
    return true;
  }
  if (prof == "m4_spec_veg") {
    // VEGETATION 1 1.5 0.04 100 1.0 1.5 0.02 50 0.8
    p.have_aux_veg = true;
    if (!p.have_varnpl) { p.have_varnpl = true; p.varnpl = 0; }
    c->veg_layers.clear();
    c->veg_layers.push_back(swg::phys::VegLayer{real(1.5f), real(0.04f), real(100.0f), real(1.0f)});
    c->veg_layers.push_back(swg::phys::VegLayer{real(1.5f), real(0.02f), real(50.0f), real(0.8f)});
    p.veg_ilmax = 2;
    return true;
  }
  if (prof == "m4_spec_veg2") {
    // VEGETATION 2 1.2 0.03 80 1.0
    p.have_aux_veg = true;
    if (!p.have_varnpl) { p.have_varnpl = true; p.varnpl = 0; }
    c->veg_layers.clear();
    c->veg_layers.push_back(swg::phys::VegLayer{real(1.2f), real(0.03f), real(80.0f), real(1.0f)});
    p.veg_ilmax = 1;
    return true;
  }
  if (prof == "m4_spec_ice_mud") {
    // MUD 0.5 1300. 0.0076 1025. 1.3E-6
    // ICE 0.6 0.5
    // SICE R19 0. 0. 1.06E-3 0. 2.30E-2 0. 0.
    p.have_aux_mud = true;
    if (!p.have_varmud) { p.have_varmud = true; p.varmud = 0; }
    p.mud.imud = 1;
    p.mud.dm_const = real(0.5f);
    p.mud.rhom = real(1300.0f);
    p.mud.kinvism = real(0.0076f);
    p.mud.rhow = real(1025.0f);
    p.mud.kinvisw = real(1.3e-6f);
    p.mud.grav = p.grav;
    p.have_aux_ice = true;
    if (!p.have_varaice) { p.have_varaice = true; p.varaice = 0; }
    if (!p.have_varhice) { p.have_varhice = true; p.varhice = 0; }
    p.pice1 = real(0.6f);
    p.pice2 = real(0.5f);
    p.ice.iice = 3;
    for (int32_t j = 0; j < 8; ++j) p.ice.psice[j] = real(0.0f);
    p.ice.psice[3] = real(1.06e-3f);
    p.ice.psice[5] = real(2.30e-2f);
    p.ice.pi2 = p.pi2;
    return true;
  }
  if (prof == "s2_ice_d15" || prof == "s2_ice_m18" || prof == "s2_ice_r21b") {
    p.have_aux_ice = true;
    if (!p.have_varaice) { p.have_varaice = true; p.varaice = 0; }
    if (!p.have_varhice) { p.have_varhice = true; p.varhice = 0; }
    p.pice1 = real(0.6f);
    p.pice2 = real(0.5f);
    for (int32_t j = 0; j < 8; ++j) p.ice.psice[j] = real(0.0f);
    if (prof == "s2_ice_d15") {
      p.ice.iice = 4; p.ice.psice[0] = real(0.02f);
    } else if (prof == "s2_ice_m18") {
      p.ice.iice = 5; p.ice.psice[0] = real(0.05f);
    } else {
      p.ice.iice = 6; p.ice.psice[0] = real(0.03f); p.ice.psice[1] = real(2.5f);
    }
    p.ice.pi2 = p.pi2;
    return true;
  }
  if (prof == "s2_turb") {
    p.have_aux_turb = true;
    if (!p.have_vartur) { p.have_vartur = true; p.vartur = (p.jturb2 > 0) ? 1 : 0; }
    p.turb.vartur = p.vartur;
    p.turb.pturbv1 = real(0.01f);
    p.turb.pturbv2 = real(0.004f);
    p.turb.turb_const = real(0.005f);
    return true;
  }
  if (prof == "s2_brag1" || prof == "s2_brag2" || prof == "s2_brag3" || prof == "s2_brag4") {
    p.have_aux_brag = true;
    p.brag.ibrag = p.ibrag;
    p.brag.pbrag1 = real(1.0f);
    p.brag.pbrag2 = real(2.0f);
    p.brag.mkbx = 4;
    p.brag.mkby = 4;
    p.brag.dkbx = real(0.05f);
    p.brag.dkby = real(0.05f);
    if (p.ibrag >= 1 && p.ibrag <= 3) {
      std::vector<real> botspc;
      if (!read_ascii_floats(aux_dir + "/s2_brag.spc", 16, &botspc, err)) return false;
      c->fb.assign(static_cast<size_t>(16) * static_cast<size_t>(p.mcgrd), real(0.0f));
      for (int32_t k1 = 2; k1 <= p.mcgrd; ++k1) {
        std::memcpy(c->fb.data() + static_cast<size_t>(k1 - 1) * 16u, botspc.data(), 16u * sizeof(real));
      }
      c->fbdxy.clear();
    }
    return true;
  }
  if (prof == "m4_spec_diffrac") {
    // OBSTACLE TRANS 0.0 LINE 725. -10. 725. 525.
    swg::phys::ObstacleDesc ob{};
    ob.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kConst);
    ob.trcoef[0] = real(0.0f);
    s2_attach_obstacles(c, {ob}, {{real(725.0f), real(725.0f)}}, {{real(-10.0f), real(525.0f)}});
    return true;
  }
  if (prof == "m4_spec_obstacle") {
    // 3 obstacles matching tests/cases/m4_spec_obstacle/INPUT.swn
    swg::phys::ObstacleDesc o1{}, o2{}, o3{};
    o1.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kConst);
    o1.trcoef[0] = real(0.5f);
    o1.rftyp1 = 1; o1.rftyp2 = 0; o1.rftyp3 = 0; o1.rfcoef[0] = real(0.4f);

    o2.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kGoda);
    o2.trcoef[0] = real(0.8f); o2.trcoef[1] = real(2.6f); o2.trcoef[2] = real(0.15f);
    o2.rftyp1 = 1; o2.rftyp2 = 1; o2.rftyp3 = 0; o2.rfcoef[0] = real(0.3f); o2.rfcoef[1] = real(2.0f);

    o3.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kDangremond);
    o3.trcoef[0] = real(0.5f); o3.trcoef[1] = real(18.0f); o3.trcoef[2] = real(2.0f);

    s2_attach_obstacles(c, {o1, o2, o3},
                        {{real(425.0f), real(425.0f)}, {real(725.0f), real(725.0f)}, {real(1025.0f), real(1025.0f)}},
                        {{real(50.0f), real(475.0f)}, {real(525.0f), real(950.0f)}, {real(225.0f), real(775.0f)}});
    return true;
  }
  if (prof == "m5_setup_obst_sl") {
    // 2 obstacles matching tests/cases/m5_setup_obst_sl/INPUT.swn
    swg::phys::ObstacleDesc o1{}, o2{};
    o1.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kConst);
    o1.trcoef[0] = real(0.5f);
    o1.rftyp1 = 1; o1.rftyp2 = 0; o1.rftyp3 = 0; o1.rfcoef[0] = real(0.4f);

    o2.trtype = static_cast<int32_t>(swg::phys::ObstTransType::kGoda);
    o2.trcoef[0] = real(0.8f); o2.trcoef[1] = real(2.6f); o2.trcoef[2] = real(0.15f);

    s2_attach_obstacles(c, {o1, o2},
                        {{real(425.0f), real(425.0f)}, {real(725.0f), real(725.0f)}},
                        {{real(50.0f), real(475.0f)}, {real(525.0f), real(950.0f)}});
    return true;
  }
  if (prof == "m5_qcm_gen4" || prof == "m5_qcm_iqcm1" || prof == "m5_qcm_iqcm2") {
    if (aux_dir.empty()) {
      if (err) *err = "QCM aux profile requires --aux-dir <case_dir>";
      return false;
    }
    const int32_t mxg = 41, myg = 25;
    std::vector<real> bot, cur_all, ux, uy;
    if (!read_ascii_floats(aux_dir + "/" + prof + ".bot", static_cast<size_t>(mxg * myg), &bot, err)) return false;
    swg::phys::qcm::InGrid gd{}, gux{}, guy{}, gwlv{};
    gd.igtype = 1; gd.mxg = mxg; gd.myg = myg;
    gd.xpg = real(0.0f); gd.ypg = real(0.0f); gd.cospg = real(1.0f); gd.sinpg = real(0.0f);
    gd.dxg = real(25.0f); gd.dyg = real(25.0f); gd.excfld = real(-99.0f);
    gd.arr = bot.data();
    if (prof == "m5_qcm_iqcm2") {
      if (!read_ascii_floats(aux_dir + "/m5_qcm_iqcm2.cur", static_cast<size_t>(2 * mxg * myg), &cur_all, err)) return false;
      ux.assign(cur_all.begin(), cur_all.begin() + mxg * myg);
      uy.assign(cur_all.begin() + mxg * myg, cur_all.end());
      gux = gd; gux.arr = ux.data();
      guy = gd; guy.arr = uy.data();
    }
    swg::phys::qcm::QcmInitIn qin{};
    qin.mdc = p.mdc; qin.msc = p.msc; qin.mcgrd = p.mcgrd;
    qin.nbgrpt = c->nbgrpt;
    qin.bgridp = c->bgridp.empty() ? nullptr : c->bgridp.data();
    qin.ac2 = c->ac2_init.data();
    qin.dep2 = c->compda_init.data() + static_cast<size_t>(p.jdp2) * static_cast<size_t>(p.mcgrd);
    qin.spcsig = c->spcsig.data();
    qin.spcdir = c->spcdir.data();
    qin.frintf = p.frintf; qin.ddir = p.ddir; qin.grav = p.grav; qin.depmin = p.depmin;
    qin.pi = p.pi; qin.pi2 = p.pi2; qin.fulcir = (p.fulcir != 0);
    qin.pscat[0] = real(1.0f); qin.pscat[1] = real(99999.0f);
    qin.pscat[2] = real(0.0f); qin.pscat[3] = real(0.0f);
    qin.pscat[4] = real(0.0f); qin.pscat[5] = real(0.0f);
    qin.pscat[6] = real(1.5f);  // WIDTH 1.5
    qin.mkxc = -1; qin.mkyc = -1;
    qin.isurf = p.isurf; qin.igen = p.igen;
    qin.pnums2 = p.pnums[1];
    return s2_attach_qcm(c, qin, gd, gux, guy, gwlv, err);
  }
  if (prof == "srfb_log" || prof == "m5_setup_srfb_log") {
    p.lsrfb = 1;
    p.srfb_ntf = -1;
    p.srfb_dfiem = real(0.01f);
    p.srfb_nmax = 3000;
    p.srfb_e_trsh = real(0.05f);
    p.srfb_sflog = 1;
    return true;
  }
  if (prof == "srfb_unif" || prof == "m5_setup_srfb_unif") {
    p.lsrfb = 1;
    p.srfb_ntf = -1;
    p.srfb_dfiem = real(0.01f);
    p.srfb_nmax = 3000;
    p.srfb_e_trsh = real(0.05f);
    p.srfb_sflog = 0;
    return true;
  }
  if (err) *err = "unknown --aux profile: " + prof;
  return false;
}

void write_json(const std::string& path, const std::string& cap, const std::string& hot,
                const std::string& hot_sha256, int32_t perms_requested, int32_t perms_run,
                int32_t mutant, bool cpu_ok, bool cuda_ok, int32_t iters_cpu, int32_t iters_cuda,
                int64_t cpu_hot_diffs, int64_t cuda_hot_diffs, int64_t cuda_cpu_ac2_diffs,
                int64_t cuda_cpu_cd_diffs, int64_t perm_ac2_diffs, int64_t perm_cd_diffs,
                int64_t nonfinite_cnt, int32_t chain_steps, int64_t chain_step_diffs,
                int64_t read_ver_checks, int64_t read_ver_mismatches,
                uint64_t limit_clamps_cpu, uint64_t limit_clamps_cuda,
                double max_abs_cpu_hot, double max_abs_cuda_hot, double ms_cpu, double ms_cuda,
                bool pass) {
  std::ofstream out(path);
  out << "{\n"
      << "  \"capsule\": \"" << cap << "\",\n"
      << "  \"hot\": \"" << hot << "\",\n"
      << "  \"hot_sha256\": \"" << hot_sha256 << "\",\n"
      << "  \"perms_requested\": " << perms_requested << ",\n"
      << "  \"perms_run\": " << perms_run << ",\n"
      << "  \"mutant\": " << mutant << ",\n"
      << "  \"cpu_ran_ok\": " << (cpu_ok ? "true" : "false") << ",\n"
      << "  \"cuda_ran_ok\": " << (cuda_ok ? "true" : "false") << ",\n"
      << "  \"iters_cpu\": " << iters_cpu << ",\n"
      << "  \"iters_cuda\": " << iters_cuda << ",\n"
      << "  \"cpu_ac2_vs_hot_bit_diffs\": " << cpu_hot_diffs << ",\n"
      << "  \"cuda_ac2_vs_hot_bit_diffs\": " << cuda_hot_diffs << ",\n"
      << "  \"cuda_vs_cpu_ac2_bit_diffs\": " << cuda_cpu_ac2_diffs << ",\n"
      << "  \"cuda_vs_cpu_compda_bit_diffs\": " << cuda_cpu_cd_diffs << ",\n"
      << "  \"perm_ac2_bit_diffs\": " << perm_ac2_diffs << ",\n"
      << "  \"perm_compda_bit_diffs\": " << perm_cd_diffs << ",\n"
      << "  \"perm_bit_diffs\": " << (perm_ac2_diffs + perm_cd_diffs) << ",\n"
      << "  \"nonfinite_count\": " << nonfinite_cnt << ",\n"
      << "  \"chain_steps\": " << chain_steps << ",\n"
      << "  \"chain_step_bit_diffs\": " << chain_step_diffs << ",\n"
      << "  \"read_version_checks\": " << read_ver_checks << ",\n"
      << "  \"read_version_mismatches\": " << read_ver_mismatches << ",\n"
      << "  \"limit_clamps_cpu\": " << limit_clamps_cpu << ",\n"
      << "  \"limit_clamps_cuda\": " << limit_clamps_cuda << ",\n"
      << "  \"max_abs_diff_cpu_hot\": " << max_abs_cpu_hot << ",\n"
      << "  \"max_abs_diff_cuda_hot\": " << max_abs_cuda_hot << ",\n"
      << "  \"wall_ms_cpu\": " << ms_cpu << ",\n"
      << "  \"wall_ms_cuda\": " << ms_cuda << ",\n"
      << "  \"pass\": " << (pass ? "true" : "false") << "\n"
      << "}\n";
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t beg = 0;
  while (beg < s.size()) {
    const size_t pos = s.find(',', beg);
    if (pos == std::string::npos) {
      out.push_back(s.substr(beg));
      break;
    }
    out.push_back(s.substr(beg, pos - beg));
    beg = pos + 1;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bool smoke = false;
  std::string cap_path, chain_csv, hot_path, aux_prof, aux_dir, json_path;
  int32_t perms = 0;
  int32_t mutant = 0;
  bool srfb_pass2 = false;
  bool cpu_only = false;
  bool cuda_only = false;
  bool expect_refuse = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--smoke") smoke = true;
    else if (a == "--capsule" && i + 1 < argc) cap_path = argv[++i];
    else if (a == "--chain-caps" && i + 1 < argc) chain_csv = argv[++i];
    else if (a == "--hot" && i + 1 < argc) hot_path = argv[++i];
    else if (a == "--aux" && i + 1 < argc) aux_prof = argv[++i];
    else if (a == "--aux-dir" && i + 1 < argc) aux_dir = argv[++i];
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else if (a == "--perms" && i + 1 < argc) perms = std::atoi(argv[++i]);
    else if (a == "--mutant" && i + 1 < argc) mutant = std::atoi(argv[++i]);
    else if (a == "--srfb-pass2") srfb_pass2 = true;
    else if (a == "--cpu-only") cpu_only = true;
    else if (a == "--cuda-only") cuda_only = true;
    else if (a == "--expect-refuse") expect_refuse = true;
    else {
      std::cerr << "Unknown argument: " << a << "\n";
      return 2;
    }
  }

  if (smoke) return run_smoke();
  if (cpu_only && cuda_only) {
    std::cerr << "Cannot specify both --cpu-only and --cuda-only\n";
    return 2;
  }
  std::vector<std::string> cap_list;
  if (!chain_csv.empty()) {
    cap_list = split_csv(chain_csv);
    if (cap_list.empty()) {
      std::cerr << "Empty --chain-caps list\n";
      return 2;
    }
    cap_path = cap_list.front();
  } else if (!cap_path.empty()) {
    cap_list.push_back(cap_path);
  } else {
    std::cerr << "Usage: test_s2_exec --smoke | --capsule <file> | --chain-caps <f1,f2,...> "
                 "[--hot <hot>] [--aux <prof>] [--srfb-pass2] [--perms N] [--mutant ID] [--json <out.json>]\n";
    return 2;
  }

  // Strict A5 CUDA availability enforcement: --cuda-only MUST fail (rc=2) when CUDA is unavailable!
  const bool run_cpu = !cuda_only;
  const bool cuda_avail = s2_cuda_available();
  if (cuda_only && !cuda_avail) {
    std::cerr << "CUDA error: --cuda-only requested but no CUDA device is available\n";
    if (!json_path.empty()) {
      write_json(json_path, cap_path, hot_path, "", perms, 0, mutant, false, false, 0, 0, -1, -1, -1, -1, -1, -1,
                 0, static_cast<int32_t>(cap_list.size()), -1, 0, -1, 0u, 0u, 0.0, 0.0, 0.0, 0.0, false);
    }
    return 2;
  }
  const bool run_cuda = !cpu_only && cuda_avail;

  auto load_prepared = [&](const std::string& path, S2Case* out_c, std::string* lerr) -> int {
    if (!s2_load_capsule_file_raw(path, out_c, lerr)) return 1;
    if (!apply_aux_profile(out_c, aux_prof, aux_dir, lerr)) return 2;
    out_c->p.mutant = mutant;
    if (!s2_finalize_host_tables(out_c, lerr) || !s2_admissible(*out_c, lerr)) return 3;
    return 0;
  };

  S2Case c{};
  std::string err;
  const int lrc = load_prepared(cap_list[0], &c, &err);
  if (lrc != 0) {
    if (expect_refuse && (lrc == 1 || lrc == 3)) {
      if (lrc == 3) {
        S2State sent{};
        sent.ac2 = {real(-777.25f), real(123.5f)};
        const std::vector<real> before = sent.ac2;
        std::string err_cpu, err_gpu;
        const bool cpu_refused = !s2_solve_cpu(c, &sent, &err_cpu) && sent.ac2 == before;
        const bool gpu_refused = !cuda_avail || (!s2_solve_cuda(c, &sent, &err_gpu) && sent.ac2 == before);
        if (!cpu_refused || !gpu_refused) {
          std::cerr << "FAIL: direct entry admitted or mutated sentinel on refused capsule!\n";
          return 1;
        }
      }
      std::cout << "EXPECTED_REFUSAL: " << err << "\n";
      return 0;
    }
    std::cerr << "Load/admission error: " << err << "\n";
    return 2;
  }
  if (expect_refuse) {
    std::cerr << "FAIL: expected refusal but case was admitted!\n";
    return 1;
  }

  S2State st_cpu{}, st_cuda{};
  bool cpu_ok = false, cuda_ok = false;
  int32_t total_iters_cpu = 0, total_iters_cuda = 0;
  double total_ms_cpu = 0.0, total_ms_cuda = 0.0;
  int64_t chain_step_diffs = 0;
  int64_t read_ver_checks = 0, read_ver_mismatches = 0;
  uint64_t limit_clamps_cpu = 0u, limit_clamps_cuda = 0u;

  {
    S2ReadVersionAudit rva{};
    if (!s2_audit_read_versions_cpu(c, 0u, &rva, &err)) {
      std::cerr << "Read-version audit error: " << err << "\n";
      return 1;
    }
    read_ver_checks += rva.total_reads_checked;
    read_ver_mismatches += rva.version_mismatches + rva.waw_conflicts +
                           rva.intra_level_hazards + rva.final_ver_mismatches;
  }

  // Exact SWAN 41.51 SNEXTI (swanmain.ftn:7160-7212) multi-step AC2 -> AC1/AC2 handoff:
  //   - Consecutive nonstat (prev_nstatc > 0 && ck.p.nstatc > 0): SNEXTI copies AC2 -> AC1 across
  //     100% of MCGRD*NB before boundary SINTRP, so EVERY bin must match bit-for-bit.
  //   - STAT -> NONSTAT (prev_nstatc == 0 && ck.p.nstatc > 0): SWAN runs IT=0 SNEXTI (SINTRP on
  //     BGRIDP points with BGRIDP(6*i-4)==1) before IT=1 copies AC2 -> AC1, so every non-BGRIDP
  //     point (all interior + outflow boundaries) must match bit-for-bit.
  //   - STAT -> STAT (ICOND=4, ck.p.nstatc == 0): SNEXTI updates BGRIDP points only, so every
  //     non-BGRIDP point must match bit-for-bit between prev AC2 and ck.ac2_init.
  auto chain_step_handoff = [&](int32_t prev_nstatc, const S2State& st_prev, S2Case* ck,
                                int64_t* diffs_out, std::string* cerr_out) -> bool {
    const int32_t mc = ck->p.mcgrd;
    const int32_t nb = ck->p.nb;
    std::vector<uint8_t> is_bnd(static_cast<size_t>(mc + 1), 0u);
    if (ck->nbgrpt > 0) {
      if (ck->bgridp.size() < static_cast<size_t>(6u) * static_cast<size_t>(ck->nbgrpt)) {
        if (cerr_out) *cerr_out = "chain_step_handoff: truncated BGRIDP";
        return false;
      }
      for (int32_t i = 0; i < ck->nbgrpt; ++i) {
        const int32_t idx = ck->bgridp[static_cast<size_t>(6 * i + 0)];
        const int32_t btp = ck->bgridp[static_cast<size_t>(6 * i + 1)];
        if (btp == 1 && idx >= 1 && idx <= mc) is_bnd[static_cast<size_t>(idx)] = 1u;
      }
    }
    if (prev_nstatc > 0 && ck->p.nstatc > 0) {
      *diffs_out += compare_vec(st_prev.ac2, ck->ac1_init).bit_diffs;
      ck->ac1_init = st_prev.ac2;
      for (int32_t k1 = 2; k1 <= mc; ++k1) {
        if (is_bnd[static_cast<size_t>(k1)]) continue;
        const size_t base = static_cast<size_t>(k1 - 1) * static_cast<size_t>(nb);
        std::memcpy(ck->ac2_init.data() + base, st_prev.ac2.data() + base, static_cast<size_t>(nb) * sizeof(real));
      }
    } else if (ck->p.nstatc > 0) {
      if (ck->ac1_init.size() != st_prev.ac2.size()) {
        if (cerr_out) *cerr_out = "chain_step_handoff: AC1/AC2 size mismatch";
        return false;
      }
      for (int32_t k1 = 2; k1 <= mc; ++k1) {
        if (is_bnd[static_cast<size_t>(k1)]) continue;
        const size_t base = static_cast<size_t>(k1 - 1) * static_cast<size_t>(nb);
        for (int32_t b = 0; b < nb; ++b) {
          const size_t idx = base + static_cast<size_t>(b);
          if (!std::isfinite(st_prev.ac2[idx]) || !std::isfinite(ck->ac1_init[idx]) ||
              fbits(st_prev.ac2[idx]) != fbits(ck->ac1_init[idx])) {
            ++(*diffs_out);
          }
          ck->ac1_init[idx] = st_prev.ac2[idx];
          ck->ac2_init[idx] = st_prev.ac2[idx];
        }
      }
    } else {
      if (ck->ac2_init.size() != st_prev.ac2.size()) {
        if (cerr_out) *cerr_out = "chain_step_handoff: AC2 size mismatch";
        return false;
      }
      for (int32_t k1 = 2; k1 <= mc; ++k1) {
        if (is_bnd[static_cast<size_t>(k1)]) continue;
        const size_t base = static_cast<size_t>(k1 - 1) * static_cast<size_t>(nb);
        for (int32_t b = 0; b < nb; ++b) {
          const size_t idx = base + static_cast<size_t>(b);
          if (!std::isfinite(st_prev.ac2[idx]) || !std::isfinite(ck->ac2_init[idx]) ||
              fbits(st_prev.ac2[idx]) != fbits(ck->ac2_init[idx])) {
            ++(*diffs_out);
          }
          ck->ac2_init[idx] = st_prev.ac2[idx];
        }
      }
    }
    return true;
  };

  if (run_cpu) {
    if (!s2_solve_cpu(c, &st_cpu, &err, 0u) || st_cpu.stats.iters_run <= 0 || st_cpu.ac2.empty()) {
      std::cerr << "CPU solve error: " << err << "\n";
      if (!json_path.empty()) {
        write_json(json_path, cap_path, hot_path, "", perms, 0, mutant, false, false, 0, 0, -1, -1, -1, -1, -1, -1,
                   0, static_cast<int32_t>(cap_list.size()), -1, read_ver_checks, read_ver_mismatches,
                   0u, 0u, 0.0, 0.0, 0.0, 0.0, false);
      }
      return 2;
    }
    total_iters_cpu += st_cpu.stats.iters_run;
    total_ms_cpu += st_cpu.stats.wall_ms;
    limit_clamps_cpu += st_cpu.stats.counters[kS2CntLimitUp] + st_cpu.stats.counters[kS2CntLimitDown];
    for (size_t step = 1; step < cap_list.size(); ++step) {
      S2Case ck{};
      if (load_prepared(cap_list[step], &ck, &err) != 0) {
        std::cerr << "CPU chain step " << (step + 1) << " load error: " << err << "\n";
        return 2;
      }
      if (!chain_step_handoff(c.p.nstatc, st_cpu, &ck, &chain_step_diffs, &err)) {
        std::cerr << "CPU chain step " << (step + 1) << " handoff error: " << err << "\n";
        return 2;
      }
      S2State stk{};
      if (!s2_solve_cpu(ck, &stk, &err, 0u) || stk.stats.iters_run <= 0 || stk.ac2.empty()) {
        std::cerr << "CPU chain step " << (step + 1) << " solve error: " << err << "\n";
        return 2;
      }
      total_iters_cpu += stk.stats.iters_run;
      total_ms_cpu += stk.stats.wall_ms;
      limit_clamps_cpu += stk.stats.counters[kS2CntLimitUp] + stk.stats.counters[kS2CntLimitDown];
      st_cpu = std::move(stk);
      c = std::move(ck);
    }
    if (srfb_pass2) {
      S2Case c2{};
      S2State st2{};
      if (!s2_prepare_surfbeat_ig_case(c, st_cpu, &c2, &err) ||
          !s2_solve_cpu(c2, &st2, &err, 0u) || st2.stats.iters_run <= 0) {
        std::cerr << "CPU Pass-2 Surfbeat error: " << err << "\n";
        return 2;
      }
      total_iters_cpu = st2.stats.iters_run;
      total_ms_cpu += st2.stats.wall_ms;
      limit_clamps_cpu += st2.stats.counters[kS2CntLimitUp] + st2.stats.counters[kS2CntLimitDown];
      st_cpu = std::move(st2);
      c = std::move(c2);
    }
    cpu_ok = true;
  }

  S2Case c_gpu{};
  if (run_cuda) {
    if (cap_list.size() > 1 || srfb_pass2 || !run_cpu) {
      if (load_prepared(cap_list[0], &c_gpu, &err) != 0) {
        std::cerr << "CUDA step-1 reload error: " << err << "\n";
        return 2;
      }
    } else {
      c_gpu = c;
    }
    if (!s2_solve_cuda(c_gpu, &st_cuda, &err, 0u) || st_cuda.stats.iters_run <= 0 || st_cuda.ac2.empty()) {
      std::cerr << "CUDA solve error: " << err << "\n";
      if (!json_path.empty()) {
        write_json(json_path, cap_path, hot_path, "", perms, 0, mutant, cpu_ok, false,
                   total_iters_cpu, 0, -1, -1, -1, -1, -1, -1, 0,
                   static_cast<int32_t>(cap_list.size()), chain_step_diffs,
                   read_ver_checks, read_ver_mismatches, limit_clamps_cpu, 0u,
                   0.0, 0.0, total_ms_cpu, 0.0, false);
      }
      return 2;
    }
    total_iters_cuda += st_cuda.stats.iters_run;
    total_ms_cuda += st_cuda.stats.wall_ms;
    limit_clamps_cuda += st_cuda.stats.counters[kS2CntLimitUp] + st_cuda.stats.counters[kS2CntLimitDown];
    for (size_t step = 1; step < cap_list.size(); ++step) {
      S2Case ck{};
      if (load_prepared(cap_list[step], &ck, &err) != 0) {
        std::cerr << "CUDA chain step " << (step + 1) << " load error: " << err << "\n";
        return 2;
      }
      if (!chain_step_handoff(c_gpu.p.nstatc, st_cuda, &ck, &chain_step_diffs, &err)) {
        std::cerr << "CUDA chain step " << (step + 1) << " handoff error: " << err << "\n";
        return 2;
      }
      S2State stk{};
      if (!s2_solve_cuda(ck, &stk, &err, 0u) || stk.stats.iters_run <= 0 || stk.ac2.empty()) {
        std::cerr << "CUDA chain step " << (step + 1) << " solve error: " << err << "\n";
        return 2;
      }
      total_iters_cuda += stk.stats.iters_run;
      total_ms_cuda += stk.stats.wall_ms;
      limit_clamps_cuda += stk.stats.counters[kS2CntLimitUp] + stk.stats.counters[kS2CntLimitDown];
      st_cuda = std::move(stk);
      c_gpu = std::move(ck);
    }
    if (srfb_pass2) {
      S2Case c2{};
      S2State st2{};
      if (!s2_prepare_surfbeat_ig_case(c_gpu, st_cuda, &c2, &err) ||
          !s2_solve_cuda(c2, &st2, &err, 0u) || st2.stats.iters_run <= 0) {
        std::cerr << "CUDA Pass-2 Surfbeat error: " << err << "\n";
        return 2;
      }
      total_iters_cuda = st2.stats.iters_run;
      total_ms_cuda += st2.stats.wall_ms;
      limit_clamps_cuda += st2.stats.counters[kS2CntLimitUp] + st2.stats.counters[kS2CntLimitDown];
      st_cuda = std::move(st2);
      c_gpu = std::move(c2);
    }
    cuda_ok = true;
  }

  int64_t nonfinite_cnt = 0;
  if (cpu_ok) nonfinite_cnt += count_nonfinite(st_cpu.ac2) + count_nonfinite(st_cpu.compda);
  if (cuda_ok) nonfinite_cnt += count_nonfinite(st_cuda.ac2) + count_nonfinite(st_cuda.compda);

  int64_t cpu_hot_diffs = 0, cuda_hot_diffs = 0;
  double max_abs_cpu_hot = 0.0, max_abs_cuda_hot = 0.0;
  std::string hot_sha256;
  if (!hot_path.empty()) {
    if (!sha256_file_hex(hot_path, &hot_sha256, &err)) {
      std::cerr << "HOTFILE sha256 error: " << err << "\n";
      return 2;
    }
    std::vector<real> hot_ac2;
    const S2Params& hp = run_cpu ? c.p : c_gpu.p;
    if (!s2_read_swan_hotfile(hot_path, hp.mxc, hp.myc, hp.mcgrd, hp.mdc, hp.msc, &hot_ac2, &err)) {
      std::cerr << "HOTFILE read error: " << err << "\n";
      return 2;
    }
    nonfinite_cnt += count_nonfinite(hot_ac2);
    if (cpu_ok) {
      const DiffSummary d = compare_vec(st_cpu.ac2, hot_ac2);
      cpu_hot_diffs = d.bit_diffs;
      max_abs_cpu_hot = d.max_abs;
      if (d.bit_diffs > 0) {
        std::cerr << "CPU vs HOT bit_diffs=" << d.bit_diffs << " nonfinite=" << d.nonfinite
                  << " max_abs=" << d.max_abs << " first_idx=" << d.first_idx
                  << " (" << d.first_a << " vs " << d.first_b << ")\n";
      }
    }
    if (cuda_ok) {
      const DiffSummary d = compare_vec(st_cuda.ac2, hot_ac2);
      cuda_hot_diffs = d.bit_diffs;
      max_abs_cuda_hot = d.max_abs;
      if (d.bit_diffs > 0) {
        std::cerr << "CUDA vs HOT bit_diffs=" << d.bit_diffs << " nonfinite=" << d.nonfinite
                  << " max_abs=" << d.max_abs << " first_idx=" << d.first_idx
                  << " (" << d.first_a << " vs " << d.first_b << ")\n";
      }
    }
  }

  int64_t cuda_cpu_ac2_diffs = 0, cuda_cpu_cd_diffs = 0;
  if (cpu_ok && cuda_ok) {
    const DiffSummary da = compare_vec(st_cuda.ac2, st_cpu.ac2);
    const DiffSummary dc = compare_vec(st_cuda.compda, st_cpu.compda);
    cuda_cpu_ac2_diffs = da.bit_diffs;
    cuda_cpu_cd_diffs = dc.bit_diffs;
  }

  int64_t perm_ac2_diffs = 0, perm_cd_diffs = 0;
  int32_t perms_run = 0;
  if (perms > 0 && !srfb_pass2 && cap_list.size() == 1) {
    for (int32_t k = 1; k <= perms; ++k) {
      const uint32_t sd = static_cast<uint32_t>(100 * k + 7);
      {
        S2ReadVersionAudit rva{};
        const S2Case& ac = run_cpu ? c : c_gpu;
        if (!s2_audit_read_versions_cpu(ac, sd, &rva, &err)) {
          std::cerr << "Perm " << k << " read-version audit error: " << err << "\n";
          return 1;
        }
        read_ver_checks += rva.total_reads_checked;
        read_ver_mismatches += rva.version_mismatches + rva.waw_conflicts +
                               rva.intra_level_hazards + rva.final_ver_mismatches;
      }
      if (cpu_ok) {
        S2State sp{};
        if (!s2_solve_cpu(c, &sp, &err, sd)) {
          std::cerr << "CPU perm " << k << " error: " << err << "\n";
          return 2;
        }
        perm_ac2_diffs += compare_vec(st_cpu.ac2, sp.ac2).bit_diffs;
        perm_cd_diffs += compare_vec(st_cpu.compda, sp.compda).bit_diffs;
      }
      if (cuda_ok) {
        S2State sg{};
        if (!s2_solve_cuda(c_gpu, &sg, &err, sd)) {
          std::cerr << "CUDA perm " << k << " error: " << err << "\n";
          return 2;
        }
        perm_ac2_diffs += compare_vec(st_cuda.ac2, sg.ac2).bit_diffs;
        perm_cd_diffs += compare_vec(st_cuda.compda, sg.compda).bit_diffs;
      }
      ++perms_run;
    }
  }

  const bool backends_ok =
      (!run_cpu || (cpu_ok && total_iters_cpu > 0)) &&
      (!run_cuda || (cuda_ok && total_iters_cuda > 0)) &&
      (cpu_ok || cuda_ok);
  const bool pass = backends_ok && nonfinite_cnt == 0 &&
                    perms_run == perms &&
                    read_ver_checks > 0 && read_ver_mismatches == 0 &&
                    cpu_hot_diffs == 0 && cuda_hot_diffs == 0 &&
                    cuda_cpu_ac2_diffs == 0 && cuda_cpu_cd_diffs == 0 &&
                    perm_ac2_diffs == 0 && perm_cd_diffs == 0 &&
                    chain_step_diffs == 0;

  std::cout << "s2_exec: pass=" << (pass ? 1 : 0)
            << " iters_cpu=" << total_iters_cpu
            << " iters_cuda=" << total_iters_cuda
            << " iters=" << (cuda_ok ? total_iters_cuda : total_iters_cpu)
            << " cpu_vs_hot=" << cpu_hot_diffs
            << " cuda_vs_hot=" << cuda_hot_diffs
            << " cuda_vs_cpu_ac2=" << cuda_cpu_ac2_diffs
            << " cuda_vs_cpu_cd=" << cuda_cpu_cd_diffs
            << " perms_run=" << perms_run
            << " perm_ac2=" << perm_ac2_diffs
            << " perm_cd=" << perm_cd_diffs
            << " nonfinite=" << nonfinite_cnt
            << " chain_steps=" << cap_list.size()
            << " chain_diffs=" << chain_step_diffs
            << " rv_checks=" << read_ver_checks
            << " rv_mm=" << read_ver_mismatches
            << " lim_cpu=" << limit_clamps_cpu
            << " lim_cuda=" << limit_clamps_cuda
            << " cpu_ms=" << total_ms_cpu
            << " cuda_ms=" << total_ms_cuda << "\n";

  if (!json_path.empty()) {
    write_json(json_path, cap_path, hot_path, hot_sha256, perms, perms_run, mutant, cpu_ok, cuda_ok,
               total_iters_cpu, total_iters_cuda,
               cpu_hot_diffs, cuda_hot_diffs, cuda_cpu_ac2_diffs, cuda_cpu_cd_diffs,
               perm_ac2_diffs, perm_cd_diffs, nonfinite_cnt,
               static_cast<int32_t>(cap_list.size()), chain_step_diffs,
               read_ver_checks, read_ver_mismatches, limit_clamps_cpu, limit_clamps_cuda,
               max_abs_cpu_hot, max_abs_cuda_hot, total_ms_cpu, total_ms_cuda, pass);
  }
  return pass ? 0 : 1;
}
