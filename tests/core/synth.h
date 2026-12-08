// Builds a small synthetic structured dispatch through the C ABI (the same entries the Fortran host
// glue registers) so that capsule, gate, seam and probe can be tested without SWAN.
#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "abi/swg.h"
#include "sched/sched.h"

namespace synth {

struct Case {
  int32_t mxc, myc, mdc, msc, mcgrd = 0, mcmvar = 4;
  bool repeating, oned;
  std::vector<int32_t> kgrpnt, cross, xytst;
  std::vector<float> xcgrid, ycgrid, spcsig, spcdir, ac2, ac1, compda;
  int32_t sw[7][4];
  swg_spec* spec = nullptr;

  Case(int32_t mxc_, int32_t myc_, int32_t mdc_, int32_t msc_, bool repeating_, bool oned_, double excluded, double dry, uint32_t seed)
      : mxc(mxc_), myc(myc_), mdc(mdc_), msc(msc_), repeating(repeating_), oned(oned_) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    kgrpnt.assign(static_cast<size_t>(mxc) * static_cast<size_t>(myc), 1);
    int32_t next = 2;
    for (auto& k : kgrpnt)
      if (u(rng) >= excluded) k = next++;
    mcgrd = next - 1;
    const size_t np = static_cast<size_t>(mcgrd), nb = static_cast<size_t>(mdc) * static_cast<size_t>(msc);
    xcgrid.assign(kgrpnt.size(), 0.0f);
    ycgrid.assign(kgrpnt.size(), 0.0f);
    spcsig.assign(static_cast<size_t>(msc), 1.0f);
    spcdir.assign(static_cast<size_t>(mdc) * 6, 0.0f);
    ac2.assign(np * nb, 0.0f);
    for (size_t i = nb; i < ac2.size(); ++i) ac2[i] = static_cast<float>(u(rng));  // slot 1 stays +0
    compda.assign(np * static_cast<size_t>(mcmvar), 0.0f);
    // column JDP2 = 2: depth; column JHS = 3. Slot 1 and a fraction of the points are dry.
    for (size_t k = 0; k < np; ++k) compda[np + k] = (k == 0 || u(rng) < dry) ? -1.0f : 5.0f + static_cast<float>(u(rng));
    for (int s = 0; s < 4; ++s) {
      const auto b = swg::sched::serial_sweep_bounds(mxc, myc, repeating, oned, s + 1);
      sw[0][s] = b.ix1; sw[1][s] = b.ix2; sw[2][s] = b.iy1; sw[3][s] = b.iy2; sw[4][s] = b.ksx; sw[5][s] = b.ksy; sw[6][s] = b.iystep;
    }
  }
  ~Case() { if (spec) swg_spec_free(spec); }

  // returns the first negative status of the spec build, or SWG_OK
  int32_t build(int32_t optg = 1) {
    if (spec) swg_spec_free(spec);
    int32_t st = swg_spec_new(&spec), first = st;
    auto chk = [&](int32_t s) { if (s < 0 && first >= 0) first = s; };
    auto I = [&](const char* n, int32_t v) { chk(swg_spec_put_i32(spec, n, SWG_CASE, v)); };
    auto L = [&](const char* n, bool v) { chk(swg_spec_put_logical(spec, n, SWG_CASE, v ? 1 : 0)); };
    chk(swg_spec_put_text(spec, "SWAN.VERSION", SWG_CASE, "synthetic"));
    I("OPTG", optg); I("MXC", mxc); I("MYC", myc); I("MCGRD", mcgrd); I("MDC", mdc); I("MSC", msc); I("MCMVAR", mcmvar);
    L("PARLL", false); I("NPROC", 1); I("KREPTX", repeating ? 1 : 0); L("ONED", oned); I("KSPHER", 0);
    I("NSTATC", 0); I("PROPSC", 2); I("IWIND", 3); I("IWCAP", 1); I("IQUAD", 2); I("ITRIAD", 0); I("ISURF", 1); I("IBOT", 1);
    I("ICUR", 0); I("NUMOBS", 0); I("JDP2", 2); I("JHS", 3);
    chk(swg_spec_put_f32(spec, "DEPMIN", SWG_CASE, "m", 0.05f));
    const int64_t one[4] = {1, 1, 1, 1};
    auto A = [&](const char* n, int32_t klass, int32_t dtype, std::vector<int64_t> shape, void* data, const char* unit = "", bool sentinel = false) {
      chk(swg_spec_put_array(spec, n, klass, dtype, static_cast<int32_t>(shape.size()), shape.data(), one, unit, sentinel ? 1 : 0, sentinel ? 1 : 0, data));
    };
    A("SPCSIG", SWG_CASE, SWG_F32, {msc}, spcsig.data(), "rad/s");
    A("SPCDIR", SWG_CASE, SWG_F32, {mdc, 6}, spcdir.data(), "rad");
    if (optg != 5) {
      A("KGRPNT", SWG_CASE, SWG_I32, {mxc, myc}, kgrpnt.data(), "", true);
      A("XCGRID", SWG_CASE, SWG_F32, {mxc, myc}, xcgrid.data(), "m");
      A("YCGRID", SWG_CASE, SWG_F32, {mxc, myc}, ycgrid.data(), "m");
      I("SWEEP.COUNT", 4);
      static const char* const kNames[7] = {"SWEEP.IX1", "SWEEP.IX2", "SWEEP.IY1", "SWEEP.IY2", "SWEEP.KSX", "SWEEP.KSY", "SWEEP.IYSTEP"};
      for (int i = 0; i < 7; ++i) A(kNames[i], SWG_CASE, SWG_I32, {4}, sw[i]);
    } else {
      I("SWEEP.COUNT", 0);
    }
    chk(swg_spec_put_i32(spec, "IT", SWG_STEP, 1));
    chk(swg_spec_put_f64(spec, "DT", SWG_STEP, "s", 0.0));
    A("AC2", SWG_STATE, SWG_F32, {mdc, msc, mcgrd}, ac2.data(), "m2s2/rad2");
    A("AC1", SWG_STATE, SWG_F32, {0, 0, 0}, nullptr, "m2s2/rad2");
    A("COMPDA", SWG_STATE, SWG_F32, {mcgrd, mcmvar}, compda.data());
    return first;
  }
};

}  // namespace synth
