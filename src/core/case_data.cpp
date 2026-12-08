#include "core/case_data.h"

#include <cstring>

#include "abi/swg.h"

namespace swg {

bool load_case(const Capsule& c, CaseData* out, std::string* err) {
  auto fail = [&](const std::string& why) {
    if (err) *err = "capsule case data: " + why;
    return false;
  };
  int32_t optg = 0, kreptx = 0, nproc = 0, jdp2 = 0, jhs = 0, nsweep = 0;
  bool oned = false, parll = false;
  float depmin = 0.0f;
  CaseData d;
  if (!c.get_i32("OPTG", &optg)) return fail("no OPTG");
  if (optg == 5) return fail("unstructured grid: no structured visitation in this capsule");
  if (!c.get_i32("MXC", &d.grid.mxc) || !c.get_i32("MYC", &d.grid.myc) || !c.get_i32("MCGRD", &d.grid.mcgrd) ||
      !c.get_i32("MDC", &d.mdc) || !c.get_i32("MSC", &d.msc) || !c.get_i32("MCMVAR", &d.mcmvar))
    return fail("missing dimension");
  if (d.grid.mxc < 1 || d.grid.myc < 1 || d.grid.mcgrd < 1 || d.mdc < 1 || d.msc < 1 || d.mcmvar < 1)
    return fail("non-positive dimension");
  if (!c.get_i32("KREPTX", &kreptx) || !c.get_logical("ONED", &oned) || !c.get_i32("PROPSC", &d.propsc) ||
      !c.get_i32("NPROC", &nproc) || !c.get_logical("PARLL", &parll) || !c.get_i32("JDP2", &jdp2) ||
      !c.get_i32("JHS", &jhs) || !c.get_f32("DEPMIN", &depmin) || !c.get_i32("SWEEP.COUNT", &nsweep))
    return fail("missing option");
  if (parll || nproc != 1) return fail("distributed host; the reference is the serial build");
  if (nsweep != 4) return fail("expected 4 structured sweeps");
  d.grid.repeating_x = kreptx > 0;
  d.grid.oned = oned;

  const Entry* kg = c.find("KGRPNT");
  if (!kg || kg->meta.dtype != SWG_I32 || kg->meta.rank != 2 || kg->meta.shape[0] != d.grid.mxc ||
      kg->meta.shape[1] != d.grid.myc || !kg->meta.has_sentinel || kg->meta.sentinel != 1)
    return fail("KGRPNT missing or not (MXC,MYC) int32 with sentinel 1");
  d.grid.kgrpnt = reinterpret_cast<const int32_t*>(kg->data);
  for (uint64_t i = 0; i < kg->count; ++i)
    if (d.grid.kgrpnt[i] < 1 || d.grid.kgrpnt[i] > d.grid.mcgrd) return fail("KGRPNT value outside 1..MCGRD");

  static const char* const kNames[7] = {"SWEEP.IX1", "SWEEP.IX2", "SWEEP.IY1", "SWEEP.IY2", "SWEEP.KSX", "SWEEP.KSY", "SWEEP.IYSTEP"};
  const int32_t* col[7];
  for (int i = 0; i < 7; ++i) {
    uint64_t n = 0;
    col[i] = c.i32_array(kNames[i], &n);
    if (!col[i] || n != 4) return fail(std::string(kNames[i]) + " missing or not 4 integers");
  }
  for (int s = 0; s < 4; ++s) {
    d.sweep[s] = {col[0][s], col[1][s], col[2][s], col[3][s], col[4][s], col[5][s], col[6][s]};
    const sched::SweepBounds e = sched::serial_sweep_bounds(d.grid.mxc, d.grid.myc, d.grid.repeating_x, oned, s + 1);
    const sched::SweepBounds& h = d.sweep[s];
    if (h.ix1 != e.ix1 || h.ix2 != e.ix2 || h.iy1 != e.iy1 || h.iy2 != e.iy2 || h.ksx != e.ksx || h.ksy != e.ksy || h.iystep != e.iystep)
      return fail("host sweep bounds of sweep " + std::to_string(s + 1) + " disagree with the serial derivation");
  }

  const Entry* ac2 = c.find("AC2");
  if (!ac2 || ac2->meta.dtype != SWG_F32 || ac2->meta.rank != 3 || ac2->meta.shape[0] != d.mdc ||
      ac2->meta.shape[1] != d.msc || ac2->meta.shape[2] != d.grid.mcgrd || ac2->meta.klass != SWG_STATE)
    return fail("AC2 missing or not f32 (MDC,MSC,MCGRD) state");
  d.ac2 = reinterpret_cast<const float*>(ac2->data);
  const Entry* cd = c.find("COMPDA");
  if (!cd || cd->meta.dtype != SWG_F32 || cd->meta.rank != 2 || cd->meta.shape[0] != d.grid.mcgrd || cd->meta.shape[1] != d.mcmvar)
    return fail("COMPDA missing or not f32 (MCGRD,MCMVAR)");
  if (jdp2 < 1 || jdp2 > d.mcmvar || jhs < 1 || jhs > d.mcmvar) return fail("JDP2/JHS outside 1..MCMVAR");
  const float* compda = reinterpret_cast<const float*>(cd->data);
  const size_t np = static_cast<size_t>(d.grid.mcgrd);
  // swancom1.ftn:3289: a point is treated as dry when COMPDA(KCGRD(1),JDP2) <= DEPMIN
  d.dry.assign(np, 0);
  for (size_t k = 0; k < np; ++k) d.dry[k] = compda[static_cast<size_t>(jdp2 - 1) * np + k] <= depmin ? 1 : 0;
  // permanent-dry slot 1 must be +0 bit patterns for its rewrites to be droppable (design §4.1)
  d.slot1_zero = true;
  const size_t per_point = static_cast<size_t>(d.mdc) * static_cast<size_t>(d.msc);
  const unsigned char* a = reinterpret_cast<const unsigned char*>(d.ac2);
  for (size_t i = 0; i < per_point * 4; ++i) d.slot1_zero = d.slot1_zero && a[i] == 0;
  uint32_t jhs1;
  std::memcpy(&jhs1, &compda[static_cast<size_t>(jhs - 1) * np], 4);
  d.slot1_zero = d.slot1_zero && jhs1 == 0;
  d.jhs = jhs;
  *out = std::move(d);
  return true;
}

}  // namespace swg
