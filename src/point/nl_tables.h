// Host side of the NL slice (lane m1b-nl-triad): parameters from the normalized state, the admission predicate
// and the once-per-solve tables of SWAN 41.51 FAC4WW (DIA) and FAC3WW (triads). Host code: the oracle's own
// host libm (logf / acosf / asinf / sinf / tanhf / expf / powf) and libgcc __powisf2 (swg::math::strict::powi)
// evaluate the same operations in the same order as the gfortran -O object code.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "phys/nl_point.h"
#include "point/tcase.h"

namespace swg {

struct NlTables {
  NlConst k;
  std::vector<real> af11;   // AF11(MSC4MI:MSC4MA)
  std::vector<real> qtl1;   // DCTA QTRI1(MSC4D, 2) (depth independent)
  int32_t qtl2_len = 0;     // reals per point of QTRI2 (LTA: MSC*2, DCTA: MSC4D*2)
  real xis = 0;             // FAC4WW XIS
};

// PQUAD / PTRIAD / PWTAIL and the options the NL slice needs. tcoll: the host does not export TCOLL yet; the
// caller passes what it can attest (the harness: QTL2 record shape == MSC(MSC-1)/2), production passes -1 and
// ITRIAD = 5 is then refused (fail closed, INBOX proposal).
bool nl_load_params(const EntrySource& src, const TInput& in, int32_t tcoll, NlConst* k, std::string* err);
// Admission: IQUAD in {0, 2}, ITRIAD in {0, 1, 5 (collinear)}, IBIPH = 1, ICUR = 0, PTRIAD(10) transfer 1..4
// (LTA), no ITRIAD = 11 / SPB / FTIM / noncollinear DCTA, no IQUAD 1 / 3 / 4 / 8 / 5x. Everything else -> why.
bool nl_admissible(const TInput& in, const NlConst& k, int32_t tcoll, std::string* why);
// SWAN 41.51 swancom4.ftn:60 FAC4WW and the depth-independent part of swancom4.ftn:3183 FAC3WW.
bool nl_build_tables(const TInput& in, NlTables* tab, std::string* err);
// FAC3WW QTRI2 row(s) of one grid point of depth dep (COMPDA(:,JDP2) at IT = 1); out[tab.qtl2_len].
// Returns the number of NaN entries written (DCTA dry point: FT**4 * 0 * (-1)**P, swancom4.ftn:3624-3627, 3694).
int64_t nl_qtl2_point(const TInput& in, const NlTables& tab, real dep, real* out);
// SWAN 41.51 swancom4.ftn:2999 TCOEF (exposed for unit checks)
void nl_tcoef(const NlConst& k, real w1, real w2, real w12, real k1, real k2, real k12, real dep, real* r, real* s);

}  // namespace swg
