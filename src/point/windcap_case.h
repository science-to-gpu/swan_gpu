// Host side of the wind / whitecapping / spherical slice (lane m1b-wind-cap-sph):
//   WInput      = TInput + the wind, whitecapping, spherical and ADDDIS entries of the normalized state,
//   admission   = transport_admissible on the transport part + this slice's own refusals,
//   WTables     = TTables (spherical metrics patched, sector invariance proven) + the epoch-frozen
//                 per-point forcing tables (WINDP1 both variants, WNDPAR constants, DIRDIS, frozen P,
//                 COSLAT/TANLAT) + the device column map of JUSTAR and the ADDDIS targets.
// Two values SWAN does not export through the capsule are supplied by the caller (and refused when absent):
//   YOFFS (swanser.ftn:162-166, first y coordinate read; spherical only) and CDCAP (swanpre1.ftn, the drag cap
//   of WIND ... CDCAP; default 99999). Proposed host export: lane INBOX entry.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "point/tcase.h"
#include "point/windcap_model.h"

namespace swg {

struct WInput {
  TInput t;
  int32_t idrag = 0, iwccur = 0, varwi = 0, ladds = 0, kspher = 0, iwind = 0, iwcap = 0, iice = 0, jaice2 = 0;
  int32_t justar = 0, jwx2 = 0, jwy2 = 0;
  int32_t jtgt[kWNumTargets] = {};  // COMPDA column (1-based) of every target, kWTgt* order (USTAR = JUSTAR)
  float u10 = 0, wdic = 0, alpc = 0, frinth = 0, rearth = 0;
  std::vector<float> pwind, pwcap;  // PWIND(1..40), PWCAP(1..15)
  bool have_yoffs = false, have_cdcap = false;
  float yoffs = 0, cdcap = 0;
};

// Reads TInput (load_tinput) and the slice's entries. A loaded input is not an admitted one.
bool load_winput(const EntrySource& src, WInput* in, std::string* err);

// Admission of the slice: every branch the configuration reaches is covered by an oracle fixture of this
// lane or of m1a-transport; anything else is refused with the first reason.
bool windcap_admissible(const WInput& in, std::string* why);

struct WBuildOptions {
  TBuildOptions tb;
  int32_t mutant = kWMutNone;  // kWMut* (DirdisCorrupt / FrozenPCorrupt act on the tables)
};

struct WTables {
  TTables t;                        // transport tables; spherical RDX/RDY scaled (SWGEOM)
  std::vector<real> sigpow6;        // [6][msc] SIGPOW(:,1..6)
  std::vector<WPoint> wpt;          // [npoint]
  std::vector<real> dirdis;         // [npoint][mdc]
  std::vector<real> fz_halfp, fz_f2pow, fz_fac2;  // [npoint][msc] (empty when frozen P is not allowed)
  std::vector<real> coslat, tanlat; // [npoint] (KSPHER > 0)
  WParams base{};                   // the user's settings (iteration >= 2 of a PRECOR run)
  bool precor = false;              // IWIND >= 3, NSTATC = 0, ICOND /= 4 (swancom1.ftn:1453-1458)
  bool frozen_p_ok = false;         // can_freeze_westhuysen_p(IWIND, IDRAG)
  int32_t nextra = 0;               // device columns beyond the six transport ones
  int32_t extra_j[kWMaxExtraCols];  // COMPDA column (1-based) of device column kNumCols + i
  uint32_t extra_zero = 0;          // bit i: extra column i is in the per-iteration zero list
  int64_t sph_checked = 0;          // (task, direction) pairs whose ANYBIN is invariant under the metric scaling
  int64_t dspher_points = 0;        // points with a TANLAT value
};

bool build_wtables(const WInput& in, const WBuildOptions& opt, WTables* out, std::string* err);

// WParams of one iteration: iteration 1 of a PRECOR run uses IWIND = 2, IWCAP = 0 (swancom1.ftn:1613-1637),
// unless the PRECOR mutant is on. `frozen_p`: SWCAP takes P from the frozen tables (needs frozen_p_ok).
WParams windcap_iter_params(const WTables& tab, bool iter1, int32_t canary, bool frozen_p);

}  // namespace swg
