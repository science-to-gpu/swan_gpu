// operational Stage-21 persistent multi-hour batched coastal runner helpers (lane m2-stage21-serve).
//
// Pure-host transformations with exact SWAN 41.51 provenance (compiled with -ffp-contract=off in BOTH strict
// and prod profiles):
//   - stage21_validate_base    : verifies stationary cold-start (NSTATC=0, ICOND=0, VARWLV=F) base capsule
//                                depth/wind/boundary invariants (swanmain.ftn:5152-5172,5229-5230,7202-7229)
//   - stage21_apply_wlev       : DEP2 = JDP1 = JDP3 = BOTLEV + wlev (swanmain.ftn:5152-5172; slot 1 kept)
//   - stage21_unpack_wind      : binary F32 [2][MCGRD] or [2][MYC][MXC] -> wx/wy, finite check, slot 1 kept
//   - stage21_write_wind_compda: writes JWX2/JWY2 and copies to JWX3/JWY3 when > 1 (swanmain.ftn:5229-5230)
//   - stage21_parse_spc_files  : parses 1..NBSPEC SWAN ASCII .spc files via read_ascii + respec_nest (exact n_spc check)
//   - stage21_apply_bspecs_bgridp : exact SNEXTI (swanmain.ftn:7202-7229) using verbatim base BGRIDP + SINTRP + JHSIBC
//   - stage21_plan_tiles       : deterministic WLEV-bit grouping + max_tile chunking (grouped or ungrouped)
//   - stage21_default_qty      : DEP, HS, RTP, TM01, DIR, DSPR, QB (+ DISSURF -> Ssurf when JDSXS > 1)
//
// Validation-only mutants (SWG_STAGE21_MUTANT = 1..3: stale_wlev, stale_wind, stale_bnd) are compiled ONLY into
// EXCLUDE_FROM_ALL validation targets (swg-serve_s21_mut_*); SWG_STAGE21_MUTANT == 0 in all release binaries.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "nest/nest_in.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"

namespace swg {

#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
// Non-blocking per-executor stream, zero-alloc WLEV rebind & sparse boundary AC2 helpers (src/point/m1pos_exec_cuda.cu).
bool m1pos_cuda_create_stream_rebindable(M1PosExec* exec, const TExecSpec& spec, const M1PosTables& tab,
                                         const M1PosExecOptions& opt, int32_t max_bpts, std::string* err);
bool m1pos_cuda_rebind_tables(M1PosExec* exec, const M1PosTables& tab, std::string* err);
bool m1pos_cuda_bind_thread(const M1PosExec* exec, std::string* err);
bool m1pos_cuda_clear_state(M1PosExec* exec, std::string* err);
bool m1pos_cuda_upload_state_sparse(M1PosExec* exec, int32_t icase, const int32_t* bpt_k0, const real* bpt_vals,
                                    int32_t nbpt, std::string* err);
bool m1pos_cuda_upload_state_sparse_async(M1PosExec* exec, int32_t icase, const int32_t* bpt_k0, const real* bpt_vals,
                                          int32_t nbpt, std::string* err);
bool m1pos_cuda_upload_depth_slot_async(M1PosExec* exec, int32_t icase, const M1PosDepthSlotUpload& u, std::string* err);
bool m1pos_cuda_upload_forcing_async(M1PosExec* exec, int32_t icase, const M1PosForcingUpload& u, std::string* err);
bool m1pos_cuda_upload_m1cols_async(M1PosExec* exec, int32_t icase, const real* cols, std::string* err);
bool m1pos_cuda_stream_sync(const M1PosExec* exec, std::string* err);
bool m1pos_cuda_host_alloc(size_t bytes, void** out, std::string* err);
void m1pos_cuda_host_free(void* ptr);
bool m1pos_cuda_roi_view(const M1PosExec* exec, int32_t icase, int32_t jqb, int32_t jdsxs, int32_t jubot,
                         void** out_stream, const float** out_ac2, const float** out_dep2, const float** out_qb,
                         const float** out_dsxs, const float** out_ubot, std::string* err);
bool m1pos_cuda_device_sync(std::string* err);
#endif

namespace nest {

constexpr int32_t kStage21MaxStreams = 8;
constexpr int32_t kStage21MaxTile = 64;
constexpr int32_t kStage21MaxHours = 1024;

enum class Stage21WindFormat : int32_t {
  kMcgrd = 0,  // binary little-endian IEEE-754 F32 [2][MCGRD]
  kGrid = 1,   // binary little-endian IEEE-754 F32 [2][MYC][MXC] mapped via KGRPNT(ix, iy)
  kInpGrid = 2,  // raw INPGRID WIND F32 [2][MYG][MXG] (WXI/WYI) -> SWAN SWRBC SVALQI + COSWC/SINWC
};

// SWCOMM2 geometry of one SVALQI input grid (IGRID 5 = WX, 6 = WY of INPGRID WIND), exported by the host as
// capsule scalars WIND.G5.* / WIND.G6.* (host/src/swghost.f90 PUT_WIND_INGRIDS, only when VARWI).
struct Stage21WindInGrid {
  int32_t igtype = 0, mxg = 0, myg = 0;
  float xpg = 0.f, ypg = 0.f, cospg = 1.f, sinpg = 0.f, dxg = 0.f, dyg = 0.f, excfld = 0.f;
};

// Both wind input grids plus the wind rotation of the computational frame (SWCOMM2 COSWC/SINWC).
struct Stage21WindInGrids {
  Stage21WindInGrid g5, g6;
  float coswc = 1.f, sinwc = 0.f;
};

// Admission of "format": "inpgrid": IGTYPE 1 (regular) for both grids, MXG >= 2 and MYG >= 2, G5 and G6 of equal
// extent (one READINP WIND payload [2][MYG][MXG]), finite XPG/YPG/COSPG/SINPG/DXG/DYG/EXCFLD/COSWC/SINWC,
// DXG > 0, DYG > 0, |COSPG|,|SINPG| <= 1 and |XPG|,|YPG| <= 1e17 (SVALQI ixb/iyb stay finite, E43). "" = admitted.
// 2 x MXG x MYG x 4 bytes <= 4 GiB (serve.h max_file_bytes default): MXG*MYG <= 2^29, no int64/size_t wrap.
constexpr uint64_t kStage21WindInpgridMaxNodes = uint64_t(1) << 29;
std::string stage21_wind_ingrids_validate(const Stage21WindInGrids& w);

struct Stage21BaseMeta {
  int32_t jbotlv = 0;
  int32_t jdp1 = 0, jdp2 = 0, jdp3 = 0;
  int32_t jwx2 = 0, jwy2 = 0, jwx3 = 0, jwy3 = 0;
  int32_t jhsibc = 0;
  int32_t jdsxs = 0;
  int32_t nbgrpt = 0;
  int32_t nbspec = 0;
  int32_t bnaut = 1;
  int32_t inrhog = 0;
  bool have_cap_bnaut = false;
  bool has_dissurf = false;
  float base_wlev = 0.f;
  float rho = 1025.f;
  float dnorth = 90.f;
  float alpc = 0.f;
};

struct Stage21TilePlan {
  float wlev = 0.f;
  uint32_t wlev_bits = 0;
  int32_t mask_id = -1;  // -1 = unmasked base KGRPNT; else index into the run's distinct raw wet_mask table
  std::vector<int32_t> hour_indices;
};

struct Stage21BndCoords {
  int32_t coord_kind = -1;
  std::vector<double> xy;  // [2 * nbspec]
  bool operator==(const Stage21BndCoords& o) const;
  bool operator!=(const Stage21BndCoords& o) const { return !(*this == o); }
};

// Normalize -0.0f -> +0.0f and return exact IEEE-754 float32 bits for deterministic WLEV grouping.
uint32_t stage21_wlev_bits(float wlev);

// Validate stationary cold-start Stage-21 base capsule and extract depth/wind/boundary/ROI metadata.
std::string stage21_validate_base(const Capsule& cap, const M1PosInput& in, Stage21BaseMeta* meta);

// SWAN 41.51 swanmain.ftn:5152-5172 SWRBC: DEPW = BOTLEV + wlev -> JDP2, JDP1 (if >1), JDP3 (if >1); slot 1 kept.
std::string stage21_apply_wlev(const float* botlev, int32_t mcgrd, float wlev, int32_t jdp1, int32_t jdp2,
                               int32_t jdp3, float* compda);

// Unpack binary F32 wind payload ([2][MCGRD] or [2][MYC][MXC]) into [MCGRD] wx/wy arrays (all finite, slot 1 kept).
std::string stage21_unpack_wind(Stage21WindFormat fmt, const uint8_t* raw, size_t raw_bytes, int32_t mxc, int32_t myc,
                                int32_t mcgrd, const int32_t* kgrpnt, float base_wx0, float base_wy0,
                                std::vector<float>* wx_out, std::vector<float>* wy_out);

// lane stage21-h115-fix (D-S21-H115): SWAN 41.51 SWRBC (swanmain.ftn:5133-5146 loop, 5224-5231 wind) on a raw
// INPGRID WIND payload F32 [2][MYG][MXG] (u then v, ix fastest = WXI/WYI exactly as READINP stores the wind file),
// with the real INPGRID geometry w.g5 / w.g6 from the capsule (stage21_wind_ingrids_validate must have passed):
//   DO IX = 1, MXC; DO IY = 1, MYC; INDX = KGRPNT(IX,IY); skip INDX == 1; XP = XCGRID(IX,IY); YP = YCGRID(IX,IY)
//   UU = SVALQI(XP, YP, 5, WXI, 0, IX, IY);  VV = SVALQI(XP, YP, 6, WYI, 0, IX, IY)       (swanmain.ftn:5573ff)
//   WX2 =  UU*COSWC + VV*SINWC;              WY2 = -UU*SINWC + VV*COSWC
// SVALQI is qcm::detail::svalqi (IGTYPE 1 branch incl. EXCEPTION re-weighting and ZERO = 0 outside the grid).
// Note SVALQI's bilinear sum is not the identity even at an exact node: -0.0 + 0*A2 = +0.0 (h115 wind '-0.00000').
// Fail-closed (never a guess): a node whose UU or VV evaluates to EXCFLD (SUMWEXC >= SUMWREG: SWAN would feed the
// exception value itself into the wind field) or to a non-finite value is refused, as are non-finite payload
// values and a byte count != MXG*MYG*8. Writes [MCGRD] wx/wy (slot 1 = base_wx0/base_wy0).
std::string stage21_wind_inpgrid_swrbc(const uint8_t* raw, size_t raw_bytes, int32_t mxc, int32_t myc, int32_t mcgrd,
                                       const int32_t* kgrpnt, const float* xcgrid, const float* ycgrid,
                                       const Stage21WindInGrids& w, float base_wx0, float base_wy0,
                                       std::vector<float>* wx_out, std::vector<float>* wy_out);

// SWAN 41.51 swanmain.ftn:5229-5230 SWRBC: copy wx/wy into JWX2/JWY2 and JWX3/JWY3 (when > 1).
void stage21_write_wind_compda(const float* wx, const float* wy, int32_t mcgrd, int32_t jwx2, int32_t jwy2,
                               int32_t jwx3, int32_t jwy3, float* compda);

// Parse 1..NBSPEC SWAN ASCII .spc file texts, transform via respec_nest, and verify total spectra == expected_nspec.
// Optionally returns concatenated (coord_kind, xy[]) and, when ascii_texts.size()==1, the parsed NestBnd.
std::string stage21_parse_spc_files(const NestInGrid& ng, const std::vector<std::string>& ascii_texts,
                                    int32_t expected_nspec, std::vector<float>* bspecs_out,
                                    Stage21BndCoords* coords_out = nullptr, NestBnd* single_bnd_out = nullptr);

// Verify that a multi-location BOUNDNEST1 NestBnd matches the base capsule's BGRIDP via SWAN SWBCPT (closed or open).
// Refuses fail-closed if locations were reordered, shifted, or belong to a different boundary geometry.
std::string stage21_check_boundnest_bgridp(const NestInGrid& ng, const NestBnd& bnd, const int32_t* base_bgridp,
                                           int32_t base_nbgrpt);

// SWAN 41.51 swanmain.ftn:7202-7229 SNEXTI: apply pre-transformed BSPECS[nspec][msc*mdc] using verbatim base BGRIDP.
// slot_on (optional, #27 wet_mask): [MCGRD] per 0-based slot; flag == 1 entries on inactive slots are skipped
// (no AC2/JHSIBC write) and counted in *n_skipped.
std::string stage21_apply_bspecs_bgridp(const NestInGrid& ng, const float* bspecs, int32_t nspec,
                                        const int32_t* bgridp, int32_t nbgrpt, float* ac2, float* compda,
                                        int32_t* n_written = nullptr, const uint8_t* slot_on = nullptr,
                                        int32_t* n_skipped = nullptr);

// Sparse variant of stage21_apply_bspecs_bgridp: computes ONLY the deduplicated active boundary spectra into
// `bpt_k0_out` (0-based computational point indices) & `bpt_vals_out` ([nbpt][msc*mdc]) and updates COMPDA(:,JHSIBC),
// avoiding a 200+ MB dense AC2 host copy and PCIe transfer on cold-start (ICOND=0) decks.
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT == 3
std::string stage21_apply_bspecs_bgridp_sparse(const NestInGrid& ng, const float* bspecs, int32_t nspec,
                                               const int32_t* bgridp, int32_t nbgrpt, float* compda,
                                               std::vector<int32_t>* bpt_k0_out, std::vector<float>* bpt_vals_out,
                                               int32_t* n_written = nullptr, const float* mutant_base_ac2 = nullptr,
                                               const uint8_t* slot_on = nullptr, int32_t* n_skipped = nullptr);
#else
std::string stage21_apply_bspecs_bgridp_sparse(const NestInGrid& ng, const float* bspecs, int32_t nspec,
                                               const int32_t* bgridp, int32_t nbgrpt, float* compda,
                                               std::vector<int32_t>* bpt_k0_out, std::vector<float>* bpt_vals_out,
                                               int32_t* n_written = nullptr, const uint8_t* slot_on = nullptr,
                                               int32_t* n_skipped = nullptr);
#endif

// Returns true iff every non-boundary computational point in `ac2` is bitwise +0.0f (cold-start ICOND=0 invariant).
bool stage21_ac2_interior_is_zero(const float* ac2, int32_t mcgrd, int32_t nbin, const int32_t* bgridp, int32_t nbgrpt);

// Partition B hours into deterministic tiles of size <= max_tile (grouped by exact WLEV bits when group_by_wlev=true).
void stage21_plan_tiles(const std::vector<float>& wlevs, int32_t max_tile, bool group_by_wlev,
                        std::vector<Stage21TilePlan>* tiles, int32_t* n_wlev_groups);

// ---- DECISIONS_STAGE21 #27 Option A: per-hour wet_mask + exact SWAN 41.51 CGBOUN dynamic KGRPNT rebinding -------
//
// Verbatim port of SWAN 41.51 CGBOUN (2-D branch, NGRBGL == 0 serial) + PVALID + VALIDBP + SEPARAREA
// (swanpre1.ftn:5570-6155) run on a FRESH KGRPNT built from the hour's raw mask exactly as SWDIM numbers it
// (swanpre1.ftn:5267-5313: IX outer, IY inner; mask 1 -> 2..M, mask 0 -> 1). `mask` is uint8 [MYC][MXC] (ix
// fastest, the Fortran KGRPNT(MXC,MYC) linear order), values 0/1 only. On success `active_out` [MXC*MYC] holds 1
// for every cell with KGRPNT > 1 after CGBOUN and `removed_ixiy` holds every removed cell as 1-based Fortran
// (ix, iy) pairs in CGBOUN removal order ("Point with index ... was removed from computational grid").
std::string stage21_cgboun(int32_t mxc, int32_t myc, const uint8_t* mask, std::vector<uint8_t>* active_out,
                           std::vector<int32_t>* removed_ixiy);

// #27 rev 2.2 (BOTLEV parity): SWAN 41.51 SWRBC sets BOTLEV = SVALQI(XCGRID, YCGRID, 1, DEPTH, 1, IX, IY)
// (swanmain.ftn:5150-5157) from the INPGRID BOTTOM array. SVALQI (swanmain.ftn:5573ff) drops every EXCEPTION corner
// and renormalises the remaining bilinear weights (SUMWEXC / SUMWREG), so an hourly tide cut (EXCEPTION -999 in
// bottom.bot) changes BOTLEV of WET nodes next to the cut whenever XCGRID/DXG is not an exact integer (spherical
// grids). The masked hour therefore needs BOTLEV_h = SVALQI(masked DEPTH), not the base capsule's BOTLEV.
struct Stage21InBottom {
  int32_t mxg = 0, myg = 0;
  float xpg = 0.0f, ypg = 0.0f, dxg = 0.0f, dyg = 0.0f, excfld = 0.0f;
  std::vector<float> raw;  // DEPTH(MXG*MYG), IX fastest (READINP IDLA=4 order), FAC already applied
};

// INPGRID BOTTOM REGULAR [xpinp] [ypinp] [alpinp] [mxinp] [myinp] [dxinp] [dyinp] EXCEPTION [excval]
// (swanpre1.ftn:3955-4001, READXY swanser.ftn:150-180). Only IGTYPE 1 with alpinp == 0 and an input grid equal in
// size to the computational grid (mxinp == MXC-1, myinp == MYC-1: the wet_mask indexes bottom.bot) is accepted.
std::string stage21_inbottom_make(double xpinp, double ypinp, double alpinp, int64_t mxinp, int64_t myinp,
                                  double dxinp, double dyinp, double excval, float xoffs, float yoffs, int32_t mxc,
                                  int32_t myc, std::vector<float> raw, Stage21InBottom* out);

// Mask-only exactness (no 'bottom'): with INPGRID BOTTOM == CGRID 1:1 (same origin, alpha 0, DX, DY), SVALQI's corner
// weights are exactly (1, 0, 0, 0) at every node iff ((XCGRID-XPC)*COSPC + (YCGRID-YPC)*SINPC)/DX == IX-1 and the
// y analogue == IY-1 in REAL*4 (sxb2 = syb2 = 0 -> EXCEPTION neighbours add SUMWEXC = 0, BOTLEV unchanged).
// Returns the number of KGRPNT > 1 nodes that are NOT exact (0 = mask-only BOTLEV is serial-exact under 1:1).
int32_t stage21_cgrid_inexact_nodes(int32_t mxc, int32_t myc, const int32_t* kgrpnt, const float* xcgrid,
                                    const float* ycgrid, float xpc, float ypc, float alpc, float cospc, float sinpc,
                                    float dx, float dy);

// BOTLEV of every KGRPNT > 1 node (slot k -> botlev[k-1]) = SVALQI(XCGRID, YCGRID) of DEPTH with mask == 0 cells
// set to EXCEPTION (mask == nullptr: unmasked DEPTH). Other slots are left untouched. Fails closed when an active
// node evaluates to EXCEPTION or to a non-finite value. scratch is reused across calls.
std::string stage21_botlev_svalqi(const Stage21InBottom& b, const uint8_t* mask, int32_t mxc, int32_t myc,
                                  int32_t mcgrd, const int32_t* kgrpnt, const float* xcgrid, const float* ycgrid,
                                  float* botlev, std::vector<float>* scratch);

struct Stage21WetMaskBind {
  std::vector<int32_t> kgrpnt_h;      // [MXC*MYC] base slot numbering; masked/CGBOUN-removed cells -> 1
  std::vector<uint8_t> slot_on;       // [MCGRD] 0-based slot k active in KGRPNT_h (slot 0 = dummy, always 0)
  std::vector<int32_t> removed_ixiy;  // CGBOUN removals, 1-based (ix, iy) pairs, CGBOUN order
  int32_t active_nodes = 0;           // count of KGRPNT_h > 1
  int32_t ref_only_nodes = 0;         // CGBOUN survivors absent from KGRPNT_base (> 0 -> refused)
  int32_t bnd_active = 0;             // flag == 1 BGRIDP entries whose slot is active in KGRPNT_h
  int32_t bnd_masked_skipped = 0;     // flag == 1 BGRIDP entries whose slot is masked/removed (SWBCPT omits them)
  std::vector<float> botlev_h;        // [MCGRD] BOTLEV of the masked hour (stage21_botlev_svalqi); empty = base
};

// Runs stage21_cgboun on the raw mask FIRST, then maps survivors onto KGRPNT_base and fails closed (with exact
// 1-based (ix, iy)) when a survivor is absent from KGRPNT_base (ref_only_nodes > 0), no active cell remains, or NO
// flag == 1 BGRIDP boundary entry stays active. Masked/removed BGRIDP endpoints are counted in bnd_masked_skipped:
// SWAN 41.51 SWBCPT (swanpre2.ftn:5780-5815) omits KGRPNT == 1 segment points from BGRIDP and the weights of the
// remaining entries depend only on segment geometry, so skipping them is exact. The counters are filled even on
// refusal (check_stage21_masks). ONED decks are refused (CGBOUN 1-D branch has no wet_mask support).
std::string stage21_bind_wet_mask(int32_t mxc, int32_t myc, int32_t mcgrd, bool oned, const int32_t* kgrpnt_base,
                                  const int32_t* bgridp, int32_t nbgrpt, const uint8_t* mask, Stage21WetMaskBind* out);

// Number of active slots (KGRPNT_h > 1) whose BOTLEV + wlev (SWRBC float order) is > DEPMIN (wet in SWSTPC sense).
int32_t stage21_count_wet_active(const int32_t* kgrpnt_h, int32_t ngrid, const float* botlev, int32_t mcgrd, float wlev,
                                 float depmin);

// For every 0-based slot k in 1..MCGRD-1 NOT referenced by kgrpnt_h, set DEP1/DEP2/DEP3 (when > 1) to -999.0f
// (<= DEPMIN): orphaned base slots are dry and unvisited (conv_mask 0), and the pre-built ROI plan (bound to
// KGRPNT_base) emits the SWAN exception value for them exactly as for KGRPNT == 1 cells. Returns #slots masked.
int32_t stage21_apply_inactive_dep(const int32_t* kgrpnt_h, int32_t ngrid, int32_t mcgrd, int32_t jdp1, int32_t jdp2,
                                   int32_t jdp3, float* compda);

// Hour tile plan key: exact (wlev bits, mask presence, raw mask bytes); mask_id indexes a per-run table of distinct
// raw masks (-1 = no mask). Tiles group hours ONLY when wlev_bits AND mask_id are equal (mask_id equality is exact
// byte equality of the raw masks, never a hash).
void stage21_plan_tiles_masked(const std::vector<float>& wlevs, const std::vector<int32_t>& mask_ids, int32_t max_tile,
                               bool group_by_wlev, std::vector<Stage21TilePlan>* tiles, int32_t* n_groups);

// Stage-21 v4 heterogeneous depth-epoch tile plan (G = B): packs ANY <= max_tile hours into each tile regardless of
// distinct (wlev, mask_id). When group_by_wlev == true, sorts hours deterministically by (mask_id, wlev_bits, hour_idx)
// for fast-rebind delta locality; when false, chunks hours sequentially. Always reports truthful distinct (wlev, mask_id)
// count in *n_groups.
void stage21_plan_tiles_hetero(const std::vector<float>& wlevs, const std::vector<int32_t>& mask_ids, int32_t max_tile,
                               bool group_by_wlev, std::vector<Stage21TilePlan>* tiles, int32_t* n_groups);

// Default Stage-21 ROI keywords: DEP, HS, RTP, TM01, DIR, DSPR (+ QB when has_isurf, + DISSURF when has_dissurf).
std::vector<std::string> stage21_default_qty(bool has_dissurf, bool has_isurf = true);

#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT != 0
// Validation-only mutant introspection (COMPLETELY compiled out of release builds!).
const char* stage21_mutant_name();
#endif

// Failure-code classifier (v2.1 §4): a device/table error whose text names a non-finite value ("non-finite ..." from
// build_transport_tables tcase.cpp:1261/1268 or "non_finite: N" from the uncovered-arm report) is code "non_finite",
// never "refused" (the consumer's CPU-fallback predicate must not match it).
bool stage21_err_is_non_finite(const std::string& err);

}  // namespace nest
}  // namespace swg
