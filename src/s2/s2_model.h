// Stage-2 Full-SWAN Structured Executor data model, workspace layout, and device views
// (lane stage2-s2-structured, M-S2W1, L0298/L0317).
//
// Composes all merged Stage-2 single-source physics headers under src/phys/ to cover all 69
// structured release-2-full options without touching fast-path M1PosExec (src/point/m1pos_*).
//
// Device-safe POD structs only in the core device section: zero allocation, I/O, STL, virtuals,
// or exceptions in device code; real typedef everywhere except SWAN's own DOUBLE PRECISION sites.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/fn.h"
#include "phys/curvilinear.h"
#include "phys/currents.h"
#include "phys/diffraction.h"
#include "phys/drag_ext.h"
#include "phys/mud_ice.h"
#include "phys/nl_ext.h"
#include "phys/obstacles.h"
#include "phys/qcm/qcm.h"
#include "phys/qcm/qcm_init.h"
#include "phys/sbot_ext.h"
#include "phys/setup_solver/setup2d.h"
#include "phys/setup_solver/surfbeat.h"
#include "phys/snl2.h"
#include "phys/ssurf_ext.h"
#include "phys/st6.h"
#include "phys/swcap_ext.h"
#include "phys/swind_ext.h"
#include "phys/triad.h"
#include "phys/vegetation.h"
#include "phys/wcap_ext2.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_mdia_exp.h"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"
#include "point/m1pos_xnl_contract.h"

namespace swg {
namespace s2 {

// Live production-header perturbation controls (compiled out when SWG_S2_MUTANTS == 0).
enum S2Mutant : int32_t {
  kS2MutNone = 0,
  kS2MutWindExt = 1,      // perturbs extended wind input (SWIND3/SWIND4/SWIND5/WNDPAR/ST6)
  kS2MutWcapExt = 2,      // perturbs extended whitecapping (IWCAP=1..5,7,8)
  kS2MutNlQuad = 3,       // perturbs quadruplets (IQUAD=1,2,3 + XNL hook)
  kS2MutTriadBiph = 4,    // perturbs triads/biphase (ITRIAD=1,2,3,5,11 / IBIPH=1..3)
  kS2MutSurfExt = 5,      // perturbs surf breaking (ISURF=1..4,6,7 / IDISRF / IFRSRF)
  kS2MutSbotSpec = 6,     // perturbs bottom/mud/veg/turb/ice/bragg dissipation
  kS2MutCurvCurr = 7,     // perturbs curvilinear SWGEOM / ICUR SPROXY/SPROSD/SWSIP
  kS2MutDifObsQcm = 8,    // perturbs diffraction / obstacles / QCM / RESCALE / KREPTX / ONED
};

enum S2CounterId : int32_t {
  kS2CntTasks = 0,
  kS2CntDryZeroed = 1,
  kS2CntNoUpwind = 2,
  kS2CntNoBins = 3,
  kS2CntEmaxRescale = 4,
  kS2CntSwsipIter = 5,
  kS2CntSwsipNoConv = 6,
  kS2CntRescaledRows = 7,
  kS2CntLimitUp = 8,
  kS2CntLimitDown = 9,
  kS2CntObstCross = 10,
  kS2CntDiffracPasses = 11,
  kS2CntQcmErr = 12,
  kS2CntSt6Err = 13,
  kS2CntUncovered = 14,
  kS2CntDragEcmwfErr = 15,
  kS2CntXnlErr = 16,
  kS2CntSetupErr = 17,
  // lane v23-s2-obs-diffr: SWAN writes MSGERR + PRINT lines inside the sweep for an obstacle whose reflection plus
  // transmission exceeds 1 (REFLECT REFLTST -> SWTRCF MSGERR(3, 'Kt^2 + Kr^2 > 1'), swanser.ftn:3719-3725 + 3427-3432;
  // error level 3 also suppresses the later output requests) and for a zero-length obstacle crossing segment
  // (MSGERR(2, 'obstacle is a zero-dimensional point'), swanser.ftn:3668-3672). Neither is reproduced by the
  // device path: counted on device, the hosted session abandons the solve (fail-closed, Fortran fallback).
  kS2CntObstMsgErr = 18,
  kS2NumCounters = 19,
};

// Scalar scratch indices in per-slot real workspace `scal[kS2NumScal]`.
enum S2ScalId : int32_t {
  kS2S_Rdx0 = 0,
  kS2S_Rdx1 = 1,
  kS2S_Rdy0 = 2,
  kS2S_Rdy1 = 3,
  kS2S_Etot = 4,
  kS2S_Hs = 5,
  kS2S_Hm = 6,
  kS2S_Qb = 7,
  kS2S_Ubot = 8,
  kS2S_Abrbot = 9,
  kS2S_Tmbot = 10,
  kS2S_Urmstop = 11,
  kS2S_Actot = 12,
  kS2S_Etot1 = 13,
  kS2S_Etot2 = 14,
  kS2S_Etot4 = 15,
  kS2S_Edrktot = 16,
  kS2S_Ektot = 17,
  kS2S_KmWam = 18,
  kS2S_Km01 = 19,
  kS2S_SigmWam = 20,
  kS2S_Sigm10 = 21,
  kS2S_Sigm01 = 22,
  kS2S_Ursell = 23,
  kS2S_Biphas = 24,
  kS2S_Kteta = 25,
  kS2S_Wind10 = 26,
  kS2S_Thetaw = 27,
  kS2S_Ctw = 28,
  kS2S_Stw = 29,
  kS2S_Ufric = 30,
  kS2S_Fpm = 31,
  kS2S_Aiceloc = 32,
  kS2S_Hiceloc = 33,
  kS2S_Disbk = 34,
  kS2S_SurfTemp1Lo = 35,
  kS2S_SurfTemp1Hi = 36,
  kS2S_SurfTemp2Lo = 37,
  kS2S_SurfTemp2Hi = 38,
  kS2S_SbotCfbot = 39,
  kS2S_Resc = 40,
  kS2S_Fac = 41,
  kS2S_Dhdx = 42,
  kS2S_Dhdy = 43,
  kS2S_Duxdx = 44,
  kS2S_Duxdy = 45,
  kS2S_Duydx = 46,
  kS2S_Duydy = 47,
  kS2S_Cast2 = 48,
  kS2S_Cast3 = 49,
  kS2S_Cast4 = 50,
  kS2S_Alpm = 51,
  kS2S_Sigpkd = 52,
  kS2S_NumScal = 64,
};

// Per-slot int32 metadata indices in `slots_i32`.
enum S2IntMetaId : int32_t {
  kS2I_EarlyExit = 0,  // 0=active, 1=dry, 2=no-upwind, 3=no-bins
  kS2I_Propsl = 1,
  kS2I_Icmax = 2,
  kS2I_Iddlow = 3,
  kS2I_Iddtop = 4,
  kS2I_Isslow = 5,
  kS2I_Isstop = 6,
  kS2I_Idtot = 7,
  kS2I_Istot = 8,
  kS2I_Idwmin = 9,
  kS2I_Idwmax = 10,
  kS2I_Link1 = 11,
  kS2I_Link2 = 12,
  kS2I_CadZero = 13,
  kS2I_Lpredt = 14,
  kS2I_XnlTabIdx = 15,
  kS2I_Kcgrd0 = 16,    // 16..28: 13 1-based KCGRD stencil indices
  kS2I_Ixc0 = 32,      // 32..44: 13 1-based IXCGRD
  kS2I_Iyc0 = 48,      // 48..60: 13 1-based IYCGRD
  kS2I_NumMeta = 64,
};

// Auxiliary PODs for physics parameters not yet emitted in legacy pre.0001.swgc capsules.
struct S2TurbParams {
  real pturbv1 = real(0.0f);  // PTURBV(1): CTB
  real pturbv2 = real(0.0f);  // PTURBV(2): TBCUR
  int32_t vartur = 0;         // VARTUR: 1 = read TURBV2 from COMPDA(:, JTURB2)
  real turb_const = real(0.0f);
};

struct S2BragParams {
  int32_t ibrag = 0;          // 0=off, 1=SWBRAGG1(fbdxy), 2=SWBRAGG2(SWFB per sweep), 3=SWBRAGG3+FILBRG, 4=stub
  real pbrag1 = real(0.0f);   // NREG
  real pbrag2 = real(2.0f);   // cutoff k/l
  int32_t mkbx = 0;
  int32_t mkby = 0;
  real dkbx = real(0.0f);
  real dkby = real(0.0f);
};

// Fixed-size POD parameter block copied to device constant/global views.
struct S2Params {
  // Grid & spectral dimensions
  int32_t optg = 1;       // 1=rectilinear, 3=curvilinear
  int32_t mxc = 0;
  int32_t myc = 0;
  int32_t mcgrd = 0;
  int32_t mdc = 0;
  int32_t msc = 0;
  int32_t nb = 0;         // mdc * msc
  int32_t mcmvar = 0;
  int32_t micmax = 13;
  int32_t parll = 0;

  // Control & numerical switches
  int32_t icond = 0;
  int32_t itermx = 1;
  int32_t nstatc = 0;
  int32_t nstatm = 0;
  int32_t propsc = 1;     // 1=BSBT, 2=SORDUP, 3=S&L
  int32_t propfl = 0;     // 0=default STRSD, 1=SWFLXD (refused fail-closed)
  int32_t kspher = 0;
  int32_t kreptx = 0;
  int32_t oned = 0;
  int32_t fulcir = 1;
  int32_t acupda = 1;
  int32_t brescl = 1;
  int32_t ladds = 0;
  int32_t dyndep = 0;
  int32_t varwi = 0;
  int32_t varfr = 0;
  int32_t varwlv = 0;
  int32_t varnpl = 0;
  int32_t varmud = 0;
  int32_t vartur = 0;
  int32_t varaice = 0;
  int32_t varhice = 0;
  int32_t ccurv = 0;
  int32_t tcoll = 1;
  int32_t msc4d = 0;
  int32_t nptst = 0;

  // All 69 Stage-2 structured physics / grid / solver option codes
  int32_t igen = 3;
  int32_t iwind = 0;
  int32_t idrag = 1;
  int32_t iwcap = 0;
  int32_t iwccur = 0;
  int32_t iquad = 0;
  int32_t itriad = 0;
  int32_t ibiph = 1;
  int32_t isurf = 0;
  int32_t ifrsrf = 0;
  int32_t idisrf = 0;
  int32_t ibot = 0;
  int32_t icur = 0;
  int32_t idiffr = 0;
  int32_t lsetup = 0;
  int32_t lsrfb = 0;
  int32_t numobs = 0;
  int32_t irefr = 1;
  int32_t itfre = 1;
  int32_t imud = 0;
  int32_t iveg = 0;
  int32_t iturbv = 0;
  int32_t ibrag = 0;
  int32_t iqcm = 0;
  int32_t iice = 0;

  // Missingness sentinels (strictly fail-closed on both capsule and direct C++ entries)
  bool have_wavage = false;
  real wavage = real(-1.0f);
  bool have_xnl_iq_search = false;
  int32_t xnl_iq_search = -1;
  bool have_xnl_cfg_present = false;
  int32_t xnl_cfg_present = -1;
  bool have_dt = false;
  bool have_rdtim = false;
  bool have_varaice = false;
  bool have_varhice = false;
  bool have_varnpl = false;
  bool have_varmud = false;
  bool have_vartur = false;
  bool have_varfr = false;
  bool have_varwi = false;
  bool have_varwlv = false;
  bool have_aux_st6 = false;
  bool have_aux_veg = false;
  bool have_aux_turb = false;
  bool have_aux_mud = false;
  bool have_aux_ice = false;
  bool have_aux_brag = false;
  bool have_aux_qcm = false;
  bool have_aux_obs = false;
  bool have_aux_xnl = false;
  bool have_aux_setup = false;

  // Physical and grid scalars
  real depmin = real(0.05f);
  real dx = real(1.0f);
  real dy = real(1.0f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real frinth = real(0.0f);
  real xis = real(1.0f);
  real grav = real(9.81f);
  real rho = real(1025.0f);
  real pi = real(3.14159265358979323846f);
  real pi2 = real(6.28318530717958647692f);
  real u10 = real(0.0f);
  real wdic = real(0.0f);
  real alpc = real(0.0f);
  real cospc = real(1.0f);
  real sinpc = real(0.0f);
  real xpc = real(0.0f);
  real ypc = real(0.0f);
  real xclen = real(0.0f);
  real yclen = real(0.0f);
  real rearth = real(6366197.7f);
  real degrad = real(0.017453292519943295f);
  real lendeg = real(111111.11f);
  real xoffs = real(0.0f);
  real yoffs = real(0.0f);
  real cdcap = real(99999.0f);
  real uscap = real(99999.0f);
  real cdfac = real(1.0f);
  real icewind = real(0.0f);
  real wlev = real(0.0f);
  real cosvc = real(1.0f);
  real sinvc = real(0.0f);
  real pice1 = real(0.0f);
  real pice2 = real(0.0f);
  double dt = 0.0;        // SWAN TIMECOMM REAL*8 DT (swmod1.ftn:2993)
  double rdtim = 0.0;
  int32_t it = 1;

  // SWAN parameter arrays (0-based: pnums[k-1] == Fortran PNUMS(k))
  real pnums[40] = {};
  real pwind[40] = {};
  real pwcap[16] = {};
  real pbot[10] = {};
  real psurf[20] = {};
  real ptriad[12] = {};
  real pquad[10] = {};
  real psetup[4] = {};
  real pdiffr[10] = {};
  real pwtail[10] = {};

  // 0-based COMPDA column indices (-1 = absent)
  int32_t jdp1 = -1, jdp2 = -1, jdpsav = -1;
  int32_t jhs = -1, jhsibc = -1, jqb = -1, jubot = -1, jpbot = -1;
  int32_t jursel = -1, jbiph = -1, jbotlv = -1, jgamma = -1;
  int32_t justar = -1, jzel = -1, jtauw = -1, jfrc2 = -1;
  int32_t jwx2 = -1, jwy2 = -1, jvx1 = -1, jvx2 = -1, jvy1 = -1, jvy2 = -1;
  int32_t jwlv2 = -1, jnpla2 = -1, jturb2 = -1, jmudl1 = -1, jmudl2 = -1;
  int32_t jaice2 = -1, jhice2 = -1;
  int32_t jdhs = -1, jdtm = -1, jsetup = -1;
  // ADDDIS target columns
  int32_t jdiss = -1, jleak = -1;
  int32_t jdsxw = -1, jdsxs = -1, jdsxb = -1, jdsxl = -1;
  int32_t jdsxv = -1, jdsxt = -1, jdsxm = -1, jdsxi = -1;
  int32_t jgsxw = -1, jgenr = -1;
  int32_t jrsxq = -1, jrsxt = -1, jrsxb = -1, jrsxc = -1, jreds = -1;
  int32_t jtsxg = -1, jtsxt = -1, jtsxs = -1, jtran = -1, jrads = -1;

  // Embedded physics constant packs (populated once in host loader / prep)
  phys::WindExtConst wind_ext{};
  phys::DragExtConst drag_ext{};
  phys::St6Const st6{};
  phys::WcapExtConst wcap_ext{};
  phys::WcapExt2Const wcap_ext2{};
  phys::DiaExtConst dia_ext{};
  Snl2Const snl2{};
  TriadConst triad{};
  phys::SpbConst spb{};
  phys::Lta11Const lta11{};
  phys::SurfExtConst surf_ext{};
  phys::SurfExt2Const surf_ext2{};
  phys::SbotExtConst sbot_ext{};
  phys::BiphaseExtConst biph_ext{};
  phys::DiffracParams diffrac{};
  phys::MudParams mud{};
  phys::IceParams ice{};
  S2TurbParams turb{};
  S2BragParams brag{};
  int32_t veg_ilmax = 0;
  int32_t qtl2_len = 0;

  // XNL / MDIA / Setup / Surfbeat parameters (Merges #53 + #54 + ADR-0008)
  int32_t mdia = 6;
  phys::xnl::XnlConfig xnl_cfg{};
  phys::xnl::XnlMode xnl_mode = phys::xnl::XnlMode::kStrict;
  int32_t xnl_lag_stride = 1;
  int32_t xnl_crown_mutant = phys::xnl::kXnlCrownMutNone;
  int32_t srfb_ntf = -1;       // < 0: Pass 1 (short wave); > 0: Pass 2 (IG wave)
  real srfb_dfiem = real(0.01f);
  real srfb_e_trsh = real(0.05f);
  int32_t srfb_nmax = 3000;
  int32_t srfb_sflog = 0;
  phys::setup::SetupConst setup_c{};
  phys::srfb::IemConst iem_c{};

  int32_t mutant = kS2MutNone;
};

// Per-worker-slot workspace layout (zero local stack arrays in CUDA kernels!).
struct S2WsLayout {
  // Real (float) buffer offsets per slot
  int64_t imatra = 0;
  int64_t imatda = 0;
  int64_t imatla = 0;
  int64_t imatua = 0;
  int64_t imat5l = 0;
  int64_t imat6u = 0;
  int64_t ac2old = 0;
  int64_t cax1 = 0;
  int64_t cay1 = 0;
  int64_t cas1 = 0;
  int64_t cad1 = 0;
  int64_t kwave = 0;     // 13 * msc
  int64_t cgo = 0;       // 13 * msc
  int64_t dmw = 0;       // 5 * msc
  int64_t cgo_old = 0;   // 13 * msc (PROPSL == 3 && NSTATC > 0)
  int64_t fs = 0;        // msc
  int64_t fs2 = 0;       // msc
  int64_t sbuf = 0;      // 10 * msc (SINTGRL parallel moments)
  int64_t scal = 0;      // kS2S_NumScal
  int64_t alimw = 0;     // nb (IWIND=1,2 or PRECOR)
  int64_t groww = 0;     // nb (IWIND=1,2 or PRECOR)
  int64_t frfac = 0;     // msc (IFRSRF==1)
  int64_t sveget = 0;    // msc (IVEG>0)
  int64_t fdd_tmp = 0;   // msc (IVEG==2)
  int64_t sbot_cf = 0;   // msc (IBOT==4)
  int64_t obredf = 0;    // 2 * nb (NUMOBS>0)
  int64_t reflso = 0;    // nb (NUMOBS>0)
  int64_t prdif = 0;     // mdc (NUMOBS>0)
  int64_t sip_cmatda = 0;
  int64_t sip_cmatla = 0;
  int64_t sip_cmatua = 0;
  int64_t sip_cmat5l = 0;
  int64_t sip_cmat6u = 0;
  int64_t sip_res = 0;
  int64_t sip_loperi = 0;
  int64_t sip_upperi = 0;
  int64_t icolu2 = 0;
  int64_t nl_scratch = 0;  // shared scratch for DIA/triads/ST6/surf7
  int64_t tri_buf = 0;     // LTA/DCTA triad buffer
  int64_t qtl2_pt = 0;     // per-point QTRI2 scratch for SPB/FTIM/LTA11/LTA/DCTA
  int64_t fbd = 0;         // mdc * mdc * msc (IBRAG == 2 || IBRAG == 3)
  int64_t adddis_base = 0; // (8+8+1+1+4+4+3+3+1)*nb = 33*nb when ladds != 0
  // XNL / WRT (IQUAD = 51, 52, 53) per-slot scratch
  int64_t xnl_aquad = -1;
  int64_t xnl_nspec = -1;
  int64_t xnl_out = -1;
  int64_t xnl_cg = -1;
  int64_t xnl_dsig = -1;
  int64_t xnl_pt_q = -1;      // 8*msc + 2*mdc for per-point Q_INIT (IQUAD=53)
  int64_t xnl_pair_t13 = -1;  // max_xnl_pairs
  int64_t xnl_pair_d1 = -1;   // max_xnl_pairs
  int64_t xnl_pair_d3 = -1;   // max_xnl_pairs
  int64_t qcm_r_base = 0;  // QcmWork real arrays (when iqcm > 0 || igen == 4)
  int64_t total_reals = 0;

  // Int32 buffer offsets per slot
  int64_t i_meta = 0;     // kS2I_NumMeta
  int64_t i_idcmin = 0;   // msc
  int64_t i_idcmax = 0;   // msc
  int64_t i_sector = 0;   // msc
  int64_t i_iscmin = 0;   // mdc
  int64_t i_iscmax = 0;   // mdc
  int64_t total_i32 = 0;

  // Uint8 buffer offsets per slot
  int64_t u_anybin = 0;   // nb
  int64_t u_anyblk = 0;   // nb
  int64_t u_xnl_pair_active = -1;
  int64_t total_u8 = 0;

  // Float64 buffer offsets per slot (QCM FFT arrays only)
  int64_t d_qcm_cft = 0;
  int64_t d_qcm_rft = 0;
  int64_t d_qcm_sft = 0;
  int64_t d_qcm_wft = 0;
  int64_t d_qcm_cfd = 0;
  int64_t d_qcm_wfd = 0;
  int64_t total_f64 = 0;
};

SWG_FN int64_t s2_align8(int64_t x) { return (x + 7) & ~int64_t{7}; }

inline S2WsLayout s2_build_ws_layout(const S2Params& p, const phys::qcm::QcmConst* qcm_c = nullptr,
                                     const phys::xnl::Dia4Comp* dia4_comps = nullptr,
                                     int32_t dia4_count = 0, int32_t max_xnl_pairs = 0,
                                     bool alloc_inlevel_xnl = true) {
  S2WsLayout w{};
  const int64_t mdc = p.mdc;
  const int64_t msc = p.msc;
  const int64_t nb = p.nb;
  int64_t off = 0;
  auto alloc_r = [&](int64_t n) -> int64_t {
    if (n <= 0) return -1;
    const int64_t r = off;
    off = s2_align8(off + n);
    return r;
  };

  w.imatra = alloc_r(nb);
  w.imatda = alloc_r(nb);
  w.imatla = alloc_r(nb);
  w.imatua = alloc_r(nb);
  w.imat5l = alloc_r(nb);
  w.imat6u = alloc_r(nb);
  w.ac2old = alloc_r(nb);
  w.cax1 = alloc_r(nb);
  w.cay1 = alloc_r(nb);
  w.cas1 = alloc_r(nb);
  w.cad1 = alloc_r(nb);
  w.kwave = alloc_r(13 * msc);
  w.cgo = alloc_r(13 * msc);
  w.dmw = alloc_r(5 * msc);
  w.cgo_old = (p.propsc == 3 && p.nstatc > 0) ? alloc_r(13 * msc) : -1;
  w.fs = alloc_r(msc);
  w.fs2 = alloc_r(msc);
  w.sbuf = alloc_r(10 * msc);
  w.scal = alloc_r(kS2S_NumScal);

  const bool need_gen12 = (p.iwind == 1 || p.iwind == 2 || (p.iwind >= 3 && p.nstatc == 0 && p.icond != 4));
  w.alimw = need_gen12 ? alloc_r(nb) : -1;
  w.groww = need_gen12 ? alloc_r(nb) : -1;
  w.frfac = (p.ifrsrf != 0) ? alloc_r(msc) : -1;
  w.sveget = (p.iveg > 0) ? alloc_r(msc) : -1;
  w.fdd_tmp = (p.iveg == 2) ? alloc_r(msc) : -1;
  w.sbot_cf = (p.ibot == 4 || p.ibot == 5) ? alloc_r(msc) : -1;
  w.obredf = (p.numobs > 0) ? alloc_r(2 * nb) : -1;
  w.reflso = (p.numobs > 0) ? alloc_r(nb) : -1;
  w.prdif = (p.numobs > 0) ? alloc_r(mdc) : -1;

  if (p.icur != 0 || p.dyndep != 0) {
    w.sip_cmatda = alloc_r(nb);
    w.sip_cmatla = alloc_r(nb);
    w.sip_cmatua = alloc_r(nb);
    w.sip_cmat5l = alloc_r(nb);
    w.sip_cmat6u = alloc_r(nb);
    w.sip_res = alloc_r(nb);
    w.sip_loperi = alloc_r(msc);
    w.sip_upperi = alloc_r(msc);
    w.icolu2 = alloc_r(mdc);
  } else {
    w.sip_cmatda = w.sip_cmatla = w.sip_cmatua = w.sip_cmat5l = w.sip_cmat6u = -1;
    w.sip_res = w.sip_loperi = w.sip_upperi = w.icolu2 = -1;
  }

  // Reusable nonlinear / ST6 / surf7 scratch sized to max requirement
  int64_t scratch_n = 2 * msc;
  if (p.iquad == 1) {
    const int64_t n = phys::snl1_compact_scratch_reals(p.dia_ext, p.mdc);
    if (n > scratch_n) scratch_n = n;
  } else if (p.iquad == 2) {
    const int64_t n = snl2_compact_scratch_reals(p.snl2, p.mdc);
    if (n > scratch_n) scratch_n = n;
    const int32_t mx = (p.snl2.idm1 > p.snl2.idp1) ? p.snl2.idm1 : p.snl2.idp1;
    const int32_t ue_rows = p.snl2.ishgh - p.snl2.islow + 1;
    const int32_t ue_w_full = p.mdc + 4 * mx + 1;
    const int32_t s_max = (p.snl2.isp1 > -p.snl2.ism1) ? p.snl2.isp1 : -p.snl2.ism1;
    const int32_t sa_row0 = 1 - s_max;
    const int32_t sa_rows = p.snl2.ischg - sa_row0 + 1;
    const int32_t sa_w_full = p.mdc + 2 * mx + 1;
    if (ue_rows > 0 && sa_rows > 0) {
      const int64_t n_full = static_cast<int64_t>(ue_rows) * ue_w_full +
                             2 * static_cast<int64_t>(sa_rows) * sa_w_full;
      if (n_full > scratch_n) scratch_n = n_full;
    }
  } else if (p.iquad == 3) {
    const int64_t n = phys::snl3_compact_scratch_reals(p.dia_ext, p.mdc);
    if (n > scratch_n) scratch_n = n;
  } else if (p.iquad == 4 && dia4_comps && dia4_count > 0) {
    const int64_t n = phys::xnl::mdia4_max_scratch_reals(dia4_comps, dia4_count, p.mdc);
    if (n > scratch_n) scratch_n = n;
  } else if (p.iquad == 8 && dia4_comps && dia4_count > 0) {
    const int64_t n = phys::xnl::dia48_scratch_reals(dia4_comps[0], p.mdc);
    if (n > scratch_n) scratch_n = n;
  }
  if (p.iwind == 8) {
    const int64_t n = phys::st6_dbyb_scratch_reals(p.msc);
    if (n > scratch_n) scratch_n = n;
  }
  if (p.iwcap == 8) {
    const int64_t n = phys::st6_swcap8_scratch_reals(p.msc);
    if (n > scratch_n) scratch_n = n;
  }
  if (p.itriad == 1) {
    const int64_t n = msc;
    if (n > scratch_n) scratch_n = n;
    w.tri_buf = alloc_r(lta_scratch_reals(p.triad, p.mdc, p.msc));
    w.qtl2_pt = alloc_r(2 * msc);
  } else if (p.itriad == 2 || p.itriad == 3) {
    const int64_t n = phys::swftim_scratch_reals(p.mdc, p.msc);
    if (n > scratch_n) scratch_n = n;
    w.tri_buf = -1;
    w.qtl2_pt = alloc_r(static_cast<int64_t>(4) * phys::spb_pair_count(p.msc));
  } else if (p.itriad == 5) {
    const int32_t msc4d = (p.triad.msc4d > 0) ? p.triad.msc4d : p.msc4d;
    const int64_t n = dcta_otf_tmp_reals(p.msc, msc4d);
    if (n > scratch_n) scratch_n = n;
    w.tri_buf = alloc_r(dcta_scratch_reals(p.mdc, p.msc));
    w.qtl2_pt = alloc_r(2 * static_cast<int64_t>(msc4d));
  } else if (p.itriad == 11) {
    const int64_t n = phys::lta11_scratch_reals(p.lta11, p.mdc, p.msc);
    if (n > scratch_n) scratch_n = n;
    w.tri_buf = -1;
    w.qtl2_pt = alloc_r(2 * msc);
  } else {
    w.tri_buf = -1;
    w.qtl2_pt = -1;
  }
  w.nl_scratch = alloc_r(scratch_n);
  w.fbd = (p.ibrag == 2 || p.ibrag == 3) ? alloc_r(mdc * mdc * msc) : -1;
  w.adddis_base =
      (p.ladds != 0 || p.iqcm > 0 || p.igen == 4 || p.imud != 0 || p.iveg > 0 || p.iice >= 3) ? alloc_r(33 * nb) : -1;

  if ((p.iquad == 51 || p.iquad == 52 || p.iquad == 53) && alloc_inlevel_xnl) {
    w.xnl_aquad = alloc_r(nb);
    w.xnl_nspec = alloc_r(nb);
    w.xnl_out = alloc_r(nb);
    w.xnl_cg = alloc_r(msc);
    w.xnl_dsig = alloc_r(msc);
    w.xnl_pt_q = (p.iquad == 53) ? alloc_r(8 * msc + 2 * mdc) : -1;
    const int64_t np = (max_xnl_pairs > 0) ? static_cast<int64_t>(max_xnl_pairs) : 1;
    w.xnl_pair_t13 = alloc_r(np);
    w.xnl_pair_d1 = alloc_r(np);
    w.xnl_pair_d3 = alloc_r(np);
  }

  // QCM workspace (real + double)
  w.qcm_r_base = -1;
  w.d_qcm_cft = w.d_qcm_rft = w.d_qcm_sft = w.d_qcm_wft = w.d_qcm_cfd = w.d_qcm_wfd = -1;
  w.total_f64 = 0;
  if ((p.iqcm > 0 || p.igen == 4) && qcm_c != nullptr) {
    const int32_t lenwft = 2 * qcm_c->ncoz * qcm_c->ncoz;
    const int32_t lenwfd = 2 * qcm_c->myd * qcm_c->mxd;
    const phys::qcm::QcmWorkSizes qs =
        phys::qcm::qcm_work_sizes(qcm_c->mkxc, qcm_c->mkyc, qcm_c->ncoz, p.msc, qcm_c->mxd, qcm_c->myd,
                                  lenwft, lenwfd);
    int64_t qr = 0;
    qr = s2_align8(qr + qs.w);
    qr = s2_align8(qr + qs.plane);  // dwdx
    qr = s2_align8(qr + qs.plane);  // dwdy
    qr = s2_align8(qr + qs.plane);  // arr
    qr = s2_align8(qr + qs.sig);    // sigft
    qr = s2_align8(qr + qs.sig);    // cgft
    qr = s2_align8(qr + qs.cplx4);  // uxft
    qr = s2_align8(qr + qs.cplx4);  // uyft
    qr = s2_align8(qr + qs.dz);     // dz
    qr = s2_align8(qr + qs.dgrid);  // disqc
    qr = s2_align8(qr + qs.dgrid);  // wd
    qr = s2_align8(qr + 8);         // scal[4]
    w.qcm_r_base = alloc_r(qr);

    int64_t doff = 0;
    auto alloc_d = [&](int64_t n) -> int64_t {
      if (n <= 0) return -1;
      const int64_t r = doff;
      doff = s2_align8(doff + n);
      return r;
    };
    w.d_qcm_cft = alloc_d(qs.cft);
    w.d_qcm_rft = alloc_d(qs.rft);
    w.d_qcm_sft = alloc_d(qs.rft);
    w.d_qcm_wft = alloc_d(qs.wft);
    w.d_qcm_cfd = alloc_d(qs.cfd);
    w.d_qcm_wfd = alloc_d(qs.wfd);
    w.total_f64 = doff;
  }
  w.total_reals = off;

  int64_t ioff = 0;
  auto alloc_i = [&](int64_t n) -> int64_t {
    const int64_t r = ioff;
    ioff = s2_align8(ioff + n);
    return r;
  };
  w.i_meta = alloc_i(kS2I_NumMeta);
  w.i_idcmin = alloc_i(msc);
  w.i_idcmax = alloc_i(msc);
  w.i_sector = alloc_i(msc);
  w.i_iscmin = alloc_i(mdc);
  w.i_iscmax = alloc_i(mdc);
  w.total_i32 = ioff;

  int64_t uoff = 0;
  auto alloc_u = [&](int64_t n) -> int64_t {
    const int64_t r = uoff;
    uoff = s2_align8(uoff + n);
    return r;
  };
  w.u_anybin = alloc_u(nb);
  w.u_anyblk = alloc_u(nb);
  if ((p.iquad == 51 || p.iquad == 52 || p.iquad == 53) && alloc_inlevel_xnl) {
    const int64_t np = (max_xnl_pairs > 0) ? static_cast<int64_t>(max_xnl_pairs) : 1;
    w.u_xnl_pair_active = alloc_u(np);
  } else {
    w.u_xnl_pair_active = -1;
  }
  w.total_u8 = uoff;

  return w;
}

// Per-sweep runtime arguments passed BY VALUE to point kernels (zero stack spills on CUDA!).
struct S2SweepArgs {
  int32_t iter = 1;       // 1-based iteration
  int32_t swpdir = 1;     // 1..4
  int32_t ksx = -1;
  int32_t ksy = -1;
  int32_t iwind_eff = 0;  // PRECOR-adjusted IWIND for this iter
  int32_t iwcap_eff = 0;  // PRECOR-adjusted IWCAP for this iter
  int32_t iquad_eff = 0;  // PRECOR-adjusted IQUAD for this iter
  real pnums20_eff = real(0.1f);
  real pnums30_eff = real(0.0f);
  int32_t modgam = 1;     // Salmon BKD MODGAM active flag
  int32_t slot_offset = 0;
  int32_t level_count = 0;
  const int32_t* level_ix = nullptr;  // 1-based IX for tasks in current level
  const int32_t* level_iy = nullptr;  // 1-based IY for tasks in current level
  // ADR-0008 pre-sweep XNL hoisting & shadow validation controls
  bool xnl_hoisted = false;
  bool xnl_shadow = false;
  uint64_t xnl_expected_gen = 0;
  int32_t xnl_crown_mutant = phys::xnl::kXnlCrownMutNone;
};

// Per-slot QCM call descriptor stored in global memory (avoids local stack frames on CUDA).
struct S2QcmSlot {
  phys::qcm::QcmPoint pt{};
  phys::qcm::QcmFields fields{};
  phys::qcm::QcmWork wk{};
  phys::qcm::QcmSurfIn sin{};
  phys::qcm::QcmMats mats{};
};

// Device-visible pointer bundle (read-only static fields + mutable state + per-slot workspaces).
struct S2DeviceViews {
  S2Params p;
  S2WsLayout ws;

  // Static grid & spectral tables
  const int32_t* kgrpnt = nullptr;  // [mxc * myc] Fortran column-major (ix-1) + mxc*(iy-1)
  const real* xcgrid = nullptr;     // [mxc * myc]
  const real* ycgrid = nullptr;     // [mxc * myc]
  const real* spcsig = nullptr;     // [msc]
  const real* spcdir = nullptr;     // [6 * mdc] Fortran col-major: col c at c*mdc + id
  const real* sigpow = nullptr;     // [6 * msc] Fortran col-major: col c at c*msc + is
  const real* coslat = nullptr;     // [mcgrd] when kspher > 0
  const real* tanlat = nullptr;     // [mcgrd] when kspher > 0

  // Precomputed NL / triad / special tables
  const real* af11 = nullptr;       // [msc4ma - msc4mi + 1]
  const real* qtl1 = nullptr;       // [2 * msc4d] (DCTA) or [spb_pairs] (SPB/FTIM wis)
  const real* qtl2 = nullptr;       // [mcgrd * qtl2_len] (LTA/DCTA prebuilt)
  const int32_t* qtl1_is3 = nullptr;// [spb_pairs] (SPB/FTIM is3)
  const int32_t* pair_is1 = nullptr;// [msc4d] (DCTA)
  const int32_t* pair_is2 = nullptr;// [msc4d] (DCTA)
  const phys::VegLayer* veg_layers = nullptr;
  const phys::ObstacleDesc* obsts = nullptr;
  const int32_t* cross = nullptr;   // [2 * mcgrd] (link0=0..1, pt 1..mcgrd -> 2*(k-1)+link0)
  const real* fb = nullptr;         // [mkbx * mkby * mcgrd] (IBRAG=2,3)
  const real* fbdxy = nullptr;      // [mdc * mdc * msc * mcgrd] (IBRAG=1)
  phys::qcm::QcmConst qcm_p1{};     // QcmConst with propsl=1 (zero stack copy on device!)
  phys::qcm::QcmConst qcm_p2{};     // QcmConst with propsl=2 (zero stack copy on device!)

  // XNL / MDIA / SWSNL8 device tables (Merge #53)
  const phys::xnl::Dia4Comp* dia4_comps = nullptr;
  const real* dia4_af11_pool = nullptr;
  int32_t xnl_num_tables = 0;
  const phys::xnl::XnlSpectralView* xnl_specs = nullptr;
  const phys::xnl::XnlTableView* xnl_tables = nullptr;
  const phys::xnl::XnlPairScheduleView* xnl_scheds = nullptr;

  // Surfbeat Pass-2 bound IG spectrum for obstacle reflection (SwanIEM.ftn90:289, swanser.ftn:3328)
  const real* ebig = nullptr;

  // Mutable simulation state
  real* ac2 = nullptr;              // [mcgrd * nb]
  const real* ac1 = nullptr;        // [mcgrd * nb]
  real* compda = nullptr;           // [mcmvar * mcgrd]

  // Persistent per-iteration / cross-sweep auxiliary grid arrays
  real* urmstop = nullptr;          // [mcgrd]
  real* bphtmp = nullptr;           // [mcgrd]
  real* memnl4 = nullptr;           // [mcgrd * nb]
  real* memsina = nullptr;          // [mcgrd * nb]
  real* memsinb = nullptr;          // [mcgrd * nb]
  real* membrg = nullptr;           // [mcgrd * nb]
  real* memqcm = nullptr;           // [mcgrd * nb]
  real* memqcb = nullptr;           // [mcgrd * nb]
  real* disbk0 = nullptr;           // [mcgrd]
  real* disbk1 = nullptr;           // [mcgrd]
  real* dif_k = nullptr;            // [mcgrd]
  real* dif_cg = nullptr;           // [mcgrd]
  real* dif_en_a = nullptr;         // [mcgrd]
  real* dif_en_b = nullptr;         // [mcgrd]
  real* difparam = nullptr;         // [mcgrd]
  real* difpardx = nullptr;         // [mcgrd]
  real* difpardy = nullptr;         // [mcgrd]

  // Convergence state arrays (SWSTPC / SACCUR)
  real* hsacc0 = nullptr;
  real* hsacc1 = nullptr;
  real* hsacc2 = nullptr;
  real* sacc0 = nullptr;
  real* sacc1 = nullptr;
  real* sacc2 = nullptr;
  real* hsdifc = nullptr;
  real* tmdifc = nullptr;

  // Per-worker-slot workspace arenas
  real* slots_r = nullptr;
  int32_t* slots_i32 = nullptr;
  uint8_t* slots_u8 = nullptr;
  double* slots_f64 = nullptr;
  S2QcmSlot* qcm_slots = nullptr;

  // Counters & diagnostics
  uint64_t* counters = nullptr;
  int32_t* nocnv = nullptr;

  // ADR-0008 pre-sweep XNL hoisting generation-tagged view & validation shadow state
  XnlMemnl4View xnl_memnl4_view{};
  const uint64_t* xnl_pt_gen = nullptr;       // [mcgrd] per-point iteration stamped by hoisted pass
  real* xnl_shadow_ref = nullptr;             // [max_slots * nb] validation-only live SWINTFXNL scratch
  XnlHoistShadowStats* xnl_shadow_stats = nullptr;
};

// Host-side level-scheduled DAG for one sweep direction.
struct S2SweepSched {
  int32_t swpdir = 1;
  int32_t ksx = -1;
  int32_t ksy = -1;
  int32_t ix1 = 1, ix2 = 1, iy1 = 1, iy2 = 1, iystep = 1;
  std::vector<int32_t> level_ptr;
  std::vector<int32_t> level_ix;   // 1-based IX per scheduled task
  std::vector<int32_t> level_iy;   // 1-based IY per scheduled task
  int32_t max_width = 0;
  int64_t raw_edges = 0;
  int64_t war_edges = 0;
};

// Complete host-side Stage-2 structured case.
struct S2Case {
  S2Params p;
  std::vector<int32_t> kgrpnt;
  std::vector<real> xcgrid;
  std::vector<real> ycgrid;
  std::vector<real> spcsig;
  std::vector<real> spcdir;
  std::vector<real> sigpow;
  std::vector<real> coslat;
  std::vector<real> tanlat;

  // Initial state from capsule
  std::vector<real> ac2_init;
  std::vector<real> ac1_init;
  std::vector<real> compda_init;

  // Precomputed NL/triad tables
  std::vector<real> af11;
  std::vector<real> qtl1;
  std::vector<real> qtl2;
  std::vector<int32_t> qtl1_is3;
  std::vector<int32_t> pair_is1;
  std::vector<int32_t> pair_is2;

  // Auxiliary special-physics arrays (populated by direct callers or capsule extensions)
  std::vector<phys::VegLayer> veg_layers;
  std::vector<int32_t> cross;
  std::vector<phys::ObstacleDesc> obsts;
  std::vector<std::vector<real>> obst_xcrp;
  std::vector<std::vector<real>> obst_ycrp;
  std::vector<std::vector<real>> obst_trcf1d;
  std::vector<std::vector<real>> obst_trcf2d;
  std::vector<real> fb;
  std::vector<real> fbdxy;

  // QCM host tables (built via phys::qcm::swqcinit + cfft2i)
  phys::qcm::QcmConst qcm{};
  std::vector<real> qcm_kx, qcm_ky, qcm_xpsc, qcm_xpd, qcm_ypd, qcm_kxd, qcm_kyd;
  std::vector<double> qcm_wsave, qcm_wsavd;
  std::vector<real> qcm_depth_arr, qcm_ux_arr, qcm_uy_arr, qcm_wlev_arr;
  phys::qcm::QcmInitIn qcm_init_in{};  // host-only raw SCAT params (raw pointers kept null)
  bool has_qcm_init_in = false;
  std::vector<int32_t> bgridp;
  int32_t nbgrpt = 0;

  // XNL / MDIA / SWSNL8 host tables (Merge #53 + ADR-0008 2-Ring plan)
  std::vector<phys::xnl::Dia4Comp> dia4_comps;
  std::vector<real> dia4_af11_pool;
  phys::xnl::XnlDatabase xnl_db{};
  std::shared_ptr<const phys::xnl::XnlRingPlanHost> xnl_ring_plan;

  // Surfbeat Pass-2 bound IG spectrum (Merge #54)
  std::vector<real> ebig;

  // 4-sweep conflict-checked DAG schedules
  S2SweepSched sched[4];

  S2Case() = default;
  S2Case(const S2Case& o)
      : p(o.p), kgrpnt(o.kgrpnt), xcgrid(o.xcgrid), ycgrid(o.ycgrid), spcsig(o.spcsig),
        spcdir(o.spcdir), sigpow(o.sigpow), coslat(o.coslat), tanlat(o.tanlat),
        ac2_init(o.ac2_init), ac1_init(o.ac1_init), compda_init(o.compda_init),
        af11(o.af11), qtl1(o.qtl1), qtl2(o.qtl2), qtl1_is3(o.qtl1_is3),
        pair_is1(o.pair_is1), pair_is2(o.pair_is2),
        veg_layers(o.veg_layers), cross(o.cross), obsts(o.obsts),
        obst_xcrp(o.obst_xcrp), obst_ycrp(o.obst_ycrp),
        obst_trcf1d(o.obst_trcf1d), obst_trcf2d(o.obst_trcf2d),
        fb(o.fb), fbdxy(o.fbdxy), qcm(o.qcm),
        qcm_kx(o.qcm_kx), qcm_ky(o.qcm_ky), qcm_xpsc(o.qcm_xpsc),
        qcm_xpd(o.qcm_xpd), qcm_ypd(o.qcm_ypd), qcm_kxd(o.qcm_kxd), qcm_kyd(o.qcm_kyd),
        qcm_wsave(o.qcm_wsave), qcm_wsavd(o.qcm_wsavd),
        qcm_depth_arr(o.qcm_depth_arr), qcm_ux_arr(o.qcm_ux_arr),
        qcm_uy_arr(o.qcm_uy_arr), qcm_wlev_arr(o.qcm_wlev_arr),
        qcm_init_in(o.qcm_init_in), has_qcm_init_in(o.has_qcm_init_in),
        bgridp(o.bgridp), nbgrpt(o.nbgrpt),
        dia4_comps(o.dia4_comps), dia4_af11_pool(o.dia4_af11_pool),
        xnl_db(o.xnl_db), xnl_ring_plan(o.xnl_ring_plan), ebig(o.ebig),
        sched{o.sched[0], o.sched[1], o.sched[2], o.sched[3]} {
    rebind_views();
  }
  S2Case& operator=(const S2Case& o) {
    if (this == &o) return *this;
    S2Case tmp(o);
    *this = std::move(tmp);
    return *this;
  }
  S2Case(S2Case&& o) noexcept
      : p(std::move(o.p)), kgrpnt(std::move(o.kgrpnt)), xcgrid(std::move(o.xcgrid)),
        ycgrid(std::move(o.ycgrid)), spcsig(std::move(o.spcsig)), spcdir(std::move(o.spcdir)),
        sigpow(std::move(o.sigpow)), coslat(std::move(o.coslat)), tanlat(std::move(o.tanlat)),
        ac2_init(std::move(o.ac2_init)), ac1_init(std::move(o.ac1_init)),
        compda_init(std::move(o.compda_init)), af11(std::move(o.af11)), qtl1(std::move(o.qtl1)),
        qtl2(std::move(o.qtl2)), qtl1_is3(std::move(o.qtl1_is3)),
        pair_is1(std::move(o.pair_is1)), pair_is2(std::move(o.pair_is2)),
        veg_layers(std::move(o.veg_layers)), cross(std::move(o.cross)), obsts(std::move(o.obsts)),
        obst_xcrp(std::move(o.obst_xcrp)), obst_ycrp(std::move(o.obst_ycrp)),
        obst_trcf1d(std::move(o.obst_trcf1d)), obst_trcf2d(std::move(o.obst_trcf2d)),
        fb(std::move(o.fb)), fbdxy(std::move(o.fbdxy)), qcm(std::move(o.qcm)),
        qcm_kx(std::move(o.qcm_kx)), qcm_ky(std::move(o.qcm_ky)), qcm_xpsc(std::move(o.qcm_xpsc)),
        qcm_xpd(std::move(o.qcm_xpd)), qcm_ypd(std::move(o.qcm_ypd)),
        qcm_kxd(std::move(o.qcm_kxd)), qcm_kyd(std::move(o.qcm_kyd)),
        qcm_wsave(std::move(o.qcm_wsave)), qcm_wsavd(std::move(o.qcm_wsavd)),
        qcm_depth_arr(std::move(o.qcm_depth_arr)), qcm_ux_arr(std::move(o.qcm_ux_arr)),
        qcm_uy_arr(std::move(o.qcm_uy_arr)), qcm_wlev_arr(std::move(o.qcm_wlev_arr)),
        qcm_init_in(o.qcm_init_in), has_qcm_init_in(o.has_qcm_init_in),
        bgridp(std::move(o.bgridp)), nbgrpt(o.nbgrpt),
        dia4_comps(std::move(o.dia4_comps)), dia4_af11_pool(std::move(o.dia4_af11_pool)),
        xnl_db(std::move(o.xnl_db)), xnl_ring_plan(std::move(o.xnl_ring_plan)), ebig(std::move(o.ebig)),
        sched{std::move(o.sched[0]), std::move(o.sched[1]), std::move(o.sched[2]), std::move(o.sched[3])} {
    rebind_views();
  }
  S2Case& operator=(S2Case&& o) noexcept {
    if (this == &o) return *this;
    p = std::move(o.p);
    kgrpnt = std::move(o.kgrpnt);
    xcgrid = std::move(o.xcgrid);
    ycgrid = std::move(o.ycgrid);
    spcsig = std::move(o.spcsig);
    spcdir = std::move(o.spcdir);
    sigpow = std::move(o.sigpow);
    coslat = std::move(o.coslat);
    tanlat = std::move(o.tanlat);
    ac2_init = std::move(o.ac2_init);
    ac1_init = std::move(o.ac1_init);
    compda_init = std::move(o.compda_init);
    af11 = std::move(o.af11);
    qtl1 = std::move(o.qtl1);
    qtl2 = std::move(o.qtl2);
    qtl1_is3 = std::move(o.qtl1_is3);
    pair_is1 = std::move(o.pair_is1);
    pair_is2 = std::move(o.pair_is2);
    veg_layers = std::move(o.veg_layers);
    cross = std::move(o.cross);
    obsts = std::move(o.obsts);
    obst_xcrp = std::move(o.obst_xcrp);
    obst_ycrp = std::move(o.obst_ycrp);
    obst_trcf1d = std::move(o.obst_trcf1d);
    obst_trcf2d = std::move(o.obst_trcf2d);
    fb = std::move(o.fb);
    fbdxy = std::move(o.fbdxy);
    qcm = std::move(o.qcm);
    qcm_kx = std::move(o.qcm_kx);
    qcm_ky = std::move(o.qcm_ky);
    qcm_xpsc = std::move(o.qcm_xpsc);
    qcm_xpd = std::move(o.qcm_xpd);
    qcm_ypd = std::move(o.qcm_ypd);
    qcm_kxd = std::move(o.qcm_kxd);
    qcm_kyd = std::move(o.qcm_kyd);
    qcm_wsave = std::move(o.qcm_wsave);
    qcm_wsavd = std::move(o.qcm_wsavd);
    qcm_depth_arr = std::move(o.qcm_depth_arr);
    qcm_ux_arr = std::move(o.qcm_ux_arr);
    qcm_uy_arr = std::move(o.qcm_uy_arr);
    qcm_wlev_arr = std::move(o.qcm_wlev_arr);
    qcm_init_in = o.qcm_init_in;
    has_qcm_init_in = o.has_qcm_init_in;
    bgridp = std::move(o.bgridp);
    nbgrpt = o.nbgrpt;
    dia4_comps = std::move(o.dia4_comps);
    dia4_af11_pool = std::move(o.dia4_af11_pool);
    xnl_db = std::move(o.xnl_db);
    xnl_ring_plan = std::move(o.xnl_ring_plan);
    ebig = std::move(o.ebig);
    for (int32_t s = 0; s < 4; ++s) sched[s] = std::move(o.sched[s]);
    rebind_views();
    return *this;
  }

  void rebind_views() noexcept;
};

// Construct self-owned non-aliasing views strictly from `c`'s active owning vectors.
inline phys::xnl::XnlSpectralView s2_bound_xnl_spec(const phys::xnl::XnlSpectralHost& sh) noexcept {
  phys::xnl::XnlSpectralView v = sh.view;
  v.q_f = sh.q_f.empty() ? nullptr : sh.q_f.data();
  v.q_df = sh.q_df.empty() ? nullptr : sh.q_df.data();
  v.q_sig = sh.q_sig.empty() ? nullptr : sh.q_sig.data();
  v.q_dsig = sh.q_dsig.empty() ? nullptr : sh.q_dsig.data();
  v.q_k = sh.q_k.empty() ? nullptr : sh.q_k.data();
  v.q_dk = sh.q_dk.empty() ? nullptr : sh.q_dk.data();
  v.q_kpow = sh.q_kpow.empty() ? nullptr : sh.q_kpow.data();
  v.q_cg = sh.q_cg.empty() ? nullptr : sh.q_cg.data();
  v.q_xk = sh.q_xk.empty() ? nullptr : sh.q_xk.data();
  v.q_sk = sh.q_sk.empty() ? nullptr : sh.q_sk.data();
  v.q_a = sh.q_a.empty() ? nullptr : sh.q_a.data();
  v.q_ad = sh.q_ad.empty() ? nullptr : sh.q_ad.data();
  return v;
}

inline phys::qcm::QcmConst s2_bound_qcm(const S2Case& c) noexcept {
  phys::qcm::QcmConst qc = c.qcm;
  qc.kx = c.qcm_kx.empty() ? nullptr : c.qcm_kx.data();
  qc.ky = c.qcm_ky.empty() ? nullptr : c.qcm_ky.data();
  qc.xpsc = c.qcm_xpsc.empty() ? nullptr : c.qcm_xpsc.data();
  qc.xpd = c.qcm_xpd.empty() ? nullptr : c.qcm_xpd.data();
  qc.ypd = c.qcm_ypd.empty() ? nullptr : c.qcm_ypd.data();
  qc.kxd = c.qcm_kxd.empty() ? nullptr : c.qcm_kxd.data();
  qc.kyd = c.qcm_kyd.empty() ? nullptr : c.qcm_kyd.data();
  qc.spcsig = c.spcsig.empty() ? nullptr : c.spcsig.data();
  qc.spcdir = c.spcdir.empty() ? nullptr : c.spcdir.data();
  qc.wsave = c.qcm_wsave.empty() ? nullptr : c.qcm_wsave.data();
  qc.wsavd = c.qcm_wsavd.empty() ? nullptr : c.qcm_wsavd.data();
  qc.kgrpgl = c.kgrpnt.empty() ? nullptr : c.kgrpnt.data();
  qc.g_depth.arr = c.qcm_depth_arr.empty() ? nullptr : c.qcm_depth_arr.data();
  qc.g_ux.arr = c.qcm_ux_arr.empty() ? nullptr : c.qcm_ux_arr.data();
  qc.g_uy.arr = c.qcm_uy_arr.empty() ? nullptr : c.qcm_uy_arr.data();
  qc.g_wlev.arr = c.qcm_wlev_arr.empty() ? nullptr : c.qcm_wlev_arr.data();
  return qc;
}

inline std::vector<phys::ObstacleDesc> s2_bound_obsts(const S2Case& c) {
  std::vector<phys::ObstacleDesc> out = c.obsts;
  for (size_t i = 0; i < out.size(); ++i) {
    out[i].xcrp = (i < c.obst_xcrp.size() && !c.obst_xcrp[i].empty()) ? c.obst_xcrp[i].data() : nullptr;
    out[i].ycrp = (i < c.obst_ycrp.size() && !c.obst_ycrp[i].empty()) ? c.obst_ycrp[i].data() : nullptr;
    out[i].trcf1d = (i < c.obst_trcf1d.size() && !c.obst_trcf1d[i].empty()) ? c.obst_trcf1d[i].data() : nullptr;
    out[i].trcf2d = (i < c.obst_trcf2d.size() && !c.obst_trcf2d[i].empty()) ? c.obst_trcf2d[i].data() : nullptr;
    if (i < c.obst_xcrp.size() && !c.obst_xcrp[i].empty()) {
      out[i].ncrpts = static_cast<int32_t>(c.obst_xcrp[i].size());
    }
  }
  return out;
}

inline void S2Case::rebind_views() noexcept {
  qcm = s2_bound_qcm(*this);
  qcm_init_in.bgridp = nullptr;
  qcm_init_in.ac2 = nullptr;
  qcm_init_in.dep2 = nullptr;
  qcm_init_in.spcsig = nullptr;
  qcm_init_in.spcdir = nullptr;
  for (size_t i = 0; i < obsts.size(); ++i) {
    obsts[i].xcrp = (i < obst_xcrp.size() && !obst_xcrp[i].empty()) ? obst_xcrp[i].data() : nullptr;
    obsts[i].ycrp = (i < obst_ycrp.size() && !obst_ycrp[i].empty()) ? obst_ycrp[i].data() : nullptr;
    obsts[i].trcf1d = (i < obst_trcf1d.size() && !obst_trcf1d[i].empty()) ? obst_trcf1d[i].data() : nullptr;
    obsts[i].trcf2d = (i < obst_trcf2d.size() && !obst_trcf2d[i].empty()) ? obst_trcf2d[i].data() : nullptr;
  }
  for (size_t i = 0; i < xnl_db.grid_specs.size(); ++i) {
    xnl_db.grid_specs[i].view = s2_bound_xnl_spec(xnl_db.grid_specs[i]);
  }
}

// Surfbeat post-Pass-1 outputs (SwanIEMmeanwav + ncalc + srfbeat + initig)
struct S2SurfbeatOut {
  bool computed = false;
  int32_t ntf = -1;
  int32_t nf = 0;
  int32_t nif = 0;
  int32_t nff = 0;
  int32_t msc_ig = 0;
  real frintf_ig = real(0.0f);
  real frinth_ig = real(0.0f);
  uint32_t ev = 0u;
  std::vector<real> freq;
  std::vector<real> e0;
  std::vector<real> ebig_bound;
  std::vector<real> ig_spcsig;
  std::vector<real> ig_sigpow;
  std::vector<real> ig_ac2;
  std::vector<real> ig_ebig;
};

// Mutable solve state + diagnostic stats returned by s2_solve_cpu / s2_solve_cuda.
struct S2SolveStats {
  int32_t iters_run = 0;
  bool converged = false;
  real final_accur = real(0.0f);
  int32_t final_nwet = 0;
  int32_t final_iaccur = 0;
  int32_t inocnv = 0;
  uint32_t setup_ev = 0u;
  int32_t setup_csetup = 1;
  int32_t setup_sor_iters = 0;
  double wall_ms = 0.0;
  double iter_wall_ms = 0.0;           // pure iteration-loop wall time (excludes setup, alloc, H2D/D2H, teardown)
  uint64_t counters[kS2NumCounters] = {};
  // ADR-0008 pre-sweep XNL hoisting stats & validation shadow comparator output
  uint64_t xnl_hoist_passes = 0;
  uint64_t xnl_hoist_points = 0;
  uint64_t xnl_inlevel_points = 0;
  uint64_t xnl_generation = 0;
  uint32_t xnl_crown_events = 0;       // dedicated XnlCrownEvent bitmask (separate from legacy XnlEvent!)
  uint64_t xnl_plan_device_bytes = 0;  // resident 2-Ring plan slab bytes on device
  XnlHoistShadowStats xnl_shadow{};
};

struct S2State {
  std::vector<real> ac2;
  std::vector<real> compda;
  std::vector<real> setpda;  // [23 * mcgrd] populated when lsetup > 0
  S2SurfbeatOut srfb;        // populated when lsrfb != 0 && srfb_ntf < 0
  S2SolveStats stats;
};

}  // namespace s2
}  // namespace swg
