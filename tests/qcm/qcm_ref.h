// C++ declarations for tests/qcm/qcm_ref_bridge.f90 — the verbatim compiled SWAN 41.51 oracle reference
// bridge (lane stage2-qcm-gen4, M-S2D). Every routine below calls the unmodified object code from
// oracle/build/serial/*.o (pinned serial executable sha256 bbd804459840...).
#pragma once
#include <cstdint>

namespace swg_qcm_ref {

// SWAN 41.51 swmod1.ftn:1784-1788 fixed module array dimensions
static constexpr int32_t kSwanMdisp = 8;
static constexpr int32_t kSwanMgenr = 1;
static constexpr int32_t kSwanMreds = 4;
static constexpr int32_t kSwanMicmax = 13;

// 0-based indices into ip[64] for qcmref_set_case (Fortran 1-based index - 1)
enum IpIdx : int32_t {
  kIpMdc = 0,
  kIpMsc = 1,
  kIpMxc = 2,
  kIpMyc = 3,
  kIpMcgrd = 4,
  kIpPropsl = 5,
  kIpOptg = 6,
  kIpIgen = 7,
  kIpIqcm = 8,
  kIpIsurf = 9,
  kIpIfrsrf = 10,
  kIpIcur = 11,
  kIpTestfl = 12,
  kIpNptst = 13,
  kIpIptst = 14,
  kIpMkxc = 15,
  kIpMkyc = 16,
  kIpNcoz = 17,
  kIpMxd = 18,
  kIpMyd = 19,
  kIpLensav = 20,
  kIpLensvd = 21,
  kIpLenwft = 22,
  kIpLenwfd = 23,
  kIpMxcgl = 24,
  kIpMycgl = 25,
  kIpMcgrdgl = 26,
  kIpVarwlv = 27,
  kIpFulcir = 28,
  kIpNbgrpt = 29,
  kIpKcgrd0 = 30,  // 30..34 -> KCGRD(1:5)
  kIpIxcgrd1 = 35,
  kIpIycgrd1 = 36,
};

// 0-based indices into rp[64] for qcmref_set_case (Fortran 1-based index - 1)
enum RpIdx : int32_t {
  kRpGrav = 0,
  kRpDepmin = 1,
  kRpFrintf = 2,
  kRpDdir = 3,
  kRpPi = 4,
  kRpPi2 = 5,
  kRpWlev = 6,
  kRpCosvc = 7,
  kRpSinvc = 8,
  kRpPnums18 = 9,
  kRpXpc = 10,
  kRpYpc = 11,
  kRpCospc = 12,
  kRpSinpc = 13,
  kRpDx = 14,
  kRpDy = 15,
  kRpPsurf1 = 16,
  kRpPnums2 = 17,
  kRpPscat0 = 18,  // 18..24 -> PSCAT(1:7)
};

}  // namespace swg_qcm_ref

extern "C" {

void qcmref_init();
int32_t qcmref_leverr();
void qcmref_set_case(const int32_t ip[64], const float rp[64]);
void qcmref_set_axes(const float* kx, const float* ky, const float* xpsc, const float* xpd, const float* ypd,
                     const float* kxd, const float* kyd);
void qcmref_set_grid(const float* xcg, const float* ycg);
void qcmref_set_spcsig(const float* spcsig);
void qcmref_set_ingrid(int32_t igrid, int32_t igt, int32_t mxg, int32_t myg, const float gp[7], const float* arr);
void qcmref_set_global(const int32_t* kg, const float* d0, const float* d1);
void qcmref_get_disbk1(float* d1);

void qcmref_cfft2i(int32_t l, int32_t m, double* wsave, int32_t lensav, int32_t* ier);
void qcmref_cfft2(int32_t dir, int32_t ldim, int32_t l, int32_t m, double* c, double* wsave, int32_t lensav,
                  double* work, int32_t lenwrk, int32_t* ier);
void qcmref_tukeywin(double* a, int32_t n);
float qcmref_svalqi(float x, float y, int32_t igrid, int32_t zero);

void qcmref_swqcdft(float* sigft, float* cgft, const float* dep2, const float* kwave, const float* cgo, double* cft,
                    double* rft, double* sft, double* wft, double* wsave);
void qcmref_swqcuft(float* uxft, float* uyft, const float* dep2, const float* ux2, const float* uy2, double* cft,
                    double* rft, double* sft, double* wft, double* wsave);
void qcmref_swqcwig(float* w, float* dwdx, float* dwdy, const float* ac2, const float* dep2, const float rdx[2],
                    const float rdy[2], const float* spcdir, const float* spcsig);
void qcmref_swqcscat(float* memqcm, const float* w, const float* dwdx, const float* dwdy, const float* sigft,
                     const float* cgft, const float* uxft, const float* uyft, const float* dep2, const float* kwave,
                     const float* cgo, const float* spcdir, const float* spcsig);
void qcmref_swqcsurf(float* memqcb, const float* ac2, const float* dep2, double* cfd, double* wfd, double* wsavd,
                     const float* kwave, const float* cgo, const float* spcdir, const float* spcsig);
void qcmref_filqcm(float* imatra, const int32_t* idcmin, const int32_t* idcmax, int32_t isstop, const float* memqcm,
                   const float* memqcb, float* plqcs, float* plwbrk, float* redc0, float* dissc0);
void qcmref_qcsource(float* imatra, float* imatda, int32_t iter, const float* ac2, const float* dep2, const float* ux2,
                     const float* uy2, int32_t swpdir, int32_t ix, int32_t iy, const float rdx[2], const float rdy[2],
                     const float* kwave, const float* cgo, float* sigft, float* cgft, float* uxft, float* uyft,
                     float* memqcm, float* memqcb, float* plqcs, float* plwbrk, float* dissc0, float* dissc1,
                     float* genc0, float* genc1, float* redc0, float* redc1, const float* spcsig, const float* spcdir,
                     const int32_t* idcmin, const int32_t* idcmax, int32_t isstop, const float sc[6], double* cft,
                     double* rft, double* sft, double* wft, double* wsave, double* cfd, double* wfd, double* wsavd);

void qcmref_swqcinit(const int32_t* bgridp, const float* dep2, const float* ac2, const float* spcsig,
                     const float* spcdir);
void qcmref_get_init(int32_t io[10], float ro[1]);
void qcmref_get_axes(float* kx, float* ky, float* xpsc, float* xpd, float* ypd, float* kxd, float* kyd);

}  // extern "C"
