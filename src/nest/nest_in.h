// Nest-side spectral boundary ingestion (lane m1b-m1pos-integrate, M1-POS+):
// Ports SWAN 41.51 CGBOUN -> SWBCPT -> BCFILE/RESPEC/CHGBAS -> SINTRP -> SNEXTI boundary injection
// directly from SwgNestBnd (in-memory or binary/ASCII) into a nest grid's AC2 and COMPDA(:,JHSIBC)
// without ASCII round-trip or disk I/O.
// Compiled with -ffp-contract=off in BOTH strict and prod profiles for bitwise parity with serial SWAN 41.51.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "nest/nest_bnd.h"

namespace swg {
namespace nest {

// Nest computational grid geometry & spectral parameters needed by CGBOUN/SWBCPT/RESPEC/SINTRP.
struct NestInGrid {
  int32_t mxc = 0, myc = 0, mcgrd = 0;
  int32_t mdc = 0, msc = 0;
  int32_t kspher = 0;
  int32_t fulcir = 1;
  int32_t jhsibc = 1;  // 1-based COMPDA column index for HSIBC
  float pi = 0.f, rho = 0.f, grav = 0.f, ddir = 0.f, frintf = 0.f, dnorth = 0.f;
  float xoffs = 0.f, yoffs = 0.f;
  float pwtail1 = 4.f;  // PWTAIL(1)
  const int32_t* kgrpnt = nullptr;  // [mxc * myc] Fortran column-major KGRPNT(IX,IY)
  const float* xcgrid = nullptr;    // [mxc * myc] Fortran column-major XCGRID(IX,IY)
  const float* ycgrid = nullptr;    // [mxc * myc] Fortran column-major YCGRID(IX,IY)
  const float* spcsig = nullptr;    // [msc]
  const float* spcdir = nullptr;    // [mdc * 6] Fortran column-major SPCDIR(ID, 1..6)
};

// SWAN 41.51 swanpre1.ftn:5580-5715 CGBOUN: extract ordered boundary (IX,IY) pairs KGRBND(2*NGRBND)
// from a regular 2D grid's KGRPNT(MXC,MYC) (assumes post-ERRCHK grid with no 1D stubs remaining).
void cgboun_kgrbnd(int32_t mxc, int32_t myc, int32_t mcgrd, const int32_t* kgrpnt, std::vector<int32_t>* kgrbnd);

// SWAN 41.51 swanpre2.ftn:5620-5851 SWBCPT + swanser.ftn:279-298 REFIXY:
// Build BGRIDP(6*NBGRPT) mapping nest boundary grid points onto NestBnd::xy locations.
// closed=true matches BOUNDNEST1 ... CLOSED (default in SWAN; DONALL=.FALSE.).
std::string swbcpt_bgridp(const NestInGrid& g, const NestBnd& bnd, bool closed, std::vector<int32_t>* bgridp);

// SWAN 41.51 swanser.ftn:5151-5385 CHGBAS: piecewise-constant basis change (periodic if period > 0).
std::string chgbas(const float* x1, const float* x2, float period, const float* y1, float* y2, int32_t n1, int32_t n2);

// SWAN 41.51 swanmain.ftn:8076-8239, 8692-8774 RBFILE/RESPEC + swanpre2.ftn:4185-4325 BCFILE:
// Transform NestBnd into per-location action spectra BSPECS[n_loc][msc * mdc] (DirFast: id fastest).
std::string respec_nest(const NestInGrid& g, const NestBnd& bnd, std::vector<float>* bspecs);

// SWAN 41.51 swanser.ftn:4409-4623 SINTRP: peak-preserving spectral interpolation between fl1 & fl2.
void sintrp(float w1, float w2, const float* fl1, const float* fl2, float* fl, const float* spcdir, const float* spcsig,
            int32_t mdc, int32_t msc, float ddir, float frintf, int32_t fulcir);

// SWAN 41.51 swanmain.ftn:7202-7229 SNEXTI: apply NestBnd onto nest AC2 [mcgrd][msc][mdc] and
// COMPDA(:, JHSIBC) (if compda != nullptr). If bgridp_opt != nullptr and nbgrpt_opt > 0, uses that
// BGRIDP directly; otherwise computes BGRIDP via cgboun_kgrbnd + swbcpt_bgridp(closed).
// Returns "" on success and sets *n_written to number of active boundary points written.
std::string apply_nest_bnd(const NestInGrid& g, const NestBnd& bnd, bool closed, const int32_t* bgridp_opt, int32_t nbgrpt_opt,
                           float* ac2, float* compda, int32_t* n_written = nullptr);

}  // namespace nest
}  // namespace swg
