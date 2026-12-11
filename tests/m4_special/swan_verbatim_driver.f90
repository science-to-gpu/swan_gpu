! Verbatim SWAN 41.51 Fortran oracle driver for lane/m4-special-phys-pack.
!
! ZERO physics equations are re-transcribed here: this thin driver ONLY prepares
! deterministic input arrays and invokes the EXACT precompiled pristine SWAN 41.51
! object files (from oracle/build/serial/*.o, pinned sha256 bbd80445...):
!   DIFPAR, SPROXY, SPROSD, TCROSS, SwanCrossObstacle, SWOBST, SWTRCF, REFLECT,
!   STRSXY, SVEG, KSCIP1, KSCIP2 (calling NG), SMUD, SICE, SETUPP (calling SETUP2D).
!
! Output: 158 little-endian IEEE-754 float32 values written to <out_bin_path>,
! compared at STRICT 0 BIT DIFFS (0 ULP) against both CPU and CUDA C++17 ports.
program swan_verbatim_driver
  use OCPCOMM4
  use SWCOMM1
  use SWCOMM2
  use SWCOMM3
  use SWCOMM4
  use M_DIFFR
  use M_OBSTA
  use M_GENARR, only: G_AC2 => AC2, G_SPCSIG => SPCSIG, LAYH, VEGDIL, VEGDRL, VEGNSL
  use M_PARALL
  use SwanIEM, only: ntf
  implicit none

  logical, external :: TCROSS, SwanCrossObstacle

  integer, parameter :: N_MDC = 12, N_MSC = 8, N_MSC_R19 = 31
  integer, parameter :: N_MXC = 7, N_MYC = 6
  integer, parameter :: N_MCGRD = N_MXC * N_MYC + 1
  integer, parameter :: N_MSTPDA = 23
  integer, parameter :: MAX_OUT = 256

  real :: out_vec(MAX_OUT)
  integer :: nout
  character(len=512) :: out_path
  integer :: u_out, u_null, ios

  ! Spectral grid
  real :: spcsig_l(N_MSC), spcdir_l(N_MDC, 6)
  real :: ecos_l(N_MDC), esin_l(N_MDC), coscos_l(N_MDC), sincos_l(N_MDC), sinsin_l(N_MDC)
  real :: f_low, f_high, ratio, th, c_th, s_th, f_w, d_w
  real :: ac2_sample(N_MDC, N_MSC)

  ! 7 x 6 spatial grid & fields
  integer :: kgrpnt_l(N_MXC, N_MYC), xytst_l(2)
  integer :: cross_obs(2, N_MCGRD)
  real :: cross_dif(2, N_MCGRD)
  real :: xcgrid_l(N_MXC, N_MYC), ycgrid_l(N_MXC, N_MYC)
  real :: xc_sph(N_MXC, N_MYC), yc_sph(N_MXC, N_MYC)
  real :: dep2_l(N_MCGRD), dep1_l(N_MCGRD), ux2_l(N_MCGRD), uy2_l(N_MCGRD)
  real :: ac2_all(N_MDC, N_MSC, N_MCGRD), ac1_all(N_MDC, N_MSC, N_MCGRD)
  real :: dp_saved(N_MCGRD), dpx_saved(N_MCGRD), dpy_saved(N_MCGRD)

  ! SPROXY / SPROSD buffers
  real :: cax_l(N_MDC, N_MSC, MICMAX), cay_l(N_MDC, N_MSC, MICMAX)
  real :: cas_l(N_MDC, N_MSC, MICMAX), cad_l(N_MDC, N_MSC, MICMAX)
  real :: cgo_l(N_MSC, MICMAX), kwave_l(N_MSC, MICMAX)
  real :: rdx_l(MICMAX), rdy_l(MICMAX)

  ! Obstacles buffers
  logical :: on_obst, h1, h2, h3, h4, u1, u2
  real :: xv(2), yv(2), xobs(2), yobs(2)
  real, target, save :: ox_geom(2), oy_geom(2), ox_refl(2), oy_refl(2), tr1d_l(N_MSC)
  integer :: link_l(2), idcmin_l(N_MSC), idcmax_l(N_MSC)
  real :: wlev2_l(N_MCGRD), chs_l(N_MCGRD), hss2_l(N_MCGRD), tss2_l(N_MCGRD), dss2_l(N_MCGRD)
  real :: obredf_l(N_MDC, N_MSC, 2), reflso_l(N_MDC, N_MSC)
  real :: imatra_l(N_MDC, N_MSC), imatda_l(N_MDC, N_MSC)
  real :: trac0_l(N_MDC, N_MSC, MTRNP), trac1_l(N_MDC, N_MSC, MTRNP)
  logical :: anybin_l(N_MDC, N_MSC), refltst_l
  real :: geom_flags, ref0_v

  ! Vegetation / Mud / Ice buffers
  real :: dissc1_l(N_MDC, N_MSC, MDISP), pl_dummy(N_MDC, N_MSC, 1)
  real :: npla2_l(N_MCGRD)
  real :: k_tmp(N_MSC), cg_tmp(N_MSC), n_tmp(N_MSC), nd_tmp(N_MSC)
  real :: kmud_l(N_MSC, MICMAX), cgmud_l(N_MSC, MICMAX), dmw_l(N_MSC, MICMAX)
  real :: sig1(1), k1(1), cg1(1), n1(1), nd1(1), dmw1(1)
  real :: spcsig_r19(N_MSC_R19), cgo_r19(N_MSC_R19, MICMAX)
  real :: imatda_r19(N_MDC, N_MSC_R19), dissc1_r19(N_MDC, N_MSC_R19, MDISP), pl_r19(N_MDC, N_MSC_R19, 1)
  integer :: idcmin_r19(N_MSC_R19), idcmax_r19(N_MSC_R19)
  real :: f_low_r19, f_high_r19, ratio_r19

  ! Setup buffers
  real :: dep2_s1(N_MCGRD), depsav_s1(N_MCGRD), setup2_s1(N_MCGRD), setpda_s1(N_MCGRD, N_MSTPDA)
  real :: dep2_s2(N_MCGRD), depsav_s2(N_MCGRD), setup2_s2(N_MCGRD), setpda_s2(N_MCGRD, N_MSTPDA)

  integer :: ix, iy, is, id, ind, p0, p_shad, p_open, k_obs, k_east
  real :: shadow, grad_mod, scale_v

  if (command_argument_count() < 1) then
    write(0, '(A)') 'Usage: swan_verbatim_driver <out_bin_path>'
    stop 2
  end if
  call get_command_argument(1, out_path)

  ! Silence SWAN diagnostic I/O (SWTRCF ITRAS=2 writes to PRINTF)
  u_null = 91
  open(unit=u_null, file='/dev/null', status='old', action='write', iostat=ios)
  if (ios /= 0) then
    write(0, '(A)') 'ERROR: cannot open /dev/null'
    stop 2
  end if

  ! Initialize SWAN global module state (SWCOMM1..4, OCPCOMM4, M_PARALL, SwanIEM)
  LTRACE = .false.
  TESTFL = .false.
  ITEST = 0
  ITRACE = 0
  LEVERR = 0
  MAXERR = 4
  PRINTF = u_null
  PRTEST = u_null
  SCREEN = u_null
  NPTST = 0
  IPTST = 1
  ntf = 0

  MDC = N_MDC
  MSC = N_MSC
  MXC = N_MXC
  MYC = N_MYC
  MCGRD = N_MCGRD
  ICMAX = 5

  LMXF = .true.
  LMXL = .true.
  LMYF = .true.
  LMYL = .true.
  MXF = 1
  MXL = N_MXC
  MYF = 1
  MYL = N_MYC

  PI = 4.0 * atan(1.0)
  PI2 = 2.0 * PI
  GRAV = 9.81
  RHO = 1025.0
  DEPMIN = 0.05
  DEGRAD = PI / 180.0
  REARTH = 6366197.7
  LENDEG = REARTH * DEGRAD
  XOFFS = 0.0
  YOFFS = 51.0
  WLEV = 0.0
  FULCIR = .true.
  LSRFB = .false.
  NSTATC = 0
  DYNDEP = .false.
  RDTIM = 0.0d0
  OPTG = 1
  KSPHER = 0
  DX = 50.0
  DY = 50.0
  COSPC = 0.8660254
  SINPC = 0.5
  PWTAIL = 0.0
  PWTAIL(1) = 4.0
  PNUMS = 0.0

  ! Logarithmic spectral grid matching C++ make_spec_grid
  DDIR = PI2 / real(N_MDC)
  f_low = 0.08
  f_high = 0.50
  ratio = (f_high / f_low) ** (1.0 / real(N_MSC - 1))
  FRINTH = ratio
  FRINTF = log(ratio)

  do is = 1, N_MSC
    spcsig_l(is) = PI2 * f_low * (ratio ** real(is - 1))
  end do
  do id = 1, N_MDC
    th = (real(id - 1) + 0.5) * DDIR
    c_th = cos(th)
    s_th = sin(th)
    spcdir_l(id, 1) = th
    spcdir_l(id, 2) = c_th
    spcdir_l(id, 3) = s_th
    spcdir_l(id, 4) = c_th * c_th
    spcdir_l(id, 5) = s_th * c_th
    spcdir_l(id, 6) = s_th * s_th
    ecos_l(id) = c_th
    esin_l(id) = s_th
    coscos_l(id) = c_th * c_th
    sincos_l(id) = s_th * c_th
    sinsin_l(id) = s_th * s_th
  end do

  do is = 1, N_MSC
    f_w = 0.05 / (1.0 + real((is - 3) * (is - 3)))
    do id = 1, N_MDC
      d_w = 0.5 + 0.35 * cos(spcdir_l(id, 1) - 0.35) + 0.15 * sin(2.0 * spcdir_l(id, 1) - 0.4)
      if (d_w > 0.0) then
        ac2_sample(id, is) = f_w * d_w
      else
        ac2_sample(id, is) = f_w * 0.01
      end if
    end do
  end do

  ! Build 7 x 6 spatial grid matching C++ test_special_phys.cpp
  kgrpnt_l = 1
  dep2_l = 0.0
  ux2_l = 0.0
  uy2_l = 0.0
  ac2_all = 0.0
  ac1_all = 0.0
  cross_dif = 0.0
  cross_obs = 0
  xytst_l = 1

  do iy = 1, N_MYC
    do ix = 1, N_MXC
      xcgrid_l(ix, iy) = real(ix - 1) * DX
      ycgrid_l(ix, iy) = real(iy - 1) * DY
      xc_sph(ix, iy) = 0.001 * real(ix - 1)
      yc_sph(ix, iy) = 0.001 * real(iy - 1)
      ind = (iy - 1) * N_MXC + (ix - 1) + 2
      if (ix == 7 .and. iy == 1) then
        kgrpnt_l(ix, iy) = 1
      else
        kgrpnt_l(ix, iy) = ind
        dep2_l(ind) = 10.0 - 0.8 * real(ix - 1) + 0.25 * real(iy - 1)
        ux2_l(ind) = 0.25 + 0.04 * real(ix - 1) - 0.02 * real(iy - 1)
        uy2_l(ind) = -0.15 + 0.03 * real(ix - 1) + 0.05 * real(iy - 1)
        if (ix >= 4 .and. iy <= 3) then
          shadow = 0.15
        else
          shadow = 1.0
        end if
        grad_mod = 1.0 + 0.12 * real(ix - 1) - 0.06 * real(iy - 1)
        scale_v = shadow * grad_mod
        ac2_all(:, :, ind) = scale_v * ac2_sample(:, :)
      end if
    end do
  end do
  dep1_l = dep2_l

  do iy = 1, 3
    ind = kgrpnt_l(4, iy)
    cross_dif(1, ind) = 1.0
  end do

  p0 = kgrpnt_l(4, 3)      ! 0-based (ix=3, iy=2): breakwater tip
  p_shad = kgrpnt_l(5, 2)  ! 0-based (ix=4, iy=1): deep shadow
  p_open = kgrpnt_l(3, 5)  ! 0-based (ix=2, iy=4): open water
  k_obs = kgrpnt_l(4, 2)   ! 0-based (ix=3, iy=1)
  k_east = kgrpnt_l(7, 3)  ! 0-based (ix=6, iy=2)

  nout = 0

  ! ==========================================================================
  ! 1. DIFFRACTION: verbatim DIFPAR, SPROXY, SPROSD
  ! ==========================================================================
  allocate(DIFPARAM(N_MCGRD), DIFPARDX(N_MCGRD), DIFPARDY(N_MCGRD))
  DIFPARAM = 1.0
  DIFPARDX = 0.0
  DIFPARDY = 0.0

  IDIFFR = 1
  PDIFFR = 0.0
  PDIFFR(1) = 0.2
  PDIFFR(2) = 3.0
  PDIFFR(3) = 1.0
  NUMOBS = 1
  OPTG = 1
  KSPHER = 0
  call DIFPAR(ac2_all, spcsig_l, kgrpnt_l, dep2_l, cross_dif, xcgrid_l, ycgrid_l, xytst_l)
  dp_saved = DIFPARAM
  dpx_saved = DIFPARDX
  dpy_saved = DIFPARDY

  call push(DIFPARAM(p0))      ! 0: dif.grid.dp_p0
  call push(DIFPARDX(p0))      ! 1: dif.grid.dpx_p0
  call push(DIFPARDY(p0))      ! 2: dif.grid.dpy_p0
  call push(DIFPARAM(p_shad))  ! 3: dif.grid.dp_shadow
  call push(DIFPARDX(p_shad))  ! 4: dif.grid.dpx_shadow
  call push(DIFPARDY(p_shad))  ! 5: dif.grid.dpy_shadow
  call push(DIFPARAM(p_open))  ! 6: dif.grid.dp_open

  ! Curvilinear spherical DIFPAR (OPTG=3, KSPHER=1)
  OPTG = 3
  KSPHER = 1
  call DIFPAR(ac2_all, spcsig_l, kgrpnt_l, dep2_l, cross_dif, xc_sph, yc_sph, xytst_l)
  call push(DIFPARAM(p0))      ! 7: dif.curv_sph.dp
  call push(DIFPARDX(p_shad))  ! 8: dif.curv_sph.dpx (non-obstacle point!)
  call push(DIFPARDY(p_shad))  ! 9: dif.curv_sph.dpy

  ! Restore Cartesian DIFPARAM/DX/DY for SPROXY & SPROSD
  OPTG = 1
  KSPHER = 0
  DIFPARAM = dp_saved
  DIFPARDX = dpx_saved
  DIFPARDY = dpy_saved

  ! Verbatim SPROXY (IDIFFR=1, PDIFFR(3)=1.0, ICUR=0)
  ICMAX = 5
  KCGRD = 1
  IXCGRD = 1
  IYCGRD = 1
  KCGRD(1) = kgrpnt_l(4, 3)
  KCGRD(2) = kgrpnt_l(3, 3)
  KCGRD(3) = kgrpnt_l(4, 2)
  KCGRD(4) = kgrpnt_l(4, 4)
  KCGRD(5) = kgrpnt_l(5, 3)
  IXCGRD(1) = 4; IYCGRD(1) = 3
  IXCGRD(2) = 3; IYCGRD(2) = 3
  IXCGRD(3) = 4; IYCGRD(3) = 2
  IXCGRD(4) = 4; IYCGRD(4) = 4
  IXCGRD(5) = 5; IYCGRD(5) = 3

  cgo_l = 0.0
  kwave_l = 0.0
  do ind = 1, 5
    call KSCIP1(N_MSC, spcsig_l, dep2_l(KCGRD(ind)), kwave_l(:, ind), cgo_l(:, ind), n_tmp, nd_tmp)
  end do

  cax_l = 0.0
  cay_l = 0.0
  ICUR = 0
  IDIFFR = 1
  PDIFFR(3) = 1.0
  call SPROXY(cax_l, cay_l, cgo_l, ecos_l, esin_l, ux2_l, uy2_l, 1)
  call push(cax_l(2, 3, 1))    ! 10: dif.sproxy.cax
  call push(cay_l(2, 3, 1))    ! 11: dif.sproxy.cay

  ! Verbatim SPROSD (ICUR=0 then ICUR=1, IDIFFR=1, PNUMS(32)=0 -> @h/@x)
  rdx_l = 0.0
  rdy_l = 0.0
  rdx_l(1) = 1.0 / DX
  rdy_l(2) = 1.0 / DY
  IREFR = 1
  ITFRE = 1
  IQCM = 0
  PNUMS = 0.0

  ICUR = 0
  cas_l = 0.0
  cad_l = 0.0
  call SPROSD(spcsig_l, kwave_l, cas_l, cad_l, cgo_l, dep2_l, dep1_l, ecos_l, esin_l, &
              ux2_l, uy2_l, coscos_l, sinsin_l, sincos_l, rdx_l, rdy_l, cax_l, cay_l, &
              xcgrid_l, ycgrid_l, 1, N_MDC)
  call push(cad_l(2, 3, 1))    ! 12: dif.sprosd.cad_nc

  ICUR = 1
  cas_l = 0.0
  cad_l = 0.0
  call SPROSD(spcsig_l, kwave_l, cas_l, cad_l, cgo_l, dep2_l, dep1_l, ecos_l, esin_l, &
              ux2_l, uy2_l, coscos_l, sinsin_l, sincos_l, rdx_l, rdy_l, cax_l, cay_l, &
              xcgrid_l, ycgrid_l, 1, N_MDC)
  call push(cas_l(2, 3, 1))    ! 13: dif.sprosd.cas_cur
  call push(cad_l(2, 3, 1))    ! 14: dif.sprosd.cad_cur

  ! ==========================================================================
  ! 2. OBSTACLES: verbatim TCROSS, SwanCrossObstacle, SWOBST, SWTRCF, REFLECT, STRSXY
  ! ==========================================================================
  on_obst = .false.
  h1 = TCROSS(0.0, 100.0, 50.0, 50.0, 25.0, 25.0, 0.0, 80.0, on_obst)
  h1 = h1 .and. (.not. on_obst)
  on_obst = .false.
  h2 = TCROSS(50.0, 50.0, 20.0, 80.0, 0.0, 100.0, 40.0, 60.0, on_obst)
  h2 = h2 .and. (.not. on_obst)
  on_obst = .false.
  h3 = TCROSS(50.0, 100.0, 50.0, 50.0, 25.0, 25.0, 0.0, 80.0, on_obst)
  h3 = h3 .and. on_obst
  on_obst = .false.
  h4 = .not. TCROSS(0.0, 100.0, 0.0, 100.0, 10.0, 10.0, 20.0, 20.0, on_obst)

  xv = (/ 0.0, 10.0 /); yv = (/ 0.0, 10.0 /)
  xobs = (/ 0.0, 10.0 /); yobs = (/ 10.0, 0.0 /)
  u1 = SwanCrossObstacle(xv, yv, xobs, yobs)
  xv = (/ 0.0, 10.0 /); yv = (/ 0.0, 0.0 /)
  xobs = (/ 0.0, 10.0 /); yobs = (/ 5.0, 5.0 /)
  u2 = .not. SwanCrossObstacle(xv, yv, xobs, yobs)

  ! Verbatim SWOBST on 7 x 6 grid
  ox_geom = (/ 125.0, 125.0 /)
  oy_geom = (/ -10.0, 125.0 /)
  nullify(FOBSTAC%NEXTOBST, FOBSTAC%TRCF1D, FOBSTAC%TRCF2D, FOBSTAC%IGFRQD)
  FOBSTAC%TRTYPE = 0
  FOBSTAC%TRCOEF = (/ 0.65, 0.0, 0.0 /)
  FOBSTAC%RFTYP1 = 0; FOBSTAC%RFTYP2 = 0; FOBSTAC%RFTYP3 = 0
  FOBSTAC%RFCOEF = 0.0
  FOBSTAC%FBTYP1 = 0; FOBSTAC%FBTYP2 = 0
  FOBSTAC%FBCOEF = 0.0
  FOBSTAC%IGTYP = 0
  FOBSTAC%IGCOEF = 0.0
  FOBSTAC%NCRPTS = 2
  FOBSTAC%XCRP => ox_geom
  FOBSTAC%YCRP => oy_geom
  NUMOBS = 1
  OPTG = 1
  cross_obs = 0
  call SWOBST(xcgrid_l, ycgrid_l, kgrpnt_l, cross_obs)

  geom_flags = 0.0
  if (h1) geom_flags = geom_flags + 1.0
  if (h2) geom_flags = geom_flags + 2.0
  if (h3) geom_flags = geom_flags + 4.0
  if (h4) geom_flags = geom_flags + 8.0
  if (u1) geom_flags = geom_flags + 16.0
  if (u2) geom_flags = geom_flags + 32.0
  if (cross_obs(1, k_obs) == 1 .and. cross_obs(2, k_obs) == 0) geom_flags = geom_flags + 64.0
  call push(geom_flags)        ! 15: obs.geom.flags

  ! Set up SWTRCF call context: link from (ix=3, iy=2) -> (ix=2, iy=2) across x=75..50?
  ! Use exact coordinates matching REFLECT test: (X1,Y1)=(10,50), (X2,Y2)=(50,50), obstacle (50,0)-(50,100)
  ! Place those coordinates at grid points (1,2) and (2,2) in a dedicated local copy for SWTRCF.
  xcgrid_l(1, 2) = 10.0; ycgrid_l(1, 2) = 50.0
  xcgrid_l(2, 2) = 50.0; ycgrid_l(2, 2) = 50.0
  ox_refl = (/ 50.0, 50.0 /)
  oy_refl = (/ 0.0, 100.0 /)
  FOBSTAC%XCRP => ox_refl
  FOBSTAC%YCRP => oy_refl

  KCGRD(1) = kgrpnt_l(1, 2); IXCGRD(1) = 1; IYCGRD(1) = 2
  KCGRD(2) = kgrpnt_l(2, 2); IXCGRD(2) = 2; IYCGRD(2) = 2
  KCGRD(3) = kgrpnt_l(1, 1); IXCGRD(3) = 1; IYCGRD(3) = 1
  ac2_all(:, :, KCGRD(1)) = ac2_sample(:, :)
  ac2_all(:, :, KCGRD(2)) = ac2_sample(:, :)
  anybin_l = .true.
  cax_l = 4.2
  cay_l = 1.3
  rdx_l = 0.0; rdx_l(1) = 0.02
  rdy_l = 0.0; rdy_l(1) = 0.01
  hss2_l = 0.0; tss2_l = 0.0; dss2_l = 0.0
  link_l = (/ 1, 0 /)

  ! 2a. SWTRCF: Freeboard + Constant + Reflection (tests BOTH FBT and FBR!)
  dep2_l(KCGRD(1)) = 8.0
  dep2_l(KCGRD(2)) = 7.5
  wlev2_l = 0.0
  wlev2_l(KCGRD(1)) = 0.1
  WLEV = 0.05
  chs_l = 0.0
  chs_l(KCGRD(2)) = 1.4
  FOBSTAC%TRTYPE = 0
  FOBSTAC%TRCOEF = (/ 0.65, 0.0, 0.0 /)
  FOBSTAC%FBTYP1 = 1; FOBSTAC%FBTYP2 = 0
  FOBSTAC%FBCOEF = (/ 0.5, 1.2, 0.8 /)
  FOBSTAC%RFTYP1 = 1; FOBSTAC%RFTYP2 = 0; FOBSTAC%RFTYP3 = 0
  FOBSTAC%RFCOEF = (/ 0.45, 0.0, 0.0, 0.0, 0.0, 0.0 /)
  obredf_l = 1.0
  reflso_l = 0.0
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(1, 1, 1)) ! 16: obs.tr.const
  call push(reflso_l(6, 3))    ! 17: obs.fb.refl

  ! 2b. SWTRCF: LQUAY (DEP2(upwind)=3.0 < DEP2(local)=8.0 -> FBT=99999 -> Kt^2=1.0, FBR=0)
  dep2_l(KCGRD(2)) = 3.0
  wlev2_l(KCGRD(1)) = 0.0
  WLEV = 0.0
  FOBSTAC%FBTYP2 = 1
  FOBSTAC%RFTYP1 = 0
  obredf_l = 0.0
  reflso_l = 0.0
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(1, 1, 1)) ! 18: obs.tr.quay

  ! 2c. SWTRCF: Goda & Seelig (ITRAS=1)
  chs_l(KCGRD(2)) = 1.5
  FOBSTAC%FBTYP1 = 0; FOBSTAC%FBTYP2 = 0; FOBSTAC%RFTYP1 = 0
  FOBSTAC%TRTYPE = 1
  FOBSTAC%TRCOEF = (/ 0.8, 2.6, 0.15 /)
  obredf_l = 0.0
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(1, 1, 1)) ! 19: obs.tr.goda

  ! 2d. SWTRCF: d'Angremond & Van der Meer (ITRAS=2) across all 4 BVH regimes (0, 5, 10, 15)
  ! BVH=0 uses submerged crest HGT=-0.6 (FVH=-0.4 -> OBHKT=0.16); BVH=5,10,15 use HGT=0.05, SLOPE=25.0 (all unclamped!)
  FOBSTAC%TRTYPE = 2
  FOBSTAC%TRCOEF = (/ -0.6, 25.0, 0.0 /)
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(1, 1, 1)) ! 20: obs.tr.dang0

  FOBSTAC%TRCOEF = (/ 0.05, 25.0, 7.5 /)
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(1, 1, 1)) ! 21: obs.tr.dang5

  FOBSTAC%TRCOEF(3) = 15.0
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(1, 1, 1)) ! 22: obs.tr.dang10

  FOBSTAC%TRCOEF(3) = 22.5
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(1, 1, 1)) ! 23: obs.tr.dang15

  ! 2e. SWTRCF: 1D frequency-dependent (ITRAS=11)
  tr1d_l = 0.5
  tr1d_l(4) = 0.8
  FOBSTAC%TRTYPE = 11
  FOBSTAC%TRCF1D => tr1d_l
  call SWTRCF(dep2_l, wlev2_l, chs_l, link_l, obredf_l, ac2_all, reflso_l, kgrpnt_l, &
              xcgrid_l, ycgrid_l, cax_l, cay_l, rdx_l, rdy_l, anybin_l, spcsig_l, spcdir_l, &
              cgo_l, kwave_l, hss2_l, tss2_l, dss2_l)
  call push(obredf_l(3, 4, 1)) ! 24: obs.tr.1d

  ! 2f. Verbatim REFLECT: specular, diffuse (POWN=2), and freq-dependent (LRFRD=1)
  ! SWTRCF passes REFLCOEF = (FBR * RFCOEF(1))**2 (action-density reflection coeff, swanser.ftn:3317-3318).
  obredf_l = 0.25
  reflso_l = 0.0
  refltst_l = .true.
  ref0_v = 0.45 * 0.45
  call REFLECT(ac2_all, reflso_l, 10.0, 50.0, 50.0, 50.0, 50.0, 0.0, 50.0, 100.0, &
               cax_l, cay_l, rdx_l, rdy_l, 1, ref0_v, 0, 0.0, anybin_l, 0, spcsig_l, spcdir_l, &
               0.0, 0.0, 0.0, 0.0, obredf_l, refltst_l)
  call push(reflso_l(6, 3))    ! 25: obs.refl.spec

  reflso_l = 0.0
  refltst_l = .true.
  ref0_v = 0.45 * 0.45
  call REFLECT(ac2_all, reflso_l, 10.0, 50.0, 50.0, 50.0, 50.0, 0.0, 50.0, 100.0, &
               cax_l, cay_l, rdx_l, rdy_l, 1, ref0_v, 1, 2.0, anybin_l, 0, spcsig_l, spcdir_l, &
               0.0, 0.0, 0.0, 0.0, obredf_l, refltst_l)
  call push(reflso_l(6, 3))    ! 26: obs.refl.diff

  reflso_l = 0.0
  refltst_l = .true.
  ref0_v = 0.45 * 0.45
  call REFLECT(ac2_all, reflso_l, 10.0, 50.0, 50.0, 50.0, 50.0, 0.0, 50.0, 100.0, &
               cax_l, cay_l, rdx_l, rdy_l, 1, ref0_v, 0, 0.0, anybin_l, 1, spcsig_l, spcdir_l, &
               0.565, 0.75, -21.0, 0.066, obredf_l, refltst_l)
  call push(reflso_l(6, 3))    ! 27: obs.refl.fd

  ! 2g. Verbatim STRSXY (Cartesian + Spherical FXY2)
  NSTATC = 0
  NUMOBS = 1
  idcmin_l = 1
  idcmax_l = 1
  rdx_l(1) = 0.02; rdx_l(2) = 0.015
  rdy_l(1) = 0.01; rdy_l(2) = 0.025
  cax_l(1, 1, 1) = 0.0; cax_l(1, 1, 2) = 5.0; cax_l(1, 1, 3) = 4.5
  cay_l(1, 1, 1) = 0.0; cay_l(1, 1, 2) = 2.0; cay_l(1, 1, 3) = 1.8
  ac2_all(1, 1, KCGRD(2)) = 0.4
  ac2_all(1, 1, KCGRD(3)) = 0.3
  obredf_l(1, 1, 1) = 0.36
  obredf_l(1, 1, 2) = 0.81
  trac0_l = 0.0; trac1_l = 0.0

  KSPHER = 0
  imatra_l = 0.0; imatda_l = 0.0
  call STRSXY(1, idcmin_l, idcmax_l, cax_l, cay_l, ac2_all, ac1_all, imatra_l, imatda_l, &
              rdx_l, rdy_l, obredf_l, trac0_l, trac1_l)
  call push(imatra_l(1, 1))    ! 28: obs.strsxy.cart

  KSPHER = 1
  COSLAT(1) = 0.62; COSLAT(2) = 0.621; COSLAT(3) = 0.619
  imatra_l = 0.0; imatda_l = 0.0
  call STRSXY(1, idcmin_l, idcmax_l, cax_l, cay_l, ac2_all, ac1_all, imatra_l, imatda_l, &
              rdx_l, rdy_l, obredf_l, trac0_l, trac1_l)
  call push(imatra_l(1, 1))    ! 29: obs.strsxy.sph
  KSPHER = 0

  ! ==========================================================================
  ! 3. VEGETATION: verbatim SVEG (IVEG=1 Suzuki 3-layer, IVEG=2 Jacobsen 21-pt)
  ! ==========================================================================
  allocate(LAYH(3), VEGDIL(3), VEGNSL(3), VEGDRL(3))
  LAYH   = (/ 1.0, 1.5, 1.0 /)
  VEGDIL = (/ 0.04, 0.03, 0.02 /)
  VEGNSL = (/ 100.0, 70.0, 40.0 /)
  VEGDRL = (/ 1.0, 0.9, 0.8 /)
  allocate(G_SPCSIG(N_MSC), G_AC2(N_MDC, N_MSC, N_MCGRD))
  G_SPCSIG = spcsig_l
  G_AC2 = 0.0
  G_AC2(:, :, 2) = ac2_sample(:, :)

  KCGRD(1) = 2
  VARNPL = .true.
  npla2_l = 1.2
  idcmin_l = 1
  idcmax_l = N_MDC
  IVEG = 1
  ILMAX = 3
  dissc1_l = 0.0
  pl_dummy = 0.0

  ! KD > 10 early exit
  dep2_l(2) = 50.0
  imatda_l = 0.0
  call SVEG(dep2_l, imatda_l, 0.18, 1.5, kwave_l, 0.25, pl_dummy, idcmin_l, idcmax_l, N_MSC, dissc1_l, npla2_l)
  call push(imatda_l(1, 1))    ! 30: veg.suz.kd10

  ! Submerged (DEP=6.0 > SLAYH=3.5)
  dep2_l(2) = 6.0
  imatda_l = 0.0
  call SVEG(dep2_l, imatda_l, 0.18, 1.2, kwave_l, 0.20, pl_dummy, idcmin_l, idcmax_l, N_MSC, dissc1_l, npla2_l)
  call push(imatda_l(1, 1))    ! 31: veg.suz.sub

  ! Emergent (DEP=0.6 < LAYH(1)=1.0)
  dep2_l(2) = 0.6
  imatda_l = 0.0
  call SVEG(dep2_l, imatda_l, 0.10, 1.2, kwave_l, 0.35, pl_dummy, idcmin_l, idcmax_l, N_MSC, dissc1_l, npla2_l)
  call push(imatda_l(1, 1))    ! 32: veg.suz.emer

  ! Partial (LAYH(1) <= DEP=2.1 <= SLAYH=3.5)
  dep2_l(2) = 2.1
  imatda_l = 0.0
  call SVEG(dep2_l, imatda_l, 0.15, 1.2, kwave_l, 0.25, pl_dummy, idcmin_l, idcmax_l, N_MSC, dissc1_l, npla2_l)
  call push(imatda_l(1, 1))    ! 33: veg.suz.part

  ! IVEG=2 Jacobsen (21-point Simpson) at DEP=18.0
  IVEG = 2
  ILMAX = 1
  npla2_l(2) = 1.0
  dep2_l(2) = 18.0
  call KSCIP1(N_MSC, spcsig_l, 18.0, kwave_l(:, 1), cg_tmp, n_tmp, nd_tmp)
  imatda_l = 0.0
  dissc1_l = 0.0
  call SVEG(dep2_l, imatda_l, 0.0, 0.0, kwave_l, 0.0, pl_dummy, idcmin_l, idcmax_l, N_MSC, dissc1_l, npla2_l)
  call push(imatda_l(1, 1))    ! 34: veg.jac.0
  call push(imatda_l(1, 6))    ! 35: veg.jac.5

  ! IVEG=2 Jacobsen at DEP=30.0 (KD >= 20 deep-water EXP(KZ) branch at is=8)
  dep2_l(2) = 30.0
  call KSCIP1(N_MSC, spcsig_l, 30.0, kwave_l(:, 1), cg_tmp, n_tmp, nd_tmp)
  imatda_l = 0.0
  dissc1_l = 0.0
  call SVEG(dep2_l, imatda_l, 0.0, 0.0, kwave_l, 0.0, pl_dummy, idcmin_l, idcmax_l, N_MSC, dissc1_l, npla2_l)
  call push(imatda_l(1, 8))    ! 36: veg.jac.deep_hi

  ! ==========================================================================
  ! 4. MUD, SEA ICE, AND WAVE-INDUCED SETUP:
  !    verbatim KSCIP1, KSCIP2 (-> NG), SMUD, SICE, SETUPP (-> SETUP2D)
  ! ==========================================================================
  sig1(1) = spcsig_l(3)
  call KSCIP1(1, sig1, 5.0, k1, cg1, n1, nd1)
  call push(k1(1))             ! 37: mud.k1.k
  call push(cg1(1))            ! 38: mud.k1.cg
  call push(nd1(1))            ! 39: mud.k1.nd

  ! KSCIP2 (invokes verbatim NG in swanser.o!) + SMUD
  IMUD = 1
  PMUD = 0.0
  PMUD(1:5) = (/ 0.5, 1300.0, 0.0076, 1025.0, 1.3e-6 /)
  k_tmp(1) = k1(1); cg_tmp(1) = cg1(1); n_tmp(1) = n1(1); nd_tmp(1) = nd1(1); dmw1(1) = 0.0
  call KSCIP2(1, sig1, 5.0, k_tmp(1), cg_tmp(1), n_tmp(1), nd_tmp(1), dmw1(1), 0.5)
  call push(k_tmp(1))          ! 40: mud.k2.k
  call push(cg_tmp(1))         ! 41: mud.k2.cg
  call push(dmw1(1))           ! 42: mud.k2.dmw

  dep2_l(2) = 5.0
  KCGRD(1) = 2
  kmud_l = 0.0; cgmud_l = 0.0; dmw_l = 0.0
  kmud_l(1, 1) = k_tmp(1)
  cgmud_l(1, 1) = cg_tmp(1)
  dmw_l(1, 1) = dmw1(1)
  imatda_l = 0.0
  dissc1_l = 0.0
  call SMUD(dep2_l, imatda_l, kmud_l, cgmud_l, dmw_l, idcmin_l, idcmax_l, 1, dissc1_l, pl_dummy)
  call push(imatda_l(1, 1))    ! 43: mud.smud

  ! Second NG/KSCIP2 regime (larger DTILDE: DM=1.2, KINVISM=0.002 -> huge separation of SIN*COS vs SINH*COSH!)
  PMUD(3) = 0.002
  sig1(1) = spcsig_l(1)
  call KSCIP1(1, sig1, 4.0, k_tmp(1), cg_tmp(1), n_tmp(1), nd_tmp(1))
  dmw1(1) = 0.0
  call KSCIP2(1, sig1, 4.0, k_tmp(1), cg_tmp(1), n_tmp(1), nd_tmp(1), dmw1(1), 1.2)
  call push(k_tmp(1))          ! 44: mud.k2_hi.k
  call push(dmw1(1))           ! 45: mud.k2_hi.dmw

  ! Verbatim SICE: IICE=3 (R19 all 8 freqs), IICE=4 (D15), IICE=5 (M18), IICE=6 (R21B)
  cgo_l(:, 1) = cg1(1)
  IICE = 3
  PSICE = 0.0
  PSICE(2) = 1.0e-5
  PSICE(3) = 2.0e-4
  PSICE(4) = 1.06e-3
  PSICE(5) = 5.0e-4
  PSICE(6) = 2.30e-2
  PSICE(7) = 1.0e-3
  PSICE(8) = 2.0e-3
  imatda_l = 0.0; dissc1_l = 0.0
  call SICE(imatda_l, idcmin_l, idcmax_l, N_MSC, dissc1_l, pl_dummy, 0.75, 0.6, spcsig_l, cgo_l)
  do is = 1, N_MSC
    call push(imatda_l(1, is)) ! 46..53: ice.r19[0..7]
  end do

  IICE = 4
  PSICE = 0.0; PSICE(1) = 0.1
  imatda_l = 0.0; dissc1_l = 0.0
  call SICE(imatda_l, idcmin_l, idcmax_l, N_MSC, dissc1_l, pl_dummy, 0.75, 0.6, spcsig_l, cgo_l)
  call push(imatda_l(1, 5))    ! 54: ice.d15

  IICE = 5
  PSICE = 0.0; PSICE(1) = 0.059
  imatda_l = 0.0; dissc1_l = 0.0
  call SICE(imatda_l, idcmin_l, idcmax_l, N_MSC, dissc1_l, pl_dummy, 0.75, 0.6, spcsig_l, cgo_l)
  call push(imatda_l(1, 5))    ! 55: ice.m18

  IICE = 6
  PSICE = 0.0; PSICE(1) = 2.9; PSICE(2) = 4.5
  imatda_l = 0.0; dissc1_l = 0.0
  call SICE(imatda_l, idcmin_l, idcmax_l, N_MSC, dissc1_l, pl_dummy, 0.75, 0.6, spcsig_l, cgo_l)
  call push(imatda_l(1, 5))    ! 56: ice.r21b

  ! Verbatim SETUPP (1D ONED=.TRUE., then 2D ONED=.FALSE. calling SETUP2D!)
  ! Restore exact original 7 x 6 coordinates, depths, and spectrum!
  dep2_l = 0.0
  ac2_all = 0.0
  do iy = 1, N_MYC
    do ix = 1, N_MXC
      xcgrid_l(ix, iy) = real(ix - 1) * DX
      ycgrid_l(ix, iy) = real(iy - 1) * DY
      ind = kgrpnt_l(ix, iy)
      if (ind > 1) then
        dep2_l(ind) = 10.0 - 0.8 * real(ix - 1) + 0.25 * real(iy - 1)
        if (ix >= 4 .and. iy <= 3) then
          shadow = 0.15
        else
          shadow = 1.0
        end if
        grad_mod = 1.0 + 0.12 * real(ix - 1) - 0.06 * real(iy - 1)
        ac2_all(:, :, ind) = (shadow * grad_mod) * ac2_sample(:, :)
      end if
    end do
  end do

  ! 4a. SETUPP 1D (ONED=.TRUE., LSETUP=1, COSPC=0.8660254, SINPC=0.5)
  LSETUP = 1
  PSETUP = 0.0
  ONED = .true.
  COSPC = 0.8660254
  SINPC = 0.5
  dep2_s1 = dep2_l
  depsav_s1 = dep2_l
  setup2_s1 = 0.0
  setpda_s1 = 0.0
  call SETUPP(kgrpnt_l, N_MSTPDA, setpda_s1, ac2_all, dep2_s1, depsav_s1, setup2_s1, &
              xcgrid_l, ycgrid_l, spcsig_l, spcdir_l)
  call push(setpda_s1(p0, 3))    ! 57: set.rsxx_1d
  call push(setup2_s1(k_east))   ! 58: set.setup_1d_east

  ! 4b. SETUPP 2D (ONED=.FALSE., LSETUP=1 -> computes RSXX/RSXY/RSYY, WFRCX/WFRCY, and calls SETUP2D -> JCTA & RHS!)
  ONED = .false.
  PNUMS(23) = 1.0e-4
  PNUMS(24) = 0.0
  PNUMS(25) = 500.0
  dep2_s2 = dep2_l
  depsav_s2 = dep2_l
  setup2_s2 = 0.0
  setpda_s2 = 0.0
  call SETUPP(kgrpnt_l, N_MSTPDA, setpda_s2, ac2_all, dep2_s2, depsav_s2, setup2_s2, &
              xcgrid_l, ycgrid_l, spcsig_l, spcdir_l)
  call push(setpda_s2(p0, 3))    ! 59: set.rsxx
  call push(setpda_s2(p0, 4))    ! 60: set.rsxy
  call push(setpda_s2(p0, 5))    ! 61: set.rsyy
  call push(setpda_s2(p0, 1))    ! 62: set.wfrcx
  call push(setpda_s2(p0, 2))    ! 63: set.wfrcy
  call push(setpda_s2(p0, 15))   ! 64: set.rhs

  ! 4c. D-M4-R19: Full 31-frequency verbatim SICE IICE=3 (R19) coverage across [0.05, 1.20] Hz
  !     (full 7-term + isolated c5 + isolated c6 -> locks exact f5=f2*f3 and f6=f3*f3 powi chains)
  f_low_r19 = 0.05
  f_high_r19 = 1.20
  ratio_r19 = (f_high_r19 / f_low_r19) ** (1.0 / real(N_MSC_R19 - 1))
  do is = 1, N_MSC_R19
    spcsig_r19(is) = PI2 * f_low_r19 * (ratio_r19 ** real(is - 1))
  end do
  cgo_r19 = 0.0
  cgo_r19(:, 1) = cg1(1)
  idcmin_r19 = 1
  idcmax_r19 = N_MDC
  pl_r19 = 0.0
  MSC = N_MSC_R19
  IICE = 3

  PSICE = 0.0
  PSICE(2) = 1.0e-5
  PSICE(3) = 2.0e-4
  PSICE(4) = 1.06e-3
  PSICE(5) = 5.0e-4
  PSICE(6) = 2.30e-2
  PSICE(7) = 5.0e-2
  PSICE(8) = 5.0e-2
  imatda_r19 = 0.0; dissc1_r19 = 0.0
  call SICE(imatda_r19, idcmin_r19, idcmax_r19, N_MSC_R19, dissc1_r19, pl_r19, 0.75, 0.6, spcsig_r19, cgo_r19)
  do is = 1, N_MSC_R19
    call push(imatda_r19(1, is)) ! 65..95: ice.r19_31[0..30]
  end do

  PSICE = 0.0
  PSICE(7) = 1.0e-2
  imatda_r19 = 0.0; dissc1_r19 = 0.0
  call SICE(imatda_r19, idcmin_r19, idcmax_r19, N_MSC_R19, dissc1_r19, pl_r19, 0.75, 0.6, spcsig_r19, cgo_r19)
  do is = 1, N_MSC_R19
    call push(imatda_r19(1, is)) ! 96..126: ice.r19_c5[0..30]
  end do

  PSICE = 0.0
  PSICE(8) = 1.0e-2
  imatda_r19 = 0.0; dissc1_r19 = 0.0
  call SICE(imatda_r19, idcmin_r19, idcmax_r19, N_MSC_R19, dissc1_r19, pl_r19, 0.75, 0.6, spcsig_r19, cgo_r19)
  do is = 1, N_MSC_R19
    call push(imatda_r19(1, is)) ! 127..157: ice.r19_c6[0..30]
  end do
  MSC = N_MSC

  ! Write IEEE-754 float32 stream
  u_out = 92
  open(unit=u_out, file=trim(out_path), access='stream', form='unformatted', &
       status='replace', action='write', iostat=ios)
  if (ios /= 0) then
    write(0, '(A)') 'ERROR: cannot open output file: ' // trim(out_path)
    stop 2
  end if
  write(u_out) out_vec(1:nout)
  close(u_out)
  close(u_null)

  write(*, '(A,I0,A,A)') '[swan_verbatim_driver] wrote ', nout, &
      ' verbatim SWAN 41.51 float32 entries to ', trim(out_path)

  deallocate(DIFPARAM, DIFPARDX, DIFPARDY, LAYH, VEGDIL, VEGNSL, VEGDRL, G_SPCSIG, G_AC2)

contains

  subroutine push(val)
    real, intent(in) :: val
    nout = nout + 1
    if (nout > MAX_OUT) then
      write(0, '(A)') 'ERROR: out_vec overflow'
      stop 2
    end if
    out_vec(nout) = val
  end subroutine push

end program swan_verbatim_driver
