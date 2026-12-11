! Verbatim SWAN 41.51 reference driver for lane/stage2-setup-surfbeat (M-S2E).
!
! ZERO physics is re-transcribed here.  The driver only builds deterministic input arrays, sets the SWAN module state
! and CALLs the unmodified compiled pristine SWAN 41.51 objects (oracle/build/serial/*.o, exe sha256 bbd80445...):
!   - SETUPP (-> KSCIP1, SETUP2D, MSGERR)
!   - CHGBAS (non-periodic, decreasing X1, periodic wrap + TWICE, error branches)
!   - SwanIEMmeanwav, SwanIEMncalc, SwanIEMsrfbeat, SwanIEMinitig (UNIF + LOG + missing-energy branch)
!   - SWOBST (-> TCROSS), SwanFindObstacles (-> SwanCrossObstacle), SPREDT (OPTG=3 CCURV Cart/Sph + regular OBREDF)
!   - SwanIntgratSpc (itype = 1..4, finite/infinite tail, clips, MSC<=3, PWTAIL<=q), SwanDiffPar (Cart/Sph),
!     SwanComputeForce (Cart/Sph + non-positive dual area)
! Every case writes all of its inputs AND outputs as named records, so the C++/CUDA test consumes the very bits the
! Fortran consumed and compares every output word (0 bit diffs).
!
! Record stream (little endian): char(48) name | int32 kind (1 = real32, 2 = int32) | int32 n | n x 4 bytes.
! The stream ends with the record named 'END'.
module swg_rec
  implicit none
  integer, parameter :: UREC = 93
contains
  subroutine wr(name, a, n)
    character(len=*), intent(in) :: name
    integer, intent(in) :: n
    real, intent(in) :: a(n)
    character(len=48) :: nm
    nm = name
    write(UREC) nm, 1, n
    if (n > 0) write(UREC) a(1:n)
  end subroutine wr
  subroutine wi(name, a, n)
    character(len=*), intent(in) :: name
    integer, intent(in) :: n
    integer, intent(in) :: a(n)
    character(len=48) :: nm
    nm = name
    write(UREC) nm, 2, n
    if (n > 0) write(UREC) a(1:n)
  end subroutine wi
  subroutine wr1(name, v)
    character(len=*), intent(in) :: name
    real, intent(in) :: v
    real :: a(1)
    a(1) = v
    call wr(name, a, 1)
  end subroutine wr1
  subroutine wi1(name, v)
    character(len=*), intent(in) :: name
    integer, intent(in) :: v
    integer :: a(1)
    a(1) = v
    call wi(name, a, 1)
  end subroutine wi1
end module swg_rec

program swan_ref_driver
  use OCPCOMM4
  use SWCOMM1
  use SWCOMM2
  use SWCOMM3
  use SWCOMM4
  use M_PARALL
  use M_OBSTA
  use M_DIFFR
  use M_GENARR, only: G_AC2 => AC2, G_SPCSIG => SPCSIG, G_KGRPNT => KGRPNT
  use M_WCAP,   only: SIGPOW
  use SwanGriddata
  use SwanGridobjects
  use SwanIEM
  use swg_rec
  implicit none

  character(len=512) :: out_path
  integer :: u_null, ios

  if (command_argument_count() < 1) then
    write(0, '(A)') 'Usage: swan_ref_driver <out_records_path>'
    stop 2
  end if
  call get_command_argument(1, out_path)

  u_null = 91
  open(unit=u_null, file='/dev/null', status='old', action='write', iostat=ios)
  if (ios /= 0) stop 2
  open(unit=UREC, file=trim(out_path), access='stream', form='unformatted', status='replace', action='write', &
       iostat=ios)
  if (ios /= 0) stop 2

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
  ICMAX = 5
  PI = 4.0 * atan(1.0)
  PI2 = 2.0 * PI
  GRAV = 9.81
  RHO = 1025.0
  DEPMIN = 0.05
  DEGRAD = PI / 180.0
  LENDEG = 111319.49
  YOFFS = 0.0
  LSRFB = .false.
  NSTATC = 0
  OPTG = 1
  KSPHER = 0
  PNUMS = 0.0
  PWIND = 0.0
  PWIND(17) = 1025.0
  PSURF = 0.0
  PSURF(2) = 0.73
  PWTAIL = 0.0
  PWTAIL(1) = 4.0

  ! ---------------- SETUPP / SETUP2D regimes ----------------
  !            tag             nx  ny  rot  land dep1 acsc  oned lset maxit  s0amp  psetup2 ties
  call setup_case('su_small',    9,  8, 25.,  1, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_mid',     31, 23, 30.,  2, 0.0, 1.0,  0,   1, 1000, 0.00,   0.02,   0)
  call setup_case('su_big',     45, 25, -20., 2, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_dep1wet', 13, 11, 10.,  1, 5.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_noland',  12,  9, 35.,  0, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_lsetup2', 14, 10, 15.,  1, 0.0, 1.0,  0,   2, 1000, 0.03,   0.00,   0)
  call setup_case('su_my2',      7,  2, 40.,  0, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_mx2',      2,  6, 40.,  0, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_2x2',      2,  2,  5.,  0, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_noconv',  17, 13, 30.,  1, 0.0, 1.0,  0,   1,    4, 0.00,   0.00,   0)
  call setup_case('su_diverge', 11,  9, 30.,  1, 0.0, 1.0e14, 0, 1, 1000, 0.00,   0.00,   0)
  call setup_case('su_ties',    10,  8, 0.,   1, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   1)
  call setup_case('su_isol',    12, 10, 20.,  0, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_s1nz',    11,  9, 30.,  1, 0.0, 1.0,  0,   1, 1000, 0.00,   0.00,   0)
  call setup_case('su_1d',      60,  1, 20.,  0, 0.0, 1.0,  1,   1, 1000, 0.00,   0.01,   0)
  call setup_case('su_1d_land', 40,  1, 0.,   1, 0.0, 1.0,  1,   1, 1000, 0.00,   0.00,   0)

  ! ---------------- CHGBAS regimes ----------------
  call chgbas_cases()

  ! ---------------- SwanIEM surfbeat regimes ----------------
  call surfbeat_case('sb_unif',    .false., 3000, 0.05, 0)
  call surfbeat_case('sb_log',     .true.,  3000, 0.05, 0)
  call surfbeat_case('sb_missing', .false.,    2, 0.05, 1)

  ! ---------------- Extended obstacle regimes (#44 D-M4-SCOPE) ----------------
  call swobst_case('ob_swobst')
  call find_obst_unstr_case('ob_unstr')
  call spredt_cases()

  ! ---------------- Unstructured integration, diffraction, radiation-stress force ----------------
  call intgrat_spc_cases()
  call unstruct_diff_force_case('ud_cart', 0, 0)
  call unstruct_diff_force_case('ud_sph',  1, 0)
  call unstruct_diff_force_case('ud_neg',  0, 1)

  call wi1('END', 0)
  close(UREC)
  close(u_null)
  write(*, '(A)') '[swan_ref_driver] records written to ' // trim(out_path)

contains

  ! One SETUPP call on an nx x ny curvilinear grid.
  subroutine setup_case(tag, nx, ny, rotdeg, land, dep1, acsc, oned_i, lset, maxit, s0amp, psu2, ties)
    character(len=*), intent(in) :: tag
    integer, intent(in) :: nx, ny, land, oned_i, lset, maxit, ties
    real, intent(in) :: rotdeg, dep1, acsc, s0amp, psu2
    integer, parameter :: NDC = 16, NSC = 12, NSTP = 23
    integer, allocatable :: kgr(:, :)
    real, allocatable :: xcg(:, :), ycg(:, :), ac2(:, :, :), dep2(:), depsav(:), setup2(:), setpda(:, :)
    real :: spcsig(NSC), spcdir(NDC, 6), cr, sr, xi, yj, th, f, dshape, fshape, hsc, cpar(16)
    integer :: ix, iy, ind, nwet, id, is, mcg, iconst(8), dryx(9), dryy(9)

    MXC = nx
    MYC = ny
    MDC = NDC
    MSC = NSC
    allocate(kgr(nx, ny), xcg(nx, ny), ycg(nx, ny))
    ind = 1
    do iy = 1, ny
      do ix = 1, nx
        kgr(ix, iy) = 0
        if (land >= 1 .and. ny > 2 .and. nx > 4) then
          if (ix >= nx / 2 .and. ix <= nx / 2 + 1 .and. iy >= ny / 3 .and. iy <= ny / 3 + 1) kgr(ix, iy) = 1
        end if
        if (land == 1 .and. ny == 1 .and. ix == nx) kgr(ix, iy) = 1
        if (land >= 2) then
          if (ix == nx .and. mod(iy, 3) == 0) kgr(ix, iy) = 1
          if (ix == 1 .and. iy == ny) kgr(ix, iy) = 1
          if (mod(ix * 7 + iy * 5, 37) == 0 .and. ix > 1 .and. ix < nx - 1) kgr(ix, iy) = 1
          if (ix == nx - 1 .and. iy == 1) kgr(ix, iy) = 1
        end if
        if (kgr(ix, iy) == 0) then
          ind = ind + 1
          kgr(ix, iy) = ind
        end if
      end do
    end do
    mcg = ind
    MCGRD = mcg
    allocate(ac2(NDC, NSC, mcg), dep2(mcg), depsav(mcg), setup2(mcg), setpda(mcg, NSTP))

    cr = cos(rotdeg * DEGRAD)
    sr = sin(rotdeg * DEGRAD)
    COSPC = cr
    SINPC = sr
    do iy = 1, ny
      do ix = 1, nx
        xi = real(ix - 1) * 20.0 + 3.0 * sin(0.7 * real(iy))
        yj = real(iy - 1) * 25.0 + 2.0 * cos(0.45 * real(ix)) + 0.002 * xi * xi
        xcg(ix, iy) = 1000.0 + cr * xi - sr * yj
        ycg(ix, iy) = -500.0 + sr * xi + cr * yj
      end do
    end do

    DDIR = PI2 / real(NDC)
    FRINTF = log(1.1)
    FRINTH = sqrt(1.1)
    do is = 1, NSC
      spcsig(is) = PI2 * 0.06 * 1.1 ** (is - 1)
    end do
    do id = 1, NDC
      th = (real(id) - 0.5) * DDIR
      spcdir(id, 1) = th
      spcdir(id, 2) = cos(th)
      spcdir(id, 3) = sin(th)
      spcdir(id, 4) = spcdir(id, 2) * spcdir(id, 2)
      spcdir(id, 5) = spcdir(id, 2) * spcdir(id, 3)
      spcdir(id, 6) = spcdir(id, 3) * spcdir(id, 3)
    end do

    dep2 = 0.0
    depsav = 0.0
    ac2 = 0.0
    setup2 = 0.0
    depsav(1) = dep1
    dep2(1) = dep1
    nwet = 0
    do iy = 1, ny
      do ix = 1, nx
        ind = kgr(ix, iy)
        if (ind <= 1) cycle
        f = real(ix - 1) / real(max(nx - 1, 1))
        depsav(ind) = 8.0 * (1.0 - f) ** 1.3 - 0.25 + 1.8 * exp(-((real(iy) - 0.6 * real(ny)) / 2.5) ** 2) * f
        if (ties == 1 .and. ix >= 4 .and. ix <= 5 .and. iy >= 3 .and. iy <= 4) depsav(ind) = 9.0
        if (nx > 4 .and. ix == nx - 2 .and. mod(iy, 2) == 0) depsav(ind) = 0.035 + 0.002 * real(mod(iy, 5))
        dep2(ind) = depsav(ind) + 0.01 * sin(0.3 * real(ix + 2 * iy))
        if (nx > 4 .and. ix == nx - 3 .and. iy == 2) dep2(ind) = 0.04
        setup2(ind) = s0amp * cos(0.2 * real(ix)) * (1.0 + 0.1 * real(iy))
        if (dep2(ind) > DEPMIN) nwet = nwet + 1
        hsc = acsc * 0.004 * (0.3 + dep2(ind) / 8.0)
        do is = 1, NSC
          fshape = exp(-((real(is) - 5.5) / 2.2) ** 2)
          do id = 1, NDC
            dshape = max(0.0, cos(spcdir(id, 1) - 0.35 - 0.02 * real(iy))) ** 4 + 0.01
            ac2(id, is, ind) = hsc * fshape * dshape / spcsig(is)
          end do
        end do
      end do
    end do

    if (tag == 'su_isol') then
      dryx = (/ 2, 1, 2, 2, 1, 2, 1, 1, 2 /)
      dryy = (/ 1, 2, 2, ny, ny - 1, ny - 1, ny / 2 - 1, ny / 2 + 1, ny / 2 /)
      do id = 1, 9
        ind = kgr(dryx(id), dryy(id))
        if (ind > 1) then
          depsav(ind) = 0.01
          dep2(ind) = 0.012
        end if
      end do
    end if
    PNUMS(24) = 0.0
    if (tag == 'su_small') PNUMS(24) = 2.0
    if (tag == 'su_mid') PNUMS(24) = 3.0
    if (tag == 'su_noconv') PNUMS(24) = 1.0
    if (tag == 'su_s1nz') setup2(1) = 0.25
    ONED = (oned_i == 1)
    LSETUP = lset
    PSETUP = 0.0
    PSETUP(2) = psu2
    PNUMS(23) = 1.0e-6
    PNUMS(25) = real(maxit)
    CSETUP = .true.

    iconst = (/ nx, ny, mcg, NDC, NSC, oned_i, lset, 0 /)
    call wi(trim(tag) // '.iconst', iconst, 8)
    cpar = 0.0
    cpar(1) = DEPMIN
    cpar(2) = GRAV
    cpar(3) = DDIR
    cpar(4) = FRINTF
    cpar(5) = COSPC
    cpar(6) = SINPC
    cpar(7) = PSETUP(2)
    cpar(8) = PNUMS(23)
    cpar(9) = PNUMS(24)
    cpar(10) = PNUMS(25)
    call wr(trim(tag) // '.cpar', cpar, 16)
    call wi(trim(tag) // '.kgrpnt', kgr, nx * ny)
    call wr(trim(tag) // '.xcgrid', xcg, nx * ny)
    call wr(trim(tag) // '.ycgrid', ycg, nx * ny)
    call wr(trim(tag) // '.spcsig', spcsig, NSC)
    call wr(trim(tag) // '.spcdir', spcdir, NDC * 6)
    call wr(trim(tag) // '.ac2', ac2, NDC * NSC * mcg)
    call wr(trim(tag) // '.depsav', depsav, mcg)
    call wr(trim(tag) // '.dep2_in', dep2, mcg)
    call wr(trim(tag) // '.setup2_in', setup2, mcg)

    setpda = 0.0
    call SETUPP(kgr, NSTP, setpda, ac2, dep2, depsav, setup2, xcg, ycg, spcsig, spcdir)

    call wr(trim(tag) // '.out.setpda', setpda, mcg * NSTP)
    call wr(trim(tag) // '.out.setup2', setup2, mcg)
    call wr(trim(tag) // '.out.dep2', dep2, mcg)
    if (CSETUP) then
      call wi1(trim(tag) // '.out.csetup', 1)
    else
      call wi1(trim(tag) // '.out.csetup', 0)
    end if
    call wi1(trim(tag) // '.nwet', nwet)
    deallocate(kgr, xcg, ycg, ac2, dep2, depsav, setup2, setpda)
  end subroutine setup_case

  ! CHGBAS regimes: non-periodic, reversed X1, periodic wrap + TWICE both ends, error branches.
  subroutine chgbas_one(tag, x1, x2, period, y1, n1, n2)
    character(len=*), intent(in) :: tag
    integer, intent(in) :: n1, n2
    real, intent(in) :: x1(n1), x2(n2), period, y1(n1)
    real :: y2(n2)
    integer :: ic(4)
    ic = (/ n1, n2, 0, 0 /)
    call wi(trim(tag) // '.iconst', ic, 4)
    call wr1(trim(tag) // '.period', period)
    call wr(trim(tag) // '.x1', x1, n1)
    call wr(trim(tag) // '.x2', x2, n2)
    call wr(trim(tag) // '.y1', y1, n1)
    y2 = 0.0
    LEVERR = 0
    call CHGBAS(x1, x2, period, y1, y2, n1, n2, 0, PRTEST)
    call wr(trim(tag) // '.out.y2', y2, n2)
    call wi1(trim(tag) // '.out.leverr', LEVERR)
  end subroutine chgbas_one

  subroutine chgbas_cases()
    real :: x1a(10), y1a(10), x2a(12)
    real :: x1b(8), y1b(8), x2b(7)
    real :: x1c(9), y1c(9), x2c(8)
    real :: x1d(4), y1d(4), x2d(4)
    integer :: i

    ! Non-periodic with below-X2LO, above-X2HI, and |Y1| < 1e-20 cells
    x1a = (/ 0.05, 0.10, 0.30, 0.55, 0.85, 1.20, 1.65, 2.20, 3.10, 4.50 /)
    y1a = (/ 1.2, 1.0e-22, 2.5, 0.8, 3.1, 0.0, 1.7, 0.4, 2.2, 5.0 /)
    do i = 1, 12
      x2a(i) = 0.40 + 0.25 * real(i - 1)
    end do
    call chgbas_one('cb_nonper', x1a, x2a, 0.0, y1a, 10, 12)

    ! Decreasing X1 (triggers X1A > X1B swap)
    do i = 1, 8
      x1b(i) = 3.0 - 0.35 * real(i - 1)
      y1b(i) = 0.5 + 0.2 * real(i)
    end do
    do i = 1, 7
      x2b(i) = 0.5 + 0.4 * real(i - 1)
    end do
    call chgbas_one('cb_rev', x1b, x2b, 0.0, y1b, 8, 7)

    ! Periodic: wraps from > X2HI, wraps from < X2LO, TWICE on left & right ends, plus out-of-sector skip
    x2c = (/ 0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3 /)   ! X2LO = 0.05, X2HI = 2.45
    x1c = (/ -4.8, -3.5, 0.1, 1.0, 2.4, 3.2, 5.1, 7.6, 10.5 /)
    y1c = (/ 1.1, 2.3, 0.7, 1.9, 3.4, 0.5, 2.8, 1.4, 0.9 /)
    call chgbas_one('cb_per', x1c, x2c, 3.0, y1c, 9, 8)

    ! Periodic edge: TWICE spanning left boundary (X1A < X2LO and X1A+PERIOD < X2HI) & right boundary
    x1d = (/ -105.0, 0.05, 2.45, 108.0 /)  ! triggers IADD > 99 in both 60 and 70 loops, then terminates cleanly
    y1d = (/ 1.0, 2.0, 3.0, 4.0 /)
    x2d = (/ 0.2, 0.6, 1.0, 1.4 /)
    call chgbas_one('cb_err', x1d, x2d, 1.0, y1d, 4, 4)

    ! Non-increasing X2 warning branch (swanser.ftn:5255-5256)
    x2d = (/ 0.2, 0.8, 0.8, 1.4 /)
    x1d = (/ 0.1, 0.5, 0.9, 1.3 /)
    call chgbas_one('cb_noninc', x1d, x2d, 0.0, y1d, 4, 4)
  end subroutine chgbas_cases

  ! Full SwanIEM chain: SwanIEMmeanwav -> SwanIEMncalc -> SwanIEMsrfbeat -> SwanIEMinitig
  subroutine surfbeat_case(tag, use_log, nmax_in, etrsh_in, only_ncalc)
    character(len=*), intent(in) :: tag
    logical, intent(in) :: use_log
    integer, intent(in) :: nmax_in, only_ncalc
    real, intent(in) :: etrsh_in
    integer, parameter :: NX = 12, NY = 6, NDC = 16, NSC = 14
    integer :: ix, iy, ind, mcg, id, is, ic(12), sflog_i
    real :: cpar(16), th, f, fshape, dshape, sig1_old, frintf_old
    real, allocatable :: ac2_loc(:, :, :), dep2(:), hs(:), hsibc(:), spcsig_loc(:), spcdir(:, :)
    real, allocatable :: ebig_snap(:, :, :)

    if (allocated(freq)) deallocate(freq)
    if (allocated(E0)) deallocate(E0)
    if (allocated(iwt)) deallocate(iwt)
    if (allocated(itt)) deallocate(itt)
    if (allocated(iss)) deallocate(iss)
    if (allocated(Ebig)) deallocate(Ebig)
    if (allocated(G_AC2)) deallocate(G_AC2)
    if (allocated(G_SPCSIG)) deallocate(G_SPCSIG)
    if (allocated(G_KGRPNT)) deallocate(G_KGRPNT)
    if (allocated(SIGPOW)) deallocate(SIGPOW)

    MXC = NX
    MYC = NY
    MDC = NDC
    MSC = NSC
    DX = 25.0
    DDIR = PI2 / real(NDC)
    FRINTF = log(1.14)
    FRINTH = sqrt(1.14)
    frintf_old = FRINTF
    PWIND(17) = 1025.0
    PSURF(2) = 0.73
    dfiem = 0.015
    e_trsh = etrsh_in
    nmax = nmax_in
    sflog = use_log
    sflog_i = 0
    if (use_log) sflog_i = 1
    LSRFB = .true.

    allocate(G_KGRPNT(NX, NY))
    ind = 1
    do iy = 1, NY
      do ix = 1, NX
        if (ix == NX .and. iy == 2) then
          G_KGRPNT(ix, iy) = 1  ! land point on eastern edge (exercises ind == 1)
        else
          ind = ind + 1
          G_KGRPNT(ix, iy) = ind
        end if
      end do
    end do
    mcg = ind
    MCGRD = mcg

    allocate(ac2_loc(NDC, NSC, mcg), dep2(mcg), hs(mcg), hsibc(mcg), spcsig_loc(NSC), spcdir(NDC, 6))
    do is = 1, NSC
      spcsig_loc(is) = PI2 * 0.06 * 1.14 ** (is - 1)
    end do
    sig1_old = spcsig_loc(1)
    do id = 1, NDC
      ! Center directions around 0 so normal & oblique pairs hit both jdl == MDC and interior jdl
      th = (real(id) - 0.5) * DDIR
      spcdir(id, 1) = th
      spcdir(id, 2) = cos(th)
      spcdir(id, 3) = sin(th)
      spcdir(id, 4) = spcdir(id, 2) * spcdir(id, 2)
      spcdir(id, 5) = spcdir(id, 2) * spcdir(id, 3)
      spcdir(id, 6) = spcdir(id, 3) * spcdir(id, 3)
    end do

    dep2 = 0.0
    hs = 0.0
    hsibc = 0.0
    ac2_loc = 0.0
    do iy = 1, NY
      do ix = 1, NX
        ind = G_KGRPNT(ix, iy)
        if (ind <= 1) cycle
        f = real(ix - 1) / real(NX - 1)
        dep2(ind) = 9.0 - 8.6 * f + 0.15 * sin(real(iy))
        if (ix == NX .and. iy == 4) dep2(ind) = 0.02  ! temporarily dry point (exercises else branch in srfbeat)
        if (ix == 1) hsibc(ind) = 1.4
        if (ix == NX - 1 .and. iy == 5) then
          ac2_loc(:, :, ind) = 0.0  ! zero energy wet point (exercises m0 <= 1e-8 -> HS=0, wm=10.)
        else
          do is = 1, NSC
            fshape = exp(-((real(is) - 5.0) / 2.3) ** 2)
            do id = 1, NDC
              ! Include dir near 0 and oblique angles
              dshape = max(0.0, cos(spcdir(id, 1) - 0.18)) ** 6 + 0.002
              ac2_loc(id, is, ind) = 0.03 * (1.0 - 0.4 * f) * fshape * dshape / spcsig_loc(is)
            end do
          end do
        end if
      end do
    end do

    ic = (/ NX, NY, mcg, NDC, NSC, nmax_in, sflog_i, only_ncalc, 0, 0, 0, 0 /)
    call wi(trim(tag) // '.iconst', ic, 12)
    cpar = 0.0
    cpar(1) = DEPMIN
    cpar(2) = DX
    cpar(3) = GRAV
    cpar(4) = PI
    cpar(5) = PI2
    cpar(6) = DDIR
    cpar(7) = frintf_old
    cpar(8) = PWIND(17)
    cpar(9) = PSURF(2)
    cpar(10) = dfiem
    cpar(11) = e_trsh
    cpar(12) = sig1_old
    call wr(trim(tag) // '.cpar', cpar, 16)
    call wi(trim(tag) // '.kgrpnt', G_KGRPNT, NX * NY)
    call wr(trim(tag) // '.ac2', ac2_loc, NDC * NSC * mcg)
    call wr(trim(tag) // '.dep2', dep2, mcg)
    call wr(trim(tag) // '.hsibc', hsibc, mcg)
    call wr(trim(tag) // '.spcsig', spcsig_loc, NSC)
    call wr(trim(tag) // '.spcdir', spcdir, NDC * 6)

    LEVERR = 0
    call SwanIEMmeanwav(ac2_loc, hsibc, spcsig_loc, G_KGRPNT, hs)
    call wr(trim(tag) // '.out.hs', hs, mcg)
    call wi1(trim(tag) // '.out.nf', nf)
    call wr(trim(tag) // '.out.freq', freq, nf)
    call wr(trim(tag) // '.out.e0', E0, NDC * nf)

    LEVERR = 0
    call SwanIEMncalc()
    call wi1(trim(tag) // '.out.ntf', ntf)
    call wi1(trim(tag) // '.out.nif', nif)
    call wi1(trim(tag) // '.out.nff', nff)
    call wi1(trim(tag) // '.out.ncalc_err', LEVERR)
    call wi(trim(tag) // '.out.iwt', iwt, nif)
    call wi(trim(tag) // '.out.itt', itt, nif)
    call wi(trim(tag) // '.out.iss', iss, nff)

    if (only_ncalc == 0) then
      call SwanIEMsrfbeat(hs, ac2_loc, dep2, spcdir, spcsig_loc, G_KGRPNT)
      allocate(ebig_snap(NDC, ntf, mcg))
      ebig_snap = Ebig
      call wr(trim(tag) // '.out.ebig', ebig_snap, NDC * ntf * mcg)

      ! Prepare module arrays G_SPCSIG, G_AC2 for SwanIEMinitig
      allocate(G_SPCSIG(NSC), G_AC2(NDC, NSC, mcg))
      G_SPCSIG = spcsig_loc
      G_AC2 = ac2_loc
      NBGRPT = 5
      NBGGL = 5
      call SwanIEMinitig()
      call wi1(trim(tag) // '.out.msc_ig', MSC)
      call wr1(trim(tag) // '.out.frintf_ig', FRINTF)
      call wr1(trim(tag) // '.out.frinth_ig', FRINTH)
      call wr(trim(tag) // '.out.spcsig_ig', G_SPCSIG, MSC)
      call wr(trim(tag) // '.out.sigpow_ig', SIGPOW, MSC * 6)
      call wr(trim(tag) // '.out.ac2_ig', G_AC2, NDC * MSC * mcg)
      call wr(trim(tag) // '.out.ebig_ig', Ebig, NDC * MSC * mcg)
      deallocate(ebig_snap)
    end if

    deallocate(ac2_loc, dep2, hs, hsibc, spcsig_loc, spcdir)
    if (allocated(G_AC2)) deallocate(G_AC2)
    if (allocated(G_SPCSIG)) deallocate(G_SPCSIG)
    if (allocated(G_KGRPNT)) deallocate(G_KGRPNT)
    if (allocated(SIGPOW)) deallocate(SIGPOW)
    if (allocated(freq)) deallocate(freq)
    if (allocated(E0)) deallocate(E0)
    if (allocated(iwt)) deallocate(iwt)
    if (allocated(itt)) deallocate(itt)
    if (allocated(iss)) deallocate(iss)
    if (allocated(Ebig)) deallocate(Ebig)
    LSRFB = .false.
    ntf = 0
  end subroutine surfbeat_case

  ! Helper to build linked list FOBSTAC of 3 multi-segment obstacles and write them to records
  subroutine attach_obstacles_3(tag, ox1, oy1, n1, ox2, oy2, n2, ox3, oy3, n3)
    character(len=*), intent(in) :: tag
    integer, intent(in) :: n1, n2, n3
    real, intent(in) :: ox1(n1), oy1(n1), ox2(n2), oy2(n2), ox3(n3), oy3(n3)
    type(OBSTDAT), pointer :: o2, o3
    integer :: nc(3)

    NUMOBS = 3
    FOBSTAC%NCRPTS = n1
    allocate(FOBSTAC%XCRP(n1), FOBSTAC%YCRP(n1))
    FOBSTAC%XCRP = ox1
    FOBSTAC%YCRP = oy1
    allocate(o2, o3)
    o2%NCRPTS = n2
    allocate(o2%XCRP(n2), o2%YCRP(n2))
    o2%XCRP = ox2
    o2%YCRP = oy2
    o3%NCRPTS = n3
    allocate(o3%XCRP(n3), o3%YCRP(n3))
    o3%XCRP = ox3
    o3%YCRP = oy3
    FOBSTAC%NEXTOBST => o2
    o2%NEXTOBST => o3
    nullify(o3%NEXTOBST)

    nc = (/ n1, n2, n3 /)
    call wi(trim(tag) // '.obs_ncrpts', nc, 3)
    call wr(trim(tag) // '.obs_x1', ox1, n1)
    call wr(trim(tag) // '.obs_y1', oy1, n1)
    call wr(trim(tag) // '.obs_x2', ox2, n2)
    call wr(trim(tag) // '.obs_y2', oy2, n2)
    call wr(trim(tag) // '.obs_x3', ox3, n3)
    call wr(trim(tag) // '.obs_y3', oy3, n3)
  end subroutine attach_obstacles_3

  subroutine free_obstacles_3()
    type(OBSTDAT), pointer :: o2, o3
    o2 => FOBSTAC%NEXTOBST
    o3 => o2%NEXTOBST
    deallocate(FOBSTAC%XCRP, FOBSTAC%YCRP)
    deallocate(o2%XCRP, o2%YCRP, o3%XCRP, o3%YCRP)
    deallocate(o2, o3)
    nullify(FOBSTAC%NEXTOBST)
    NUMOBS = 0
  end subroutine free_obstacles_3

  ! SWOBST structured obstacle crossing table
  subroutine swobst_case(tag)
    character(len=*), intent(in) :: tag
    integer, parameter :: NX = 12, NY = 10
    integer :: kgr(NX, NY), ix, iy, ind, mcg, ic(4)
    integer, allocatable :: cross(:, :)
    real :: xcg(NX, NY), ycg(NX, NY)
    real :: ox1(3), oy1(3), ox2(2), oy2(2), ox3(3), oy3(3)

    MXC = NX
    MYC = NY
    ind = 1
    do iy = 1, NY
      do ix = 1, NX
        if (ix == 6 .and. iy >= 4 .and. iy <= 5) then
          kgr(ix, iy) = 1
        else
          ind = ind + 1
          kgr(ix, iy) = ind
        end if
        ! Mix exact vertical/horizontal links (|a| <= tiny in TCROSS) and slanted curvilinear links
        if (iy <= 5) then
          xcg(ix, iy) = real(ix - 1) * 50.0
          ycg(ix, iy) = real(iy - 1) * 50.0
        else
          xcg(ix, iy) = real(ix - 1) * 50.0 + 4.0 * sin(0.6 * real(iy))
          ycg(ix, iy) = real(iy - 1) * 50.0 + 3.0 * cos(0.5 * real(ix))
        end if
      end do
    end do
    mcg = ind
    MCGRD = mcg
    allocate(cross(2, mcg))
    cross = 0

    ox1 = (/ 125.0, 125.0, 275.0 /)
    oy1 = (/  20.0, 260.0, 390.0 /)
    ox2 = (/  75.0, 460.0 /)
    oy2 = (/ 175.0, 175.0 /)
    ox3 = (/ 125.0, 325.0, 480.0 /)
    oy3 = (/ 150.0, 310.0,  80.0 /)
    call attach_obstacles_3(tag, ox1, oy1, 3, ox2, oy2, 2, ox3, oy3, 3)

    ic = (/ NX, NY, mcg, NUMOBS /)
    call wi(trim(tag) // '.iconst', ic, 4)
    call wi(trim(tag) // '.kgrpnt', kgr, NX * NY)
    call wr(trim(tag) // '.xcgrid', xcg, NX * NY)
    call wr(trim(tag) // '.ycgrid', ycg, NX * NY)

    call SWOBST(xcg, ycg, kgr, cross)
    call wi(trim(tag) // '.out.cross', cross, 2 * mcg)

    call free_obstacles_3()
    deallocate(cross)
  end subroutine swobst_case

  ! Build a deterministic distorted triangular mesh using SWAN's own SwanCreateEdges + SwanGridTopology
  subroutine build_unstruct_mesh(ux, uy, udx, distort, sph)
    integer, intent(in) :: ux, uy, sph
    real, intent(in) :: udx, distort
    integer :: i, j, k, a, b, c, d, nv, nc

    nv = (ux + 1) * (uy + 1)
    nc = 2 * ux * uy
    nverts = nv
    ncells = nc
    nvertsg = nv
    ncellsg = nc
    allocate(xcugrd(nv), ycugrd(nv), vmark(nv), kvertc(3, nc))

    k = 0
    do j = 0, uy
      do i = 0, ux
        k = k + 1
        if (sph == 1) then
          ! Degrees around lat 28 N
          xcugrd(k) = -16.5 + real(i) * 0.01
          ycugrd(k) = 28.0 + real(j) * 0.01
          if (i > 0 .and. i < ux .and. j > 0 .and. j < uy) then
            xcugrd(k) = xcugrd(k) + 0.0015 * sin(1.3 * real(i) + 0.7 * real(j))
            ycugrd(k) = ycugrd(k) + 0.0012 * cos(0.9 * real(i) - 1.1 * real(j))
          end if
        else
          xcugrd(k) = real(i) * udx
          ycugrd(k) = real(j) * udx
          if (i > 0 .and. i < ux .and. j > 0 .and. j < uy) then
            xcugrd(k) = xcugrd(k) + distort * sin(1.3 * real(i) + 0.7 * real(j))
            ycugrd(k) = ycugrd(k) + 0.75 * distort * cos(0.9 * real(i) - 1.1 * real(j))
          end if
        end if
        if (i == 0 .or. i == ux .or. j == 0 .or. j == uy) then
          vmark(k) = 1
        else
          vmark(k) = 0
        end if
      end do
    end do

    k = 0
    do j = 0, uy - 1
      do i = 0, ux - 1
        a = j * (ux + 1) + i + 1
        b = a + 1
        c = a + (ux + 1) + 1
        d = a + (ux + 1)
        if (mod(i + j, 2) == 0) then
          k = k + 1; kvertc(1, k) = a; kvertc(2, k) = b; kvertc(3, k) = c
          k = k + 1; kvertc(1, k) = a; kvertc(2, k) = c; kvertc(3, k) = d
        else
          k = k + 1; kvertc(1, k) = a; kvertc(2, k) = b; kvertc(3, k) = d
          k = k + 1; kvertc(1, k) = b; kvertc(2, k) = c; kvertc(3, k) = d
        end if
      end do
    end do

    call SwanCreateEdges()
    call SwanGridTopology()
  end subroutine build_unstruct_mesh

  subroutine free_unstruct_mesh()
    if (associated(gridobject%vert_grid)) deallocate(gridobject%vert_grid)
    if (associated(gridobject%cell_grid)) deallocate(gridobject%cell_grid)
    if (associated(gridobject%face_grid)) deallocate(gridobject%face_grid)
    if (allocated(xcugrd)) deallocate(xcugrd)
    if (allocated(ycugrd)) deallocate(ycugrd)
    if (allocated(vmark)) deallocate(vmark)
    if (allocated(kvertc)) deallocate(kvertc)
    if (allocated(kvertf)) deallocate(kvertf)
  end subroutine free_unstruct_mesh

  ! SwanFindObstacles (SwanFindObstacles.ftn90 + SwanCrossObstacle.ftn90)
  subroutine find_obst_unstr_case(tag)
    character(len=*), intent(in) :: tag
    integer :: iface, iv, ic(4)
    integer, allocatable :: cross(:), fmk(:), fv1(:), fv2(:)
    real, allocatable :: vx(:), vy(:)
    real :: ox1(3), oy1(3), ox2(2), oy2(2), ox3(2), oy3(2)

    call build_unstruct_mesh(8, 6, 100.0, 15.0, 0)
    ox1 = (/ 250.0, 250.0, 520.0 /)
    oy1 = (/  50.0, 350.0, 480.0 /)
    ox2 = (/ -50.0, 620.0 /)   ! crosses west boundary face (FMARKER==1 must be skipped!)
    oy2 = (/ 220.0, 220.0 /)
    ox3 = (/ 250.0, 600.0 /)   ! overlaps obstacle 1 and includes collinear-edge test
    oy3 = (/ 150.0, 450.0 /)
    call attach_obstacles_3(tag, ox1, oy1, 3, ox2, oy2, 2, ox3, oy3, 2)

    allocate(cross(nfaces), fmk(nfaces), fv1(nfaces), fv2(nfaces), vx(nverts), vy(nverts))
    do iv = 1, nverts
      vx(iv) = gridobject%vert_grid(iv)%attr(VERTX)
      vy(iv) = gridobject%vert_grid(iv)%attr(VERTY)
    end do
    do iface = 1, nfaces
      fmk(iface) = gridobject%face_grid(iface)%atti(FMARKER)
      fv1(iface) = gridobject%face_grid(iface)%atti(FACEV1)
      fv2(iface) = gridobject%face_grid(iface)%atti(FACEV2)
    end do

    ic = (/ nverts, nfaces, NUMOBS, 0 /)
    call wi(trim(tag) // '.iconst', ic, 4)
    call wr(trim(tag) // '.vertx', vx, nverts)
    call wr(trim(tag) // '.verty', vy, nverts)
    call wi(trim(tag) // '.fmarker', fmk, nfaces)
    call wi(trim(tag) // '.face_v1', fv1, nfaces)
    call wi(trim(tag) // '.face_v2', fv2, nfaces)

    cross = 0
    call SwanFindObstacles(cross)
    call wi(trim(tag) // '.out.cross', cross, nfaces)

    call free_obstacles_3()
    deallocate(cross, fmk, fv1, fv2, vx, vy)
    call free_unstruct_mesh()
  end subroutine find_obst_unstr_case

  ! SPREDT regimes: curvilinear Cart (4 sweeps, MDC=15 non-div-4, NUMOBS=1), curvilinear Sph (NUMOBS=0),
  ! regular OBREDF (NUMOBS=1, ACUPDA=T), regular no-obs + ACUPDA=F + negative clamp.
  subroutine spredt_one(tag, optg_in, ccurv_in, kspher_in, numobs_in, acupda_in, swp, ndc, nsc, isstop_in)
    character(len=*), intent(in) :: tag
    integer, intent(in) :: optg_in, kspher_in, numobs_in, swp, ndc, nsc, isstop_in
    logical, intent(in) :: ccurv_in, acupda_in
    integer, parameter :: NX = 5, NY = 5, MCG = 6
    real :: xcg(NX, NY), ycg(NX, NY), cax(ndc, nsc, MICMAX), cay(ndc, nsc, MICMAX)
    real :: ac2(ndc, nsc, MCG), obredf(ndc, nsc, 2), rdx(MICMAX), rdy(MICMAX), cpar(8)
    integer :: idcmin(nsc), idcmax(nsc), anybin_i(ndc, nsc), ic(12), ix, iy, id, is, k
    logical :: anybin(ndc, nsc)

    MXC = NX
    MYC = NY
    MCGRD = MCG
    MDC = ndc
    MSC = nsc
    OPTG = optg_in
    CCURV = ccurv_in
    KSPHER = kspher_in
    NUMOBS = numobs_in
    ACUPDA = acupda_in
    YOFFS = 28.0
    LENDEG = 111319.49

    do iy = 1, NY
      do ix = 1, NX
        if (kspher_in > 0) then
          xcg(ix, iy) = -16.0 + real(ix) * 0.02 + 0.002 * real(iy)
          ycg(ix, iy) = 0.5 + real(iy) * 0.02 + 0.001 * real(ix)
        else
          xcg(ix, iy) = 100.0 + real(ix) * 40.0 + 3.0 * real(iy)
          ycg(ix, iy) = 200.0 + real(iy) * 35.0 - 2.0 * real(ix)
        end if
      end do
    end do

    IXCGRD = 1; IYCGRD = 1; KCGRD = 1
    IXCGRD(1) = 3; IYCGRD(1) = 3; KCGRD(1) = 4
    IXCGRD(2) = 2; IYCGRD(2) = 3; KCGRD(2) = 2
    IXCGRD(3) = 3; IYCGRD(3) = 2; KCGRD(3) = 5

    rdx = 0.0; rdy = 0.0
    rdx(1) = 0.025; rdx(2) = 0.018
    rdy(1) = 0.021; rdy(2) = 0.015

    cax = 0.0; cay = 0.0; ac2 = 0.0; obredf = 1.0
    do is = 1, nsc
      idcmin(is) = 1 + mod(is, 3) - 1   ! tests wrapping when iddum == 0
      idcmax(is) = ndc - mod(is, 2)
      do id = 1, ndc
        anybin(id, is) = (mod(id + is, 5) /= 0)
        anybin_i(id, is) = 0
        if (anybin(id, is)) anybin_i(id, is) = 1
        do k = 1, 3
          cax(id, is, k) = 4.0 + 0.3 * real(id) + 0.2 * real(is) + 0.1 * real(k)
          cay(id, is, k) = 3.0 + 0.25 * real(id) - 0.1 * real(is) + 0.15 * real(k)
        end do
        obredf(id, is, 1) = 0.35 + 0.03 * real(mod(id + is, 7))
        obredf(id, is, 2) = 0.55 + 0.02 * real(mod(id * 2 + is, 5))
        ac2(id, is, 4) = 0.123
        ac2(id, is, 2) = 0.4 + 0.05 * real(id) + 0.02 * real(is)
        ac2(id, is, 5) = 0.25 + 0.03 * real(is)
        if (optg_in == 1 .and. mod(id + is, 7) == 0) then
          ac2(id, is, 2) = -0.5  ! forces MAX(0., FAC_A + FAC_B) clamp in regular branch
          ac2(id, is, 5) = -0.3
        end if
      end do
    end do

    ic = (/ NX, NY, MCG, ndc, nsc, optg_in, merge(1, 0, ccurv_in), kspher_in, numobs_in, &
            merge(1, 0, acupda_in), swp, isstop_in /)
    call wi(trim(tag) // '.iconst', ic, 12)
    cpar = (/ DEGRAD, YOFFS, LENDEG, rdx(1), rdx(2), rdy(1), rdy(2), 0.0 /)
    call wr(trim(tag) // '.cpar', cpar, 8)
    call wi(trim(tag) // '.kcgrd', KCGRD(1:3), 3)
    call wi(trim(tag) // '.ixcgrd', IXCGRD(1:3), 3)
    call wi(trim(tag) // '.iycgrd', IYCGRD(1:3), 3)
    call wr(trim(tag) // '.xcgrid', xcg, NX * NY)
    call wr(trim(tag) // '.ycgrid', ycg, NX * NY)
    call wr(trim(tag) // '.cax', cax(:, :, 1:3), ndc * nsc * 3)
    call wr(trim(tag) // '.cay', cay(:, :, 1:3), ndc * nsc * 3)
    call wi(trim(tag) // '.idcmin', idcmin, nsc)
    call wi(trim(tag) // '.idcmax', idcmax, nsc)
    call wi(trim(tag) // '.anybin', anybin_i, ndc * nsc)
    call wr(trim(tag) // '.obredf', obredf, ndc * nsc * 2)
    call wr(trim(tag) // '.ac2_in', ac2, ndc * nsc * MCG)

    call SPREDT(swp, ac2, cax, cay, idcmin, idcmax, isstop_in, anybin, xcg, ycg, rdx, rdy, obredf)
    call wr(trim(tag) // '.out.ac2', ac2, ndc * nsc * MCG)
    NUMOBS = 0
    KSPHER = 0
    OPTG = 1
    CCURV = .false.
    ACUPDA = .true.
  end subroutine spredt_one

  subroutine spredt_cases()
    call spredt_one('sp_curv_s1',  3, .true.,  0, 1, .true.,  1, 15, 6, 6)
    call spredt_one('sp_curv_s2',  3, .true.,  0, 1, .true.,  2, 15, 6, 6)
    call spredt_one('sp_curv_s3',  3, .true.,  0, 1, .true.,  3, 15, 6, 6)
    call spredt_one('sp_curv_s4',  3, .true.,  0, 1, .true.,  4, 15, 6, 6)
    call spredt_one('sp_curv_sph', 3, .true.,  1, 0, .true.,  2, 16, 6, 6)
    call spredt_one('sp_curv_no',  3, .true.,  0, 0, .false., 1, 16, 6, 6)
    call spredt_one('sp_reg_obs',  1, .false., 0, 1, .true.,  1, 16, 6, 5)
    call spredt_one('sp_reg_no',   1, .false., 0, 0, .true.,  1, 16, 6, 5)
    call spredt_one('sp_reg_noup', 1, .false., 0, 1, .false., 1, 16, 6, 5)
  end subroutine spredt_cases

  ! SwanIntgratSpc regimes (itype = 1, 2, 3, 4; finite/inf tail, clip fmin/fmax, MSC<=3, PWTAIL<=q)
  subroutine intgrat_one(tag, itype, nsc, p_in, fmin_in, fmax_in, pwt1, uloc, vloc, alcq_in)
    character(len=*), intent(in) :: tag
    integer, intent(in) :: itype, nsc
    real, intent(in) :: p_in, fmin_in, fmax_in, pwt1, uloc, vloc, alcq_in
    integer, parameter :: NDC = 12
    real :: spcsig(nsc), theta(NDC), wpar(nsc), ecs(NDC), acloc(NDC, nsc), cpar(12), res
    real, external :: SwanIntgratSpc
    integer :: id, is, ic(4)

    MDC = NDC
    MSC = nsc
    DDIR = PI2 / real(NDC)
    PWTAIL(1) = pwt1
    ALCQ = alcq_in
    GRAV = 9.81
    do is = 1, nsc
      spcsig(is) = 0.35 * 1.2 ** (is - 1)
      if (itype == 4) then
        wpar(is) = 0.5 * GRAV / spcsig(is)
      else
        wpar(is) = spcsig(is) * spcsig(is) / GRAV
      end if
    end do
    do id = 1, NDC
      theta(id) = (real(id) - 0.5) * DDIR
      ecs(id) = 0.6 + 0.4 * cos(theta(id))
      do is = 1, nsc
        acloc(id, is) = 0.02 * (1.0 + 0.3 * sin(theta(id))) / (1.0 + 0.2 * real(is))
      end do
    end do

    ic = (/ NDC, nsc, itype, 0 /)
    call wi(trim(tag) // '.iconst', ic, 4)
    cpar = (/ p_in, fmin_in, fmax_in, pwt1, uloc, vloc, alcq_in, DDIR, GRAV, 0.0, 0.0, 0.0 /)
    call wr(trim(tag) // '.cpar', cpar, 12)
    call wr(trim(tag) // '.spcsig', spcsig, nsc)
    call wr(trim(tag) // '.theta', theta, NDC)
    call wr(trim(tag) // '.wpar', wpar, nsc)
    call wr(trim(tag) // '.ecs', ecs, NDC)
    call wr(trim(tag) // '.acloc', acloc, NDC * nsc)

    LEVERR = 0
    res = SwanIntgratSpc(p_in, fmin_in, fmax_in, spcsig, theta, wpar, ecs, uloc, vloc, acloc, itype)
    call wr1(trim(tag) // '.out.val', res)
    call wi1(trim(tag) // '.out.leverr', LEVERR)
  end subroutine intgrat_one

  subroutine intgrat_spc_cases()
    call intgrat_one('ig_t1_inf',  1, 10, 0.0, 0.0,  1000.0, 4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t1_fin',  1, 10, 1.5, 0.60, 12.0,   4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t1_clip', 1, 10, 1.0, 0.70, 1.30,   4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t1_err',  1, 10, 3.5, 0.0,  1000.0, 4.0, 0.0, 0.0, 0.0)  ! PWTAIL(1) <= q -> -999.
    call intgrat_one('ig_t1_msc3', 1,  3, 0.0, 0.0,  1000.0, 4.0, 0.0, 0.0, 0.0)  ! MSC <= 3 skips tail
    call intgrat_one('ig_t2_inf',  2, 10, 1.0, 0.0,  1000.0, 4.0, 0.4, -0.3, 0.25)
    call intgrat_one('ig_t2_fin',  2, 10, 1.0, 0.60, 12.0,   4.0, 0.4, -0.3, 0.25)
    call intgrat_one('ig_t2_clip', 2, 10, 1.0, 0.70, 1.30,   4.0, 0.4, -0.3, 0.25)
    call intgrat_one('ig_t3_inf',  3, 10, 1.0, 0.0,  1000.0, 4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t3_fin',  3, 10, 1.0, 0.60, 12.0,   4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t3_clip', 3, 10, 1.0, 0.70, 1.30,   4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t4_inf',  4, 10, 1.0, 0.0,  1000.0, 4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t4_fin',  4, 10, 1.0, 0.60, 12.0,   4.0, 0.0, 0.0, 0.0)
    call intgrat_one('ig_t4_clip', 4, 10, 1.0, 0.70, 1.30,   4.0, 0.0, 0.0, 0.0)
  end subroutine intgrat_spc_cases

  ! SwanDiffPar + SwanComputeForce on unstructured mesh (Cartesian, Spherical, and inverted-dual non-pos area)
  subroutine unstruct_diff_force_case(tag, sph, flip_dual)
    character(len=*), intent(in) :: tag
    integer, intent(in) :: sph, flip_dual
    integer, parameter :: NDC = 16, NSC = 10
    integer :: iv, icell, jc, tot_vc, id, is, ic(8), tmp_id
    integer, allocatable :: vm(:), voff(:), vcid(:), vnxt(:), cv1(:), cv2(:), cv3(:)
    real, allocatable :: vy(:), ccx(:), ccy(:), carea(:), ac2(:, :, :), dep2(:), hs(:), fx(:), fy(:)
    real :: spcsig(NSC), spcdir(NDC, 6), cpar(12), th, fshape, dshape, amp

    call build_unstruct_mesh(8, 6, 100.0, 16.0, sph)

    ! Optionally invert one interior vertex's cell ring orientation to exercise carea <= 0d0 / area <= 0d0
    if (flip_dual == 1) then
      iv = 2 * 9 + 4  ! interior vertex
      do jc = 1, gridobject%vert_grid(iv)%noc
        tmp_id = gridobject%vert_grid(iv)%cell(jc)%atti(CELLID)
        gridobject%vert_grid(iv)%cell(jc)%atti(CELLID) = gridobject%vert_grid(iv)%cell(jc)%atti(NEXTCELL)
        gridobject%vert_grid(iv)%cell(jc)%atti(NEXTCELL) = tmp_id
      end do
    end if

    MDC = NDC
    MSC = NSC
    DDIR = PI2 / real(NDC)
    FRINTF = log(1.15)
    KSPHER = sph
    YOFFS = 0.0
    if (sph == 1) YOFFS = 0.5
    LENDEG = 111319.49
    PWTAIL(1) = 4.0
    GRAV = 9.81
    RHO = 1025.0
    DEPMIN = 0.05

    do is = 1, NSC
      spcsig(is) = PI2 * 0.06 * 1.15 ** (is - 1)
    end do
    do id = 1, NDC
      th = (real(id) - 0.5) * DDIR
      spcdir(id, 1) = th
      spcdir(id, 2) = cos(th)
      spcdir(id, 3) = sin(th)
      spcdir(id, 4) = spcdir(id, 2) * spcdir(id, 2)
      spcdir(id, 5) = spcdir(id, 2) * spcdir(id, 3)
      spcdir(id, 6) = spcdir(id, 3) * spcdir(id, 3)
    end do

    tot_vc = 0
    do iv = 1, nverts
      tot_vc = tot_vc + gridobject%vert_grid(iv)%noc
    end do
    allocate(vm(nverts), vy(nverts), voff(nverts + 1), vcid(tot_vc), vnxt(tot_vc))
    allocate(cv1(ncells), cv2(ncells), cv3(ncells), ccx(ncells), ccy(ncells), carea(ncells))
    allocate(ac2(NDC, NSC, nverts), dep2(nverts), hs(nverts), fx(nverts), fy(nverts))

    voff(1) = 0
    do iv = 1, nverts
      vm(iv) = gridobject%vert_grid(iv)%atti(VMARKER)
      vy(iv) = gridobject%vert_grid(iv)%attr(VERTY)
      do jc = 1, gridobject%vert_grid(iv)%noc
        vcid(voff(iv) + jc) = gridobject%vert_grid(iv)%cell(jc)%atti(CELLID)
        vnxt(voff(iv) + jc) = gridobject%vert_grid(iv)%cell(jc)%atti(NEXTCELL)
      end do
      voff(iv + 1) = voff(iv) + gridobject%vert_grid(iv)%noc
    end do
    do icell = 1, ncells
      cv1(icell) = gridobject%cell_grid(icell)%atti(CELLV1)
      cv2(icell) = gridobject%cell_grid(icell)%atti(CELLV2)
      cv3(icell) = gridobject%cell_grid(icell)%atti(CELLV3)
      ccx(icell) = gridobject%cell_grid(icell)%attr(CELLCX)
      ccy(icell) = gridobject%cell_grid(icell)%attr(CELLCY)
      carea(icell) = gridobject%cell_grid(icell)%attr(CELLAREA)
    end do

    ac2 = 0.0
    do iv = 1, nverts
      dep2(iv) = 6.0 + 0.005 * real(mod(iv * 17, 100)) + 2.5 * sin(0.3 * real(iv))
      if (iv == 20) dep2(iv) = 0.02  ! dry vertex (exercises dry vertex & dry cell neighbor skip)
      amp = 0.015 * (1.0 + 0.5 * cos(0.4 * real(iv)))
      if (iv == 32) amp = 0.25       ! sharp local peak -> exercises delta <= -1. branch at vertex 32
      if (iv == 40) amp = 0.0        ! zero energy wet vertex -> exercises etot==0 / denom==0 branch
      hs(iv) = 1.2 + 0.3 * sin(0.2 * real(iv))
      if (iv == 41) hs(iv) = 0.0     ! zero wave height (non-transmissive obstacle skip in SwanComputeForce)
      do is = 1, NSC
        fshape = exp(-((real(is) - 4.5) / 2.0) ** 2)
        do id = 1, NDC
          dshape = max(0.0, cos(spcdir(id, 1) - 0.4 - 0.01 * real(iv))) ** 4 + 0.01
          ac2(id, is, iv) = amp * fshape * dshape / spcsig(is)
        end do
      end do
    end do

    if (allocated(DIFPARAM)) deallocate(DIFPARAM)
    if (allocated(DIFPARDX)) deallocate(DIFPARDX)
    if (allocated(DIFPARDY)) deallocate(DIFPARDY)
    allocate(DIFPARAM(nverts), DIFPARDX(nverts), DIFPARDY(nverts))

    ic = (/ nverts, ncells, tot_vc, NDC, NSC, sph, 0, 0 /)
    call wi(trim(tag) // '.iconst', ic, 8)
    cpar = (/ DEPMIN, GRAV, RHO, DDIR, FRINTF, PWTAIL(1), DEGRAD, YOFFS, LENDEG, 0.0, 0.0, 0.0 /)
    call wr(trim(tag) // '.cpar', cpar, 12)
    call wr(trim(tag) // '.xcugrd', xcugrd, nverts)
    call wr(trim(tag) // '.ycugrd', ycugrd, nverts)
    call wr(trim(tag) // '.verty', vy, nverts)
    call wi(trim(tag) // '.vmarker', vm, nverts)
    call wi(trim(tag) // '.voff', voff, nverts + 1)
    call wi(trim(tag) // '.vcid', vcid, tot_vc)
    call wi(trim(tag) // '.vnxt', vnxt, tot_vc)
    call wi(trim(tag) // '.cv1', cv1, ncells)
    call wi(trim(tag) // '.cv2', cv2, ncells)
    call wi(trim(tag) // '.cv3', cv3, ncells)
    call wr(trim(tag) // '.ccx', ccx, ncells)
    call wr(trim(tag) // '.ccy', ccy, ncells)
    call wr(trim(tag) // '.carea', carea, ncells)
    call wr(trim(tag) // '.spcsig', spcsig, NSC)
    call wr(trim(tag) // '.spcdir', spcdir, NDC * 6)
    call wr(trim(tag) // '.ac2', ac2, NDC * NSC * nverts)
    call wr(trim(tag) // '.dep2', dep2, nverts)
    call wr(trim(tag) // '.hs', hs, nverts)

    LEVERR = 0
    call SwanDiffPar(ac2, dep2, spcsig)
    call wr(trim(tag) // '.out.difparam', DIFPARAM, nverts)
    call wr(trim(tag) // '.out.difpardx', DIFPARDX, nverts)
    call wr(trim(tag) // '.out.difpardy', DIFPARDY, nverts)

    LEVERR = 0
    fx = 0.0
    fy = 0.0
    call SwanComputeForce(fx, fy, ac2, dep2, hs, spcsig, spcdir)
    call wr(trim(tag) // '.out.fx', fx, nverts)
    call wr(trim(tag) // '.out.fy', fy, nverts)
    call wi1(trim(tag) // '.out.force_err', LEVERR)

    deallocate(DIFPARAM, DIFPARDX, DIFPARDY)
    deallocate(vm, vy, voff, vcid, vnxt, cv1, cv2, cv3, ccx, ccy, carea, ac2, dep2, hs, fx, fy)
    call free_unstruct_mesh()
    KSPHER = 0
  end subroutine unstruct_diff_force_case

end program swan_ref_driver
