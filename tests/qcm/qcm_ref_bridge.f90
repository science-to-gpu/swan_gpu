! Thin ISO_C_BINDING bridge for lane stage2-qcm-gen4 (M-S2D): sets SWAN 41.51 module state and calls the
! PRISTINE, UNMODIFIED compiled routines of the pinned serial oracle (oracle/build/serial/*.o, exe sha256
! bbd80445...; swanmain.o is linked from a scratch copy with main renamed by objcopy).
!
! ZERO physics or FFT code is transcribed here: every number the tests compare against is produced by
! SwanQCM.o (SWQCINIT, SWQCDFT, SWQCUFT, QCSOURCE, SWQCWIG, SWQCSCAT, SWQCSURF/bdiss/varchk, FILQCM,
! tukeywin), swancom2.o (SSURF), swanmain.o (SVALQI), ocpmix.o (EQREAL), swanser.o (KSCIP1) and
! fftpack51.o (cfft2i, cfft2f, cfft2b and their radix kernels).
!
! Compiled with the oracle flags (-O -w -fno-second-underscore -fallow-argument-mismatch) against the oracle .mod.
module qcm_ref_bridge
  use iso_c_binding
  use ocpcomm4
  use swcomm2
  use swcomm3
  use swcomm4
  use m_genarr
  use m_parall
  use SwanQCM
  implicit none
  integer, parameter :: nulu = 77
  logical, save      :: opened = .false.
  external :: cfft2i, cfft2f, cfft2b
  real     :: SVALQI
  external :: SVALQI

contains

  subroutine qcmref_init() bind(c, name='qcmref_init')
    if ( .not. opened ) then
       open (unit=nulu, file='/dev/null', form='formatted', action='write')
       opened = .true.
    endif
    PRINTF = nulu
    PRTEST = nulu
    SCREEN = nulu
    LTRACE = .false.
    ITEST  = 0
    MAXERR = 99
    LEVERR = 0
    IAMMASTER = .true.
    MXF = 1
    MYF = 1
  end subroutine qcmref_init

  function qcmref_leverr() result(lev) bind(c, name='qcmref_leverr')
    integer(c_int) :: lev
    lev = LEVERR
    LEVERR = 0
  end function qcmref_leverr

  ! scalar case state; index layout mirrored by tests/qcm/qcm_ref.h
  subroutine qcmref_set_case(ip, rp) bind(c, name='qcmref_set_case')
    integer(c_int), intent(in) :: ip(64)
    real(c_float) , intent(in) :: rp(64)
    MDC    = ip(1)
    MSC    = ip(2)
    MXC    = ip(3)
    MYC    = ip(4)
    MCGRD  = ip(5)
    PROPSL = ip(6)
    OPTG   = ip(7)
    IGEN   = ip(8)
    IQCM   = ip(9)
    ISURF  = ip(10)
    IFRSRF = ip(11)
    ICUR   = ip(12)
    TESTFL = ip(13) /= 0
    NPTST  = ip(14)
    IPTST  = ip(15)
    mkxc   = ip(16)
    mkyc   = ip(17)
    ncoz   = ip(18)
    mxd    = ip(19)
    myd    = ip(20)
    lensav = ip(21)
    lensvd = ip(22)
    lenwft = ip(23)
    lenwfd = ip(24)
    MXCGL  = ip(25)
    MYCGL  = ip(26)
    MCGRDGL = ip(27)
    VARWLV = ip(28) /= 0
    FULCIR = ip(29) /= 0
    NBGRPT = ip(30)
    KCGRD(1:5) = ip(31:35)
    IXCGRD(1) = ip(36)
    IYCGRD(1) = ip(37)
    GRAV   = rp(1)
    DEPMIN = rp(2)
    FRINTF = rp(3)
    DDIR   = rp(4)
    PI     = rp(5)
    PI2    = rp(6)
    WLEV   = rp(7)
    COSVC  = rp(8)
    SINVC  = rp(9)
    PNUMS(18) = rp(10)
    XPC    = rp(11)
    YPC    = rp(12)
    COSPC  = rp(13)
    SINPC  = rp(14)
    DX     = rp(15)
    DY     = rp(16)
    PSURF(1) = rp(17)
    PNUMS(2) = rp(18)
    PSCAT(1:7) = rp(19:25)
  end subroutine qcmref_set_case

  ! SwanQCM wave-number axes / coherent region / lag grids (sizes from the current case state)
  subroutine qcmref_set_axes(kx_, ky_, xpsc_, xpd_, ypd_, kxd_, kyd_) bind(c, name='qcmref_set_axes')
    real(c_float), intent(in) :: kx_(mkxc), ky_(mkyc), xpsc_(ncoz)
    real(c_float), intent(in) :: xpd_(mxd), ypd_(myd), kxd_(mxd), kyd_(myd)
    call free_axes()
    allocate (kx(mkxc), ky(mkyc), xpsc(ncoz), xpd(mxd), ypd(myd), kxd(mxd), kyd(myd))
    kx = kx_
    ky = ky_
    xpsc = xpsc_
    xpd = xpd_
    ypd = ypd_
    kxd = kxd_
    kyd = kyd_
  end subroutine qcmref_set_axes

  subroutine free_axes()
    if ( allocated(kx)   ) deallocate(kx)
    if ( allocated(ky)   ) deallocate(ky)
    if ( allocated(xpsc) ) deallocate(xpsc)
    if ( allocated(xpd)  ) deallocate(xpd)
    if ( allocated(ypd)  ) deallocate(ypd)
    if ( allocated(kxd)  ) deallocate(kxd)
    if ( allocated(kyd)  ) deallocate(kyd)
  end subroutine free_axes

  subroutine qcmref_set_grid(xcg, ycg) bind(c, name='qcmref_set_grid')
    real(c_float), intent(in) :: xcg(MXC,MYC), ycg(MXC,MYC)
    if ( allocated(XCGRID) ) deallocate(XCGRID)
    if ( allocated(YCGRID) ) deallocate(YCGRID)
    allocate (XCGRID(MXC,MYC), YCGRID(MXC,MYC))
    XCGRID = xcg
    YCGRID = ycg
  end subroutine qcmref_set_grid

  subroutine qcmref_set_spcsig(spcsig_) bind(c, name='qcmref_set_spcsig')
    real(c_float), intent(in) :: spcsig_(MSC)
    if ( allocated(SPCSIG) ) deallocate(SPCSIG)
    allocate (SPCSIG(MSC))
    SPCSIG = spcsig_
  end subroutine qcmref_set_spcsig

  ! input grid igrid (1 DEPTH, 2 UXB, 3 UYB, 7 WLEVL): IGTYPE, MXG, MYG and XPG YPG COSPG SINPG DXG DYG EXCFLD
  subroutine qcmref_set_ingrid(igrid, igt, mxg_, myg_, gp, arr) bind(c, name='qcmref_set_ingrid')
    integer(c_int), value      :: igrid, igt, mxg_, myg_
    real(c_float) , intent(in) :: gp(7), arr(mxg_*myg_)
    IGTYPE(igrid) = igt
    MXG(igrid) = mxg_
    MYG(igrid) = myg_
    XPG(igrid) = gp(1)
    YPG(igrid) = gp(2)
    COSPG(igrid) = gp(3)
    SINPG(igrid) = gp(4)
    DXG(igrid) = gp(5)
    DYG(igrid) = gp(6)
    EXCFLD(igrid) = gp(7)
    STAGX(igrid) = 0.
    STAGY(igrid) = 0.
    select case (igrid)
    case (1)
       if ( allocated(DEPTH) ) deallocate(DEPTH)
       allocate (DEPTH(mxg_*myg_))
       DEPTH = arr
    case (2)
       if ( allocated(UXB) ) deallocate(UXB)
       allocate (UXB(mxg_*myg_))
       UXB = arr
    case (3)
       if ( allocated(UYB) ) deallocate(UYB)
       allocate (UYB(mxg_*myg_))
       UYB = arr
    case (7)
       if ( allocated(WLEVL) ) deallocate(WLEVL)
       allocate (WLEVL(mxg_*myg_))
       WLEVL = arr
    end select
  end subroutine qcmref_set_ingrid

  ! global grid table KGRPGL(MXCGL,MYCGL) and the previous-iteration bulk dissipation DISBK0(MCGRDGL); DISBK1(MCGRD)
  subroutine qcmref_set_global(kg, d0, d1) bind(c, name='qcmref_set_global')
    integer(c_int), intent(in) :: kg(MXCGL,MYCGL)
    real(c_float) , intent(in) :: d0(MCGRDGL), d1(MCGRD)
    if ( allocated(KGRPGL) ) deallocate(KGRPGL)
    allocate (KGRPGL(MXCGL,MYCGL))
    KGRPGL = kg
    if ( allocated(disbk0) ) deallocate(disbk0)
    if ( allocated(disbk1) ) deallocate(disbk1)
    allocate (disbk0(MCGRDGL), disbk1(MCGRD))
    disbk0 = d0
    disbk1 = d1
  end subroutine qcmref_set_global

  subroutine qcmref_get_disbk1(d1) bind(c, name='qcmref_get_disbk1')
    real(c_float), intent(out) :: d1(MCGRD)
    d1 = disbk1
  end subroutine qcmref_get_disbk1

  ! ---------------------------------------------------------------- FFTPACK 5.1 / tukeywin / SVALQI
  subroutine qcmref_cfft2i(l, m, wsave, lensav_, ier) bind(c, name='qcmref_cfft2i')
    integer(c_int), value         :: l, m, lensav_
    real(c_double), intent(inout) :: wsave(lensav_)
    integer(c_int), intent(out)   :: ier
    call cfft2i ( l, m, wsave, lensav_, ier )
  end subroutine qcmref_cfft2i

  subroutine qcmref_cfft2(dir, ldim, l, m, c, wsave, lensav_, work, lenwrk, ier) bind(c, name='qcmref_cfft2')
    integer(c_int), value         :: dir, ldim, l, m, lensav_, lenwrk
    real(c_double), intent(inout) :: c(2*ldim*m), wsave(lensav_), work(lenwrk)
    integer(c_int), intent(out)   :: ier
    if ( dir > 0 ) then
       call cfft2f ( ldim, l, m, c, wsave, lensav_, work, lenwrk, ier )
    else
       call cfft2b ( ldim, l, m, c, wsave, lensav_, work, lenwrk, ier )
    endif
  end subroutine qcmref_cfft2

  subroutine qcmref_tukeywin(a, n) bind(c, name='qcmref_tukeywin')
    integer(c_int), value         :: n
    real(c_double), intent(inout) :: a(n,n)
    call tukeywin ( a, n )
  end subroutine qcmref_tukeywin

  function qcmref_svalqi(x, y, igrid, zero) result(v) bind(c, name='qcmref_svalqi')
    real(c_float) , value :: x, y
    integer(c_int), value :: igrid, zero
    real(c_float) :: v
    select case (igrid)
    case (1)
       v = SVALQI ( x, y, 1, DEPTH, zero, IXCGRD(1), IYCGRD(1) )
    case (2)
       v = SVALQI ( x, y, 2, UXB, zero, IXCGRD(1), IYCGRD(1) )
    case (3)
       v = SVALQI ( x, y, 3, UYB, zero, IXCGRD(1), IYCGRD(1) )
    case default
       v = SVALQI ( x, y, 7, WLEVL, zero, IXCGRD(1), IYCGRD(1) )
    end select
  end function qcmref_svalqi

  ! ---------------------------------------------------------------- SwanQCM routines (verbatim)
  subroutine qcmref_swqcdft(sigft, cgft, dep2, kwave, cgo, cft, rft, sft, wft, wsave) bind(c, name='qcmref_swqcdft')
    real(c_float)  , intent(inout) :: sigft(ncoz,ncoz,MSC), cgft(ncoz,ncoz,MSC)
    real(c_float)  , intent(in)    :: dep2(MCGRD), kwave(MSC), cgo(MSC)
    complex(c_double_complex), intent(inout) :: cft(ncoz,ncoz)
    real(c_double) , intent(inout) :: rft(ncoz,ncoz), sft(ncoz,ncoz), wft(lenwft), wsave(lensav)
    call SWQCDFT ( sigft, cgft, dep2, kwave, cgo, cft, rft, sft, wft, wsave )
  end subroutine qcmref_swqcdft

  subroutine qcmref_swqcuft(uxft, uyft, dep2, ux2, uy2, cft, rft, sft, wft, wsave) bind(c, name='qcmref_swqcuft')
    complex(c_float_complex), intent(inout) :: uxft(ncoz,ncoz), uyft(ncoz,ncoz)
    real(c_float)  , intent(in)    :: dep2(MCGRD), ux2(MCGRD), uy2(MCGRD)
    complex(c_double_complex), intent(inout) :: cft(ncoz,ncoz)
    real(c_double) , intent(inout) :: rft(ncoz,ncoz), sft(ncoz,ncoz), wft(lenwft), wsave(lensav)
    call SWQCUFT ( uxft, uyft, dep2, ux2, uy2, cft, rft, sft, wft, wsave )
  end subroutine qcmref_swqcuft

  subroutine qcmref_swqcwig(W, dwdx, dwdy, ac2_, dep2, rdx, rdy, spcdir_, spcsig_) bind(c, name='qcmref_swqcwig')
    real(c_float), intent(inout) :: W(mkyc,mkxc,5), dwdx(mkyc,mkxc), dwdy(mkyc,mkxc)
    real(c_float), intent(in)    :: ac2_(MDC,MSC,MCGRD), dep2(MCGRD), rdx(2), rdy(2), spcdir_(MDC,6), spcsig_(MSC)
    call SWQCWIG ( W, dwdx, dwdy, ac2_, dep2, rdx, rdy, spcdir_, spcsig_ )
  end subroutine qcmref_swqcwig

  subroutine qcmref_swqcscat(memqcm, W, dwdx, dwdy, sigft, cgft, uxft, uyft, dep2, kwave, cgo, spcdir_, spcsig_) &
       bind(c, name='qcmref_swqcscat')
    real(c_float), intent(inout) :: memqcm(MDC,MSC,MCGRD)
    real(c_float), intent(in)    :: W(mkyc,mkxc), dwdx(mkyc,mkxc), dwdy(mkyc,mkxc)
    real(c_float), intent(in)    :: sigft(ncoz,ncoz,MSC), cgft(ncoz,ncoz,MSC)
    complex(c_float_complex), intent(in) :: uxft(ncoz,ncoz), uyft(ncoz,ncoz)
    real(c_float), intent(in)    :: dep2(MCGRD), kwave(MSC,MICMAX), cgo(MSC,MICMAX), spcdir_(MDC,6), spcsig_(MSC)
    call SWQCSCAT ( memqcm, W, dwdx, dwdy, sigft, cgft, uxft, uyft, dep2, kwave, cgo, spcdir_, spcsig_ )
  end subroutine qcmref_swqcscat

  subroutine qcmref_swqcsurf(memqcb, ac2_, dep2, cfd, wfd, wsavd, kwave, cgo, spcdir_, spcsig_) &
       bind(c, name='qcmref_swqcsurf')
    real(c_float), intent(inout) :: memqcb(MDC,MSC,MCGRD)
    real(c_float), intent(in)    :: ac2_(MDC,MSC,MCGRD), dep2(MCGRD)
    complex(c_double_complex), intent(inout) :: cfd(myd,mxd)
    real(c_double), intent(inout) :: wfd(lenwfd), wsavd(lensvd)
    real(c_float), intent(in)    :: kwave(MSC,MICMAX), cgo(MSC,MICMAX), spcdir_(MDC,6), spcsig_(MSC)
    call SWQCSURF ( memqcb, ac2_, dep2, cfd, wfd, wsavd, kwave, cgo, spcdir_, spcsig_ )
  end subroutine qcmref_swqcsurf

  subroutine qcmref_filqcm(imatra, idcmin, idcmax, isstop, memqcm, memqcb, plqcs, plwbrk, redc0, dissc0) &
       bind(c, name='qcmref_filqcm')
    real(c_float) , intent(inout) :: imatra(MDC,MSC)
    integer(c_int), intent(in)    :: idcmin(MSC), idcmax(MSC)
    integer(c_int), value         :: isstop
    real(c_float) , intent(in)    :: memqcm(MDC,MSC,MCGRD), memqcb(MDC,MSC,MCGRD)
    real(c_float) , intent(inout) :: plqcs(MDC,MSC,NPTST), plwbrk(MDC,MSC,NPTST)
    real(c_float) , intent(inout) :: redc0(MDC,MSC,MREDS), dissc0(MDC,MSC,MDISP)
    call FILQCM ( imatra, idcmin, idcmax, isstop, memqcm, memqcb, plqcs, plwbrk, redc0, dissc0 )
  end subroutine qcmref_filqcm

  subroutine qcmref_qcsource(imatra, imatda, iter, ac2_, dep2, ux2, uy2, swpdir, ix, iy, rdx, rdy, kwave, cgo,  &
                             sigft, cgft, uxft, uyft, memqcm, memqcb, plqcs, plwbrk, dissc0, dissc1, genc0,     &
                             genc1, redc0, redc1, spcsig_, spcdir_, idcmin, idcmax, isstop, sc, cft, rft, sft,  &
                             wft, wsave, cfd, wfd, wsavd) bind(c, name='qcmref_qcsource')
    real(c_float) , intent(inout) :: imatra(MDC,MSC), imatda(MDC,MSC)
    integer(c_int), value         :: iter, swpdir, ix, iy, isstop
    real(c_float) , intent(in)    :: ac2_(MDC,MSC,MCGRD), dep2(MCGRD), ux2(MCGRD), uy2(MCGRD), rdx(2), rdy(2)
    real(c_float) , intent(in)    :: kwave(MSC,MICMAX), cgo(MSC,MICMAX)
    real(c_float) , intent(inout) :: sigft(ncoz,ncoz,MSC), cgft(ncoz,ncoz,MSC)
    complex(c_float_complex), intent(inout) :: uxft(ncoz,ncoz), uyft(ncoz,ncoz)
    real(c_float) , intent(inout) :: memqcm(MDC,MSC,MCGRD), memqcb(MDC,MSC,MCGRD)
    real(c_float) , intent(inout) :: plqcs(MDC,MSC,NPTST), plwbrk(MDC,MSC,NPTST)
    real(c_float) , intent(inout) :: dissc0(MDC,MSC,MDISP), dissc1(MDC,MSC,MDISP)
    real(c_float) , intent(inout) :: genc0(MDC,MSC,MGENR), genc1(MDC,MSC,MGENR)
    real(c_float) , intent(inout) :: redc0(MDC,MSC,MREDS), redc1(MDC,MSC,MREDS)
    real(c_float) , intent(in)    :: spcsig_(MSC), spcdir_(MDC,6)
    integer(c_int), intent(in)    :: idcmin(MSC), idcmax(MSC)
    real(c_float) , intent(in)    :: sc(6)  ! ETOT HM QB SMEBRK KTETA KMESPC
    complex(c_double_complex), intent(inout) :: cft(ncoz,ncoz), cfd(myd,mxd)
    real(c_double), intent(inout) :: rft(ncoz,ncoz), sft(ncoz,ncoz), wft(lenwft), wsave(lensav)
    real(c_double), intent(inout) :: wfd(lenwfd), wsavd(lensvd)
    call QCSOURCE ( imatra, imatda, iter, ac2_, dep2, ux2, uy2, swpdir, ix, iy, rdx, rdy, kwave, cgo,         &
                    sigft, cgft, uxft, uyft, memqcm, memqcb, plqcs, plwbrk, dissc0, dissc1, genc0, genc1,     &
                    redc0, redc1, spcsig_, spcdir_, idcmin, idcmax, isstop, spcdir_(1,2), spcdir_(1,3),        &
                    sc(1), sc(2), sc(3), sc(4), sc(5), sc(6), cft, rft, sft, wft, wsave, cfd, wfd, wsavd )
  end subroutine qcmref_qcsource

  ! SWQCINIT: AC2, SPCSIG, SPCDIR module arrays + BGRIDP/COMPDA(:,JDP2) arguments; SwanQCM arrays re-allocated by it
  subroutine qcmref_swqcinit(bgridp, dep2, ac2_, spcsig_, spcdir_) bind(c, name='qcmref_swqcinit')
    integer(c_int), intent(in) :: bgridp(6*max(NBGRPT,1))
    real(c_float) , intent(in) :: dep2(MCGRD), ac2_(MDC,MSC,MCGRD), spcsig_(MSC), spcdir_(MDC,6)
    if ( allocated(AC2)    ) deallocate(AC2)
    if ( allocated(SPCSIG) ) deallocate(SPCSIG)
    if ( allocated(SPCDIR) ) deallocate(SPCDIR)
    allocate (AC2(MDC,MSC,MCGRD), SPCSIG(MSC), SPCDIR(MDC,6))
    AC2 = ac2_
    SPCSIG = spcsig_
    SPCDIR = spcdir_
    call free_axes()
    if ( allocated(disbk0) ) deallocate(disbk0)
    if ( allocated(disbk1) ) deallocate(disbk1)
    MCGRDGL = MCGRD
    NPTST = 0
    JDP2 = 1
    call SWQCINIT ( bgridp, dep2 )
  end subroutine qcmref_swqcinit

  ! SWQCINIT results: io(1:10) = mkxc mkyc ncoz mxd myd lensav lensvd lenwft lenwfd leverr; ro(1) = PNUMS(2)
  subroutine qcmref_get_init(io, ro) bind(c, name='qcmref_get_init')
    integer(c_int), intent(out) :: io(10)
    real(c_float) , intent(out) :: ro(1)
    io(1) = mkxc
    io(2) = mkyc
    io(3) = ncoz
    io(4) = mxd
    io(5) = myd
    io(6) = lensav
    io(7) = lensvd
    io(8) = lenwft
    io(9) = lenwfd
    io(10) = LEVERR
    ro(1) = PNUMS(2)
  end subroutine qcmref_get_init

  subroutine qcmref_get_axes(kx_, ky_, xpsc_, xpd_, ypd_, kxd_, kyd_) bind(c, name='qcmref_get_axes')
    real(c_float), intent(out) :: kx_(mkxc), ky_(mkyc), xpsc_(ncoz), xpd_(mxd), ypd_(myd), kxd_(mxd), kyd_(myd)
    kx_ = kx
    ky_ = ky
    xpsc_ = xpsc
    if ( allocated(xpd) ) then
       xpd_ = xpd
       ypd_ = ypd
       kxd_ = kxd
       kyd_ = kyd
    endif
  end subroutine qcmref_get_axes

end module qcm_ref_bridge
