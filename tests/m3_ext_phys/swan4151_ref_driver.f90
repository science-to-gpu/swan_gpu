! Verbatim SWAN 41.51 Fortran reference driver for lane m3-ext-phys-pack.
!
! Links DIRECTLY against the compiled pristine serial SWAN 41.51 object files
! (swancom2.o, swancom3.o, swancom4.o, swmod1.o, swmod2.o, swanser.o, ...)
! produced by the pinned serial oracle build (zero re-transcription!).
!
! Usage:
!   swan4151_ref_driver <inputs.bin> <ref_outputs.bin>
!
! Reads exact binary IEEE-754 inputs dumped by test_ext_phys_cpu --dump-inputs,
! calls the actual compiled SWAN 41.51 subroutines on those inputs, and writes
! exact binary IEEE-754 float32/int32 outputs for 0-bit-diff verification on
! BOTH CPU and CUDA.
PROGRAM swan4151_ref_driver
  USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INT32_T, C_FLOAT
  USE OCPCOMM4
  USE SWCOMM2
  USE SWCOMM3
  USE SWCOMM4
  USE M_WCAP
  USE M_SNL3
  USE M_SNL4
  IMPLICIT NONE

  INTEGER(C_INT32_T), PARAMETER :: K_IN_MAGIC  = INT(Z'53574733', C_INT32_T)
  INTEGER(C_INT32_T), PARAMETER :: K_OUT_MAGIC = INT(Z'53574734', C_INT32_T)
  INTEGER, PARAMETER :: NMDC = 36
  INTEGER, PARAMETER :: NMSC = 25
  INTEGER, PARAMETER :: NMCGRD = 4
  INTEGER, PARAMETER :: NBIN = NMDC * NMSC
  INTEGER, PARAMETER :: NPAIR = NMSC * (3 * NMSC - 1) / 2
  INTEGER, PARAMETER :: NSW4HF = 8

  CHARACTER(LEN=512) :: in_path, out_path
  INTEGER :: narg, uin, uout, ios, i, j, is, id, iddum, itrf, naf
  INTEGER(C_INT32_T) :: magic, mdc_in, msc_in
  INTEGER(C_INT32_T) :: idwmin, idwmax
  INTEGER(C_INT32_T) :: f_idcmin(NMSC), f_idcmax(NMSC)
  INTEGER(C_INT32_T) :: s_idcmin(NMSC), s_idcmax(NMSC)
  INTEGER(C_INT32_T) :: idcmin_full(NMSC), idcmax_full(NMSC)

  ! Deep-water fixture (fix) inputs
  REAL(C_FLOAT) :: f_spcsig(NMSC), f_th(NMDC), f_cos(NMDC), f_sin(NMDC)
  REAL(C_FLOAT) :: f_kw1(NMSC), f_cg1(NMSC)
  REAL(C_FLOAT) :: f_ac2(NMDC, NMSC), f_cas1(NMDC, NMSC)
  REAL(C_FLOAT) :: f_ddir, f_xis, f_frintf, f_frinth, f_dep
  REAL(C_FLOAT) :: f_etot, f_etot2, f_etot4, f_actot, f_edrk
  REAL(C_FLOAT) :: f_km_wam, f_sigm10, f_sigm_wam, f_smebrk

  ! Shallow breaking fixture (sfix) inputs
  REAL(C_FLOAT) :: s_spcsig(NMSC), s_th(NMDC), s_cos(NMDC), s_sin(NMDC)
  REAL(C_FLOAT) :: s_kw1(NMSC), s_cg1(NMSC)
  REAL(C_FLOAT) :: s_ac2(NMDC, NMSC), s_cas1(NMDC, NMSC)
  REAL(C_FLOAT) :: s_ddir, s_xis, s_frintf, s_frinth, s_dep
  REAL(C_FLOAT) :: s_etot, s_etot2, s_etot4, s_actot, s_edrk
  REAL(C_FLOAT) :: s_km_wam, s_sigm10, s_sigm_wam, s_smebrk

  ! Shared test scalars
  REAL(C_FLOAT) :: wind10_in, ufric0_in, thetaw_in
  REAL(C_FLOAT) :: bot1_in, bot2_in, bot3_in
  REAL(C_FLOAT) :: rdx1_in, rdx2_in, rdy1_in, rdy2_in
  REAL(C_FLOAT) :: km_tanh_in, etot_tanh_in

  ! HF-tail active SWIND4 stress fixture (hfix) + 8-point Newton sweep
  REAL(C_FLOAT) :: h_spcsig(NMSC), h_th(NMDC), h_cos(NMDC), h_sin(NMDC)
  REAL(C_FLOAT) :: h_kw1(NMSC), h_cg1(NMSC)
  REAL(C_FLOAT) :: h_ac2(NMDC, NMSC), h_cas1(NMDC, NMSC)
  INTEGER(C_INT32_T) :: h_idcmin(NMSC), h_idcmax(NMSC), h_idwmin, h_idwmax
  REAL(C_FLOAT) :: h_ddir, h_xis, h_frintf, h_frinth, h_dep
  REAL(C_FLOAT) :: h_etot, h_etot2, h_etot4, h_actot, h_edrk
  REAL(C_FLOAT) :: h_km_wam, h_sigm10, h_sigm_wam, h_smebrk
  REAL(C_FLOAT) :: h_thetaw, sw4_w10(NSW4HF), sw4_uf0(NSW4HF)
  INTEGER :: k_hf

  ! SWAN subroutine work arrays
  REAL :: spcdir(NMDC, 6)
  REAL :: ac2(NMDC, NMSC, NMCGRD)
  REAL :: dep2(NMCGRD), botlv(NMCGRD)
  REAL :: kwave(NMSC, MICMAX), cgo(NMSC, MICMAX), cas(NMDC, NMSC, MICMAX)
  REAL :: rdx(MICMAX), rdy(MICMAX)
  REAL :: imatra(NMDC, NMSC), imatda(NMDC, NMSC)
  REAL :: genc0(NMDC, NMSC, MGENR), genc1(NMDC, NMSC, MGENR)
  REAL :: dissc0(NMDC, NMSC, MDISP), dissc1(NMDC, NMSC, MDISP)
  REAL :: redc0(NMDC, NMSC, MREDS), redc1(NMDC, NMSC, MREDS)
  REAL :: plwnds(NMDC, NMSC, 1), plwndd(NMDC, NMSC, 1)
  REAL :: plwcap(NMDC, NMSC, 1), plwbrk(NMDC, NMSC, 1)
  REAL :: plnl4s(NMDC, NMSC, 1), plnl4d(NMDC, NMSC, 1), pltri(NMDC, NMSC, 1)
  REAL :: alimw(NMDC, NMSC)
  LOGICAL :: groww(NMDC, NMSC), anywnd(NMDC)
  REAL :: ustar(NMCGRD), zelen(NMCGRD), tauwv(NMCGRD)
  REAL :: ursell(NMCGRD), biphas(NMCGRD)
  REAL :: memnl4(NMDC, NMSC, NMCGRD)

  ! Scalars for wind/surf/nl calls
  REAL :: etotw, fpm, ufric_cur, brcoef, brcoef_neg, kteta, hm, qbloc, disbk
  REAL :: xis_f4, snlc1, dal1, dal2, dal3, fachfr
  INTEGER :: wwint(24)
  REAL :: wwawg(8), wwswg(8)
  REAL, ALLOCATABLE :: ue(:,:), sa1(:,:), sa2(:,:), sfnl(:,:), dsnl(:,:)
  REAL, ALLOCATABLE :: da1c(:,:), da1p(:,:), da1m(:,:), da2c(:,:), da2p(:,:), da2m(:,:)
  REAL, ALLOCATABLE :: qtl1(:,:), qtl2(:,:)
  REAL(C_FLOAT) :: tc_r(4), tc_s(4), rr, ss
  REAL(C_FLOAT) :: sc4(4), sc3(3)
  INTEGER(C_INT32_T) :: wwint_i32(24), q1_is3_i32(NPAIR), m4mi_i32, m4ma_i32

  narg = COMMAND_ARGUMENT_COUNT()
  IF (narg /= 2) THEN
    WRITE (*, '(A)') 'Usage: swan4151_ref_driver <inputs.bin> <ref_outputs.bin>'
    STOP 2
  END IF
  CALL GET_COMMAND_ARGUMENT(1, in_path)
  CALL GET_COMMAND_ARGUMENT(2, out_path)

  ! -----------------------------------------------------------------------
  ! 1. Read exact IEEE-754 binary inputs from test_ext_phys_cpu --dump-inputs
  ! -----------------------------------------------------------------------
  uin = 41
  OPEN(UNIT=uin, FILE=TRIM(in_path), ACCESS='STREAM', FORM='UNFORMATTED', &
       STATUS='OLD', ACTION='READ', IOSTAT=ios)
  IF (ios /= 0) THEN
    WRITE (*, '(A,A)') 'Failed to open input file: ', TRIM(in_path)
    STOP 3
  END IF

  READ(uin) magic, mdc_in, msc_in
  IF (magic /= K_IN_MAGIC .OR. mdc_in /= NMDC .OR. msc_in /= NMSC) THEN
    WRITE (*, '(A,3I12)') 'Header mismatch: ', magic, mdc_in, msc_in
    STOP 4
  END IF

  ! fix
  READ(uin) f_spcsig, f_th, f_cos, f_sin, f_kw1, f_cg1, f_ac2, f_cas1
  READ(uin) f_idcmin, f_idcmax
  READ(uin) f_ddir, f_xis, f_frintf, f_frinth, f_dep, &
            f_etot, f_etot2, f_etot4, f_actot, f_edrk, &
            f_km_wam, f_sigm10, f_sigm_wam, f_smebrk

  ! sfix
  READ(uin) s_spcsig, s_th, s_cos, s_sin, s_kw1, s_cg1, s_ac2, s_cas1
  READ(uin) s_idcmin, s_idcmax
  READ(uin) s_ddir, s_xis, s_frintf, s_frinth, s_dep, &
            s_etot, s_etot2, s_etot4, s_actot, s_edrk, &
            s_km_wam, s_sigm10, s_sigm_wam, s_smebrk

  ! shared test scalars
  READ(uin) wind10_in, ufric0_in, thetaw_in, idwmin, idwmax, &
            bot1_in, bot2_in, bot3_in, rdx1_in, rdx2_in, rdy1_in, rdy2_in, &
            km_tanh_in, etot_tanh_in

  ! hfix (SWIND4 HF-tail + 8-point Newton stress)
  READ(uin) h_spcsig, h_th, h_cos, h_sin, h_kw1, h_cg1, h_ac2, h_cas1
  READ(uin) h_idcmin, h_idcmax
  READ(uin) h_ddir, h_xis, h_frintf, h_frinth, h_dep, &
            h_etot, h_etot2, h_etot4, h_actot, h_edrk, &
            h_km_wam, h_sigm10, h_sigm_wam, h_smebrk
  READ(uin) h_thetaw, h_idwmin, h_idwmax, sw4_w10, sw4_uf0
  CLOSE(uin)

  ! -----------------------------------------------------------------------
  ! 2. Initialize SWAN 41.51 global modules (SWCOMM2/3/4, OCPCOMM4, M_WCAP)
  ! -----------------------------------------------------------------------
  LTRACE = .FALSE.
  TESTFL = .FALSE.
  ITEST  = 0
  NPTST  = 1
  IPTST  = 1
  PRINTF = 6
  PRTEST = 6

  PI     = 3.14159265358979323846
  PI2    = 6.28318530717958647692
  GRAV   = 9.81
  RHO    = 1025.0
  DEPMIN = 0.05

  MDC    = NMDC
  MSC    = NMSC
  MCGRD  = NMCGRD
  MXC    = 20
  MYC    = 15
  OPTG   = 1
  KSPHER = 0
  FULCIR = .TRUE.
  BNAUT  = .FALSE.
  ONED   = .FALSE.
  NSTATC = 0
  ICOND  = 0
  ICEWIND = 0.0
  ICUR   = 0
  IWCCUR = 0
  IFRSRF = 0
  IDISRF = 0
  IGEN   = 3

  KCGRD(:) = 1
  KCGRD(1) = 2
  KCGRD(2) = 3
  KCGRD(3) = 4
  IXCGRD(:) = 5
  IYCGRD(:) = 5

  PWTAIL(:) = 0.0
  PWTAIL(1) = 5.0
  PWTAIL(6) = 0.25

  PWIND(:)  = 0.0
  PWIND(1)  = 188.0
  PWIND(2)  = 0.59
  PWIND(3)  = 0.12
  PWIND(4)  = 250.0
  PWIND(5)  = 0.0023
  PWIND(6)  = -0.223
  PWIND(7)  = 0.0
  PWIND(8)  = -0.56
  PWIND(9)  = 1.28 / 1025.0
  PWIND(10) = 0.0036
  PWIND(11) = 0.00123
  PWIND(12) = 1.0
  PWIND(13) = 0.13
  PWIND(14) = 0.01
  PWIND(15) = 0.41
  PWIND(16) = 1.28
  PWIND(17) = 1025.0
  PWIND(31) = 0.0

  ! ANYWND mask from [idwmin, idwmax] matching WINDP1
  anywnd(:) = .FALSE.
  DO iddum = idwmin, idwmax
    id = MOD(iddum - 1 + MDC, MDC) + 1
    anywnd(id) = .TRUE.
  END DO

  idcmin_full(:) = 1
  idcmax_full(:) = NMDC

  uout = 42
  OPEN(UNIT=uout, FILE=TRIM(out_path), ACCESS='STREAM', FORM='UNFORMATTED', &
       STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios)
  IF (ios /= 0) THEN
    WRITE (*, '(A,A)') 'Failed to open output file: ', TRIM(out_path)
    STOP 5
  END IF
  WRITE(uout) K_OUT_MAGIC, INT(NMDC, C_INT32_T), INT(NMSC, C_INT32_T)

  ! =======================================================================
  ! Load deep-water fixture (fix) into SWAN arrays
  ! =======================================================================
  DDIR   = f_ddir
  FRINTF = f_frintf
  FRINTH = f_frinth
  spcdir(:,:) = 0.0
  spcdir(:,1) = f_th(:)
  spcdir(:,2) = f_cos(:)
  spcdir(:,3) = f_sin(:)
  ac2(:,:,:) = 0.0
  ac2(:,:,2) = f_ac2(:,:)
  dep2(:)    = f_dep
  kwave(:,:) = 0.0
  kwave(:,1) = f_kw1(:)
  cgo(:,:)   = 0.0
  cgo(:,1)   = f_cg1(:)
  cas(:,:,:) = 0.0
  cas(:,:,1) = f_cas1(:,:)

  ! -----------------------------------------------------------------------
  ! BLOCK 1 & 2: WNDPAR IWIND=1 (GEN1) & IWIND=2 (GEN2)
  ! -----------------------------------------------------------------------
  DO i = 1, 2
    IWIND = i
    IWCAP = 0
    IGEN  = 3
    PWIND(31) = 0.0
    imatra = 0.0; imatda = 0.0; genc0 = 0.0; genc1 = 0.0
    etotw = 0.0
    CALL WNDPAR(NMSC, idwmin, idwmax, f_idcmin, f_idcmax, &
                dep2, wind10_in, genc0, genc1, &
                thetaw_in, ac2, kwave, imatra, imatda, &
                f_spcsig, cgo, alimw, groww, etotw, &
                plwnds, plwndd, spcdir, 2, 0.0)
    WRITE(uout) imatra, imatda, genc0(:,:,1), genc1(:,:,1)
  END DO

  ! -----------------------------------------------------------------------
  ! BLOCK 3 & 4: SWIND0 + SWIND3 (IWIND=3, PWIND(31)=0.0015, AICELOC=0.0 & 0.4)
  ! -----------------------------------------------------------------------
  IWIND = 3
  IWCAP = 1
  PWIND(31) = 0.0015
  DO i = 1, 2
    imatra = 0.0; genc0 = 0.0
    fpm = GRAV / (28.0 * ufric0_in)
    IF (i == 1) THEN
      CALL SWIND0(f_idcmin, f_idcmax, NMSC, f_spcsig, thetaw_in, anywnd, &
                  ufric0_in, fpm, plwnds, imatra, spcdir, genc0, kwave, 0.0)
      CALL SWIND3(f_spcsig, thetaw_in, kwave, imatra, genc0, f_idcmin, f_idcmax, &
                  ac2, ufric0_in, fpm, plwnds, NMSC, spcdir, anywnd, 0.0)
    ELSE
      CALL SWIND0(f_idcmin, f_idcmax, NMSC, f_spcsig, thetaw_in, anywnd, &
                  ufric0_in, fpm, plwnds, imatra, spcdir, genc0, kwave, 0.4)
      CALL SWIND3(f_spcsig, thetaw_in, kwave, imatra, genc0, f_idcmin, f_idcmax, &
                  ac2, ufric0_in, fpm, plwnds, NMSC, spcdir, anywnd, 0.4)
    END IF
    WRITE(uout) imatra, genc0(:,:,1)
  END DO

  ! -----------------------------------------------------------------------
  ! BLOCK 5 & 6: SWIND4 (IWIND=4 Janssen WAM4): init (ITER=2) & iter (ITER=3)
  ! -----------------------------------------------------------------------
  IWIND = 4
  IWCAP = 2
  PWIND(31) = 0.0
  ustar(:) = ufric0_in
  zelen(:) = 0.0
  tauwv(:) = 0.0
  ufric_cur = ufric0_in
  imatra = 0.0; genc0 = 0.0
  CALL SWIND4(idwmin, idwmax, f_spcsig, wind10_in, thetaw_in, f_xis, f_ddir, &
              kwave, imatra, genc0, f_idcmin, f_idcmax, ac2, ufric_cur, plwnds, &
              NMSC, 2, ustar, zelen, spcdir, anywnd, 1, tauwv, 0.0)
  sc4 = (/ ustar(2), zelen(2), tauwv(2), ufric_cur /)
  WRITE(uout) imatra, genc0(:,:,1), sc4

  imatra = 0.0; genc0 = 0.0
  ufric_cur = ufric0_in
  CALL SWIND4(idwmin, idwmax, f_spcsig, wind10_in, thetaw_in, f_xis, f_ddir, &
              kwave, imatra, genc0, f_idcmin, f_idcmax, ac2, ufric_cur, plwnds, &
              NMSC, 3, ustar, zelen, spcdir, anywnd, 1, tauwv, 0.0)
  sc4 = (/ ustar(2), zelen(2), tauwv(2), ufric_cur /)
  WRITE(uout) imatra, genc0(:,:,1), sc4

  ! -----------------------------------------------------------------------
  ! BLOCK 7 & 8: SWIND5 (IWIND=5 Yan): standard (IWCAP=1) & Westhuysen (IWCAP=7)
  ! -----------------------------------------------------------------------
  IWIND = 5
  PWIND(31) = 0.0
  IWCAP = 1
  imatra = 0.0; genc0 = 0.0
  CALL SWIND5(f_spcsig, thetaw_in, NMSC, ufric0_in, kwave, imatra, &
              f_idcmin, f_idcmax, ac2, anywnd, plwnds, spcdir, genc0, 0.0)
  WRITE(uout) imatra, genc0(:,:,1)

  IWCAP = 7
  imatra = 0.0; genc0 = 0.0
  CALL SWIND5(f_spcsig, thetaw_in, NMSC, ufric0_in, kwave, imatra, &
              f_idcmin, f_idcmax, ac2, anywnd, plwnds, spcdir, genc0, 0.0)
  WRITE(uout) imatra, genc0(:,:,1)

  ! -----------------------------------------------------------------------
  ! BLOCK 9..12: SWCAP IWCAP=1 (Komen), IWCAP=2 (Janssen), IWCAP=7, IWCAP=7+WCCUR
  ! -----------------------------------------------------------------------
  ETOT2   = f_etot2
  ETOT4   = f_etot4
  ACTOT   = f_actot
  EDRKTOT = f_edrk
  KM_WAM  = f_km_wam
  SIGM_10 = f_sigm10
  SIGM_WAM = f_sigm_wam

  ! 9: IWCAP=1 Komen
  IWCAP = 1; ICUR = 0; IWCCUR = 0
  PWCAP(:) = 0.0
  PWCAP(1) = 2.36E-5; PWCAP(2) = 3.02E-3; PWCAP(9) = 2.0; PWCAP(10) = 1.0; PWCAP(11) = 1.0
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SWCAP(spcdir, f_spcsig, kwave, ac2, f_idcmin, f_idcmax, NMSC, &
             f_etot, imatda, imatra, plwcap, cgo, ufric0_in, cas, dep2, dissc1, dissc0)
  WRITE(uout) imatda, dissc1(:,:,1)

  ! 10: IWCAP=2 Janssen (swanpre1.ftn:2485-2486 PWCAP(1)=PWCAP(3)*PWCAP(2)**PWCAP(9))
  IWCAP = 2; ICUR = 0; IWCCUR = 0
  PWCAP(:) = 0.0
  PWCAP(2) = 3.02E-3; PWCAP(3) = 4.5; PWCAP(4) = 0.5; PWCAP(9) = 2.0
  PWCAP(1) = PWCAP(3) * PWCAP(2)**PWCAP(9)
  PWCAP(10) = PWCAP(4); PWCAP(11) = 1.0
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SWCAP(spcdir, f_spcsig, kwave, ac2, f_idcmin, f_idcmax, NMSC, &
             f_etot, imatda, imatra, plwcap, cgo, ufric0_in, cas, dep2, dissc1, dissc0)
  WRITE(uout) imatda, dissc1(:,:,1)

  ! 11: IWCAP=7 Westhuysen (no current)
  IWCAP = 7; ICUR = 0; IWCCUR = 0
  PWCAP(:) = 0.0
  PWCAP(1) = 5.0E-5; PWCAP(12) = 1.75E-3; PWCAP(14) = 0.8
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SWCAP(spcdir, f_spcsig, kwave, ac2, f_idcmin, f_idcmax, NMSC, &
             f_etot, imatda, imatra, plwcap, cgo, ufric0_in, cas, dep2, dissc1, dissc0)
  WRITE(uout) imatda, dissc1(:,:,1)

  ! 12: IWCAP=7 Westhuysen + WCCUR (ICUR=1, IWCCUR=1)
  IWCAP = 7; ICUR = 1; IWCCUR = 1
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SWCAP(spcdir, f_spcsig, kwave, ac2, f_idcmin, f_idcmax, NMSC, &
             f_etot, imatda, imatra, plwcap, cgo, ufric0_in, cas, dep2, dissc1, dissc0)
  WRITE(uout) imatda, dissc1(:,:,1)
  ICUR = 0; IWCCUR = 0

  ! =======================================================================
  ! Load shallow breaking fixture (sfix) into SWAN arrays
  ! =======================================================================
  DDIR   = s_ddir
  FRINTF = s_frintf
  FRINTH = s_frinth
  spcdir(:,:) = 0.0
  spcdir(:,1) = s_th(:)
  spcdir(:,2) = s_cos(:)
  spcdir(:,3) = s_sin(:)
  ac2(:,:,:) = 0.0
  ac2(:,:,2) = s_ac2(:,:)
  dep2(:)    = s_dep
  botlv(:)   = 0.0
  botlv(2)   = bot1_in
  botlv(3)   = bot2_in
  botlv(4)   = bot3_in
  rdx(:)     = 0.0
  rdy(:)     = 0.0
  rdx(1)     = rdx1_in; rdx(2) = rdx2_in
  rdy(1)     = rdy1_in; rdy(2) = rdy2_in
  kwave(:,:) = 0.0
  kwave(:,1) = s_kw1(:)
  cgo(:,:)   = 0.0
  cgo(:,1)   = s_cg1(:)
  KM_WAM     = s_km_wam
  SIGM_WAM   = s_sigm_wam
  IFRSRF     = 0
  IGEN       = 3

  ! -----------------------------------------------------------------------
  ! BLOCK 13: ISURF=2 Nelson (+slope full SSURF + -slope BRKPAR)
  ! -----------------------------------------------------------------------
  ISURF = 2; IDISRF = 0
  PSURF(:) = 0.0
  PSURF(1) = 1.5; PSURF(4) = 0.55; PSURF(5) = 0.81
  PSURF(6) = 0.73; PSURF(7) = 0.88; PSURF(8) = 0.012; PSURF(15) = 12.5
  CALL BRKPAR(brcoef, spcdir(:,2), spcdir(:,3), ac2, s_spcsig, dep2, botlv, &
              rdx, rdy, kwave, 1, 14, spcdir(1,1), kteta)
  hm = brcoef * dep2(2)
  qbloc = 0.0
  CALL FRABRE(hm, s_etot, qbloc, kteta)
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SSURF(s_etot, hm, qbloc, s_smebrk, kteta, s_km_wam, s_spcsig, ac2, &
             imatra, imatda, s_idcmin, s_idcmax, plwbrk, NMSC, dissc0, dissc1, disbk, 2)
  ! Negative slope check
  botlv(2) = 2.6; botlv(3) = 2.0; botlv(4) = 2.6
  CALL BRKPAR(brcoef_neg, spcdir(:,2), spcdir(:,3), ac2, s_spcsig, dep2, botlv, &
              rdx, rdy, kwave, 1, 14, spcdir(1,1), kteta)
  botlv(2) = bot1_in; botlv(3) = bot2_in; botlv(4) = bot3_in
  sc3 = (/ brcoef, brcoef_neg, qbloc /)
  WRITE(uout) sc3, imatra, imatda

  ! -----------------------------------------------------------------------
  ! BLOCK 14: ISURF=3 Ruessink
  ! -----------------------------------------------------------------------
  ISURF = 3; IDISRF = 0
  PSURF(:) = 0.0
  PSURF(1) = 1.0; PSURF(4) = 0.76; PSURF(5) = 0.29; PSURF(15) = 12.5
  CALL BRKPAR(brcoef, spcdir(:,2), spcdir(:,3), ac2, s_spcsig, dep2, botlv, &
              rdx, rdy, kwave, 1, 14, spcdir(1,1), kteta)
  hm = brcoef * dep2(2)
  qbloc = 0.0
  CALL FRABRE(hm, s_etot, qbloc, kteta)
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SSURF(s_etot, hm, qbloc, s_smebrk, kteta, s_km_wam, s_spcsig, ac2, &
             imatra, imatda, s_idcmin, s_idcmax, plwbrk, NMSC, dissc0, dissc1, disbk, 2)
  sc3 = (/ brcoef, kteta, qbloc /)
  WRITE(uout) sc3, imatra, imatda

  ! -----------------------------------------------------------------------
  ! BLOCK 15: ISURF=4 Thornton & Guza (1983)
  ! -----------------------------------------------------------------------
  ISURF = 4; IDISRF = 0
  PSURF(:) = 0.0
  PSURF(1) = 1.0; PSURF(4) = 0.42; PSURF(5) = 4.0; PSURF(15) = 12.5
  CALL BRKPAR(brcoef, spcdir(:,2), spcdir(:,3), ac2, s_spcsig, dep2, botlv, &
              rdx, rdy, kwave, 1, 14, spcdir(1,1), kteta)
  hm = brcoef * dep2(2)
  qbloc = MIN(1.0, (2.0 * SQRT(2.0 * s_etot) / hm) ** PSURF(5))
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SSURF(s_etot, hm, qbloc, s_smebrk, kteta, s_km_wam, s_spcsig, ac2, &
             imatra, imatda, s_idcmin, s_idcmax, plwbrk, NMSC, dissc0, dissc1, disbk, 2)
  sc3 = (/ brcoef, kteta, qbloc /)
  WRITE(uout) sc3, imatra, imatda

  ! -----------------------------------------------------------------------
  ! BLOCK 16: ISURF=6 Salmon BKD + IDISRF=1 (KTETA), main + non-asymptotic tanh
  ! -----------------------------------------------------------------------
  ISURF = 6; IDISRF = 1
  PSURF(:) = 0.0
  PSURF(1) = 1.0; PSURF(2) = 0.73; PSURF(4) = 0.54; PSURF(5) = 7.59
  PSURF(6) = -8.06; PSURF(7) = 8.09; PSURF(15) = 12.5
  KM_WAM = s_km_wam
  CALL BRKPAR(brcoef, spcdir(:,2), spcdir(:,3), ac2, s_spcsig, dep2, botlv, &
              rdx, rdy, kwave, 1, 14, spcdir(1,1), kteta)
  hm = brcoef * dep2(2)
  qbloc = 0.0
  CALL FRABRE(hm, s_etot, qbloc, kteta)
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SSURF(s_etot, hm, qbloc, s_smebrk, kteta, s_km_wam, s_spcsig, ac2, &
             imatra, imatda, s_idcmin, s_idcmax, plwbrk, NMSC, dissc0, dissc1, disbk, 2)
  sc3 = (/ brcoef, kteta, qbloc /)
  WRITE(uout) sc3, imatra, imatda, dissc0(:,:,2), dissc1(:,:,2)

  ! Non-asymptotic tanh case (km = km_tanh_in, etot = etot_tanh_in)
  KM_WAM = km_tanh_in
  CALL BRKPAR(brcoef, spcdir(:,2), spcdir(:,3), ac2, s_spcsig, dep2, botlv, &
              rdx, rdy, kwave, 1, 14, spcdir(1,1), kteta)
  hm = brcoef * dep2(2)
  qbloc = 0.0
  CALL FRABRE(hm, etot_tanh_in, qbloc, kteta)
  imatra = 0.0; imatda = 0.0; dissc0 = 0.0; dissc1 = 0.0
  CALL SSURF(etot_tanh_in, hm, qbloc, s_smebrk, kteta, km_tanh_in, s_spcsig, ac2, &
             imatra, imatda, s_idcmin, s_idcmax, plwbrk, NMSC, dissc0, dissc1, disbk, 2)
  sc3 = (/ brcoef, kteta, qbloc /)
  WRITE(uout) sc3, imatda
  KM_WAM = s_km_wam

  ! =======================================================================
  ! BLOCK 17 & 18: FAC4WW + SWSNL1 (sector & PERCIR) + SWSNL3 + FILNL3 on fix
  ! =======================================================================
  DDIR   = f_ddir
  FRINTF = f_frintf
  FRINTH = f_frinth
  ac2(:,:,:) = 0.0
  ac2(:,:,2) = f_ac2(:,:)
  dep2(:)    = f_dep

  PQUAD(:) = 0.0
  PQUAD(1) = 0.25
  PQUAD(2) = 3.0E7
  PQUAD(3) = 5.5
  PQUAD(4) = 0.833
  PQUAD(5) = -1.25
  IQUAD    = 1

  CALL FAC4WW(xis_f4, snlc1, dal1, dal2, dal3, f_spcsig, wwint, wwawg, wwswg)
  fachfr = 1.0 / xis_f4 ** PWTAIL(1)

  naf = MSC4MA - MSC4MI + 1
  ALLOCATE(ue(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           sa1(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           sa2(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           sfnl(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           dsnl(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           da1c(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           da1p(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           da1m(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           da2c(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           da2p(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           da2m(MSC4MI:MSC4MA, MDC4MI:MDC4MA))

  wwint_i32(:) = wwint(:)
  m4mi_i32 = MSC4MI
  m4ma_i32 = MSC4MA
  WRITE(uout) wwint_i32, wwawg, wwswg, dal1, dal2, dal3, snlc1, fachfr, m4mi_i32, m4ma_i32
  WRITE(uout) AF11(MSC4MI:MSC4MA)

  ! 17a: SWSNL1 sweep sector (1..14)
  IQUAD = 1
  CALL RANGE4(wwint, 1, 14)
  imatra = 0.0; imatda = 0.0; redc0 = 0.0; redc1 = 0.0
  CALL SWSNL1(wwint, wwawg, wwswg, f_idcmin, f_idcmax, ue, sa1, sa2, &
              da1c, da1p, da1m, da2c, da2p, da2m, f_spcsig, snlc1, f_km_wam, &
              fachfr, NMSC, dal1, dal2, dal3, sfnl, dsnl, dep2, ac2, imatda, &
              imatra, plnl4s, plnl4d, 1, 14, redc0, redc1)
  WRITE(uout) imatra, imatda, redc0(:,:,1), redc1(:,:,1)

  ! 17b: SWSNL1 full-circle PERCIR (1..MDC)
  IQUAD = 1
  CALL RANGE4(wwint, 1, NMDC)
  imatra = 0.0; imatda = 0.0; redc0 = 0.0; redc1 = 0.0
  CALL SWSNL1(wwint, wwawg, wwswg, idcmin_full, idcmax_full, ue, sa1, sa2, &
              da1c, da1p, da1m, da2c, da2p, da2m, f_spcsig, snlc1, f_km_wam, &
              fachfr, NMSC, dal1, dal2, dal3, sfnl, dsnl, dep2, ac2, imatda, &
              imatra, plnl4s, plnl4d, 1, NMDC, redc0, redc1)
  WRITE(uout) imatra, imatda

  ! 18: SWSNL3 + FILNL3 (IQUAD=3)
  IQUAD = 3
  CALL RANGE4(wwint, 1, NMDC)
  memnl4 = 0.0
  CALL SWSNL3(wwint, wwawg, ue, sa1, sa2, f_spcsig, snlc1, &
              dal1, dal2, dal3, sfnl, dep2, ac2, f_km_wam, memnl4, fachfr)
  imatra = 0.0; imatda = 0.0; redc0 = 0.0; redc1 = 0.0
  CALL FILNL3(f_idcmin, f_idcmax, imatra, imatda, ac2, memnl4, plnl4s, NMSC, redc0, redc1)
  WRITE(uout) memnl4(:,:,2), imatra, imatda, redc0(:,:,1), redc1(:,:,1)

  DEALLOCATE(ue, sa1, sa2, sfnl, dsnl, da1c, da1p, da1m, da2c, da2p, da2m)

  ! =======================================================================
  ! BLOCK 19: TCOEF (ITRF=1..4) + FAC3WW + SWFTIM (ITRIAD=2 SPB & ITRIAD=3 FTIM)
  ! =======================================================================
  DDIR   = s_ddir
  FRINTF = s_frintf
  FRINTH = s_frinth
  ac2(:,:,:) = 0.0
  ac2(:,:,2) = s_ac2(:,:)
  dep2(:)    = s_dep

  PTRIAD(:) = 0.0
  DO itrf = 1, 4
    PTRIAD(10) = REAL(itrf)
    CALL TCOEF(s_spcsig(9), s_spcsig(5), s_spcsig(9) - s_spcsig(5), &
               s_kw1(9), s_kw1(5), s_kw1(5), s_dep, rr, ss)
    tc_r(itrf) = rr
    tc_s(itrf) = ss
  END DO
  WRITE(uout) tc_r, tc_s

  MSC4D = NPAIR
  TCOLL = .FALSE.
  ALLOCATE(QTRI1(MSC4D, 2), QTRI2(MSC4D, MCGRD, 4), qtl1(MSC4D, 2), qtl2(MSC4D, 4))

  ! 19a: ITRIAD=2 SPB (ITRF=2, IDW=-1)
  ITRIAD = 2
  PTRIAD(1) = 0.90; PTRIAD(4) = 0.63; PTRIAD(5) = 0.1
  PTRIAD(6) = 0.95; PTRIAD(7) = 0.0; PTRIAD(8) = -1.0; PTRIAD(10) = 2.0
  CALL FAC3WW(dep2, s_spcsig)
  qtl1(:,1) = QTRI1(:,1)
  qtl1(:,2) = QTRI1(:,2)
  qtl2(:,1) = QTRI2(:,2,1)
  qtl2(:,2) = QTRI2(:,2,2)
  qtl2(:,3) = QTRI2(:,2,3)
  qtl2(:,4) = QTRI2(:,2,4)
  q1_is3_i32(:) = NINT(qtl1(:,2))
  ursell(:) = 0.45
  biphas(:) = -0.5
  imatra = 0.0; imatda = 0.0; redc0 = 0.0; redc1 = 0.0
  CALL SWFTIM(ac2, s_spcsig, imatra, imatda, redc0, redc1, &
              1, 14, NMSC, s_idcmin, s_idcmax, pltri, ursell, biphas, qtl1, qtl2)
  WRITE(uout) qtl1(:,1), q1_is3_i32, qtl2, imatra, imatda, redc0(:,:,2), redc1(:,:,2)

  ! 19b: ITRIAD=3 FTIM (ITRF=4, IDW=3 -> PTRIAD(8)=60.0 deg since 2*DDIR=20 deg)
  ITRIAD = 3
  PTRIAD(8)  = 60.0
  PTRIAD(10) = 4.0
  CALL FAC3WW(dep2, s_spcsig)
  qtl1(:,1) = QTRI1(:,1)
  qtl1(:,2) = QTRI1(:,2)
  qtl2(:,1) = QTRI2(:,2,1)
  qtl2(:,2) = QTRI2(:,2,2)
  qtl2(:,3) = QTRI2(:,2,3)
  qtl2(:,4) = QTRI2(:,2,4)
  ursell(:) = 0.45
  biphas(:) = -0.7
  imatra = 0.0; imatda = 0.0; redc0 = 0.0; redc1 = 0.0
  CALL SWFTIM(ac2, s_spcsig, imatra, imatda, redc0, redc1, &
              1, 14, NMSC, s_idcmin, s_idcmax, pltri, ursell, biphas, qtl1, qtl2)
  WRITE(uout) qtl2, imatra, imatda

  DEALLOCATE(QTRI1, QTRI2, qtl1, qtl2)

  ! =======================================================================
  ! BLOCK 20 (D-M3-HF): SWIND4 HF-tail active + 8-point Newton stress suite
  ! =======================================================================
  DDIR   = h_ddir
  FRINTF = h_frintf
  FRINTH = h_frinth
  spcdir(:,:) = 0.0
  spcdir(:,1) = h_th(:)
  spcdir(:,2) = h_cos(:)
  spcdir(:,3) = h_sin(:)
  ac2(:,:,:) = 0.0
  ac2(:,:,2) = h_ac2(:,:)
  dep2(:)    = h_dep
  kwave(:,:) = 0.0
  kwave(:,1) = h_kw1(:)
  cgo(:,:)   = 0.0
  cgo(:,1)   = h_cg1(:)
  anywnd(:) = .FALSE.
  DO iddum = h_idwmin, h_idwmax
    id = MOD(iddum - 1 + MDC, MDC) + 1
    anywnd(id) = .TRUE.
  END DO
  IWIND = 4
  IWCAP = 2
  PWIND(31) = 0.0
  DO k_hf = 1, NSW4HF
    ustar(:)  = sw4_uf0(k_hf)
    zelen(:)  = 0.0
    tauwv(:)  = 0.0
    ufric_cur = sw4_uf0(k_hf)
    imatra = 0.0; genc0 = 0.0
    CALL SWIND4(h_idwmin, h_idwmax, h_spcsig, sw4_w10(k_hf), h_thetaw, h_xis, h_ddir, &
                kwave, imatra, genc0, h_idcmin, h_idcmax, ac2, ufric_cur, plwnds, &
                NMSC, 2, ustar, zelen, spcdir, anywnd, 1, tauwv, 0.0)
    imatra = 0.0; genc0 = 0.0
    ufric_cur = sw4_uf0(k_hf)
    CALL SWIND4(h_idwmin, h_idwmax, h_spcsig, sw4_w10(k_hf), h_thetaw, h_xis, h_ddir, &
                kwave, imatra, genc0, h_idcmin, h_idcmax, ac2, ufric_cur, plwnds, &
                NMSC, 3, ustar, zelen, spcdir, anywnd, 1, tauwv, 0.0)
    sc4 = (/ ustar(2), zelen(2), tauwv(2), ufric_cur /)
    WRITE(uout) imatra, genc0(:,:,1), sc4
  END DO

  WRITE(uout) K_OUT_MAGIC
  CLOSE(uout)
  WRITE (*, '(A,A)') '[swan4151_ref_driver] OK -> ', TRIM(out_path)
END PROGRAM swan4151_ref_driver
