! Verbatim SWAN 41.51 Fortran reference driver for lane stage2-xnl-exact (M-S2C).
!
! Links DIRECTLY against the compiled pristine serial SWAN 41.51 object files
! (mod_xnl4v5.o, serv_xnl4v5.o, m_constants.o, m_fileio.o, swancom4.o, swmod1.o, ...)
! produced by the pinned serial oracle build (ZERO manual Fortran re-transcription!).
!
! Usage:
!   xnl_ref_driver <inputs.bin> <ref_outputs.bin>
PROGRAM xnl_ref_driver
  USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INT32_T, C_FLOAT
  USE M_PARALL
  USE OCPCOMM4
  USE SWCOMM2
  USE SWCOMM3
  USE SWCOMM4
  USE M_SNL4
  USE m_constants
  USE serv_xnl4v5
  USE m_xnldata
  IMPLICIT NONE

  INTEGER(C_INT32_T), PARAMETER :: K_IN_MAGIC  = INT(Z'584E4C31', C_INT32_T)
  INTEGER(C_INT32_T), PARAMETER :: K_OUT_MAGIC = INT(Z'584E4C32', C_INT32_T)
  INTEGER, PARAMETER :: NMDC_DIA = 24
  INTEGER, PARAMETER :: NMSC_DIA = 21
  INTEGER, PARAMETER :: NPTS_DIA = 2
  INTEGER, PARAMETER :: NMDC_XNL = 24
  INTEGER, PARAMETER :: NMSC_XNL = 15
  INTEGER, PARAMETER :: NPTS_51  = 3
  INTEGER, PARAMETER :: NPTS_52  = 3
  INTEGER, PARAMETER :: NPTS_53  = 5
  INTEGER, PARAMETER :: NWNUMB   = 16
  INTEGER, PARAMETER :: NCPLE    = 8
  INTEGER, PARAMETER :: NMCGRD   = 8

  CHARACTER(LEN=512) :: in_path, out_path
  INTEGER :: narg, uin, uout, ios, i, j, k, pt, idia, iqerr, mkq_o, maq_o, kloc_o, kmem, amem, il
  INTEGER(C_INT32_T) :: magic, mdc_d_in, msc_d_in, mdc_x_in, msc_x_in
  INTEGER(C_INT32_T) :: dia_idcmin(NMSC_DIA), dia_idcmax(NMSC_DIA)
  INTEGER(C_INT32_T) :: xnl_idcmin(NMSC_XNL), xnl_idcmax(NMSC_XNL)
  INTEGER(C_INT32_T) :: wwint_i32(24)

  ! Inputs
  REAL(C_FLOAT) :: dia_spcsig(NMSC_DIA), dia_ddir, dia_pwtail1
  REAL(C_FLOAT) :: dia_ac2(NMDC_DIA, NMSC_DIA, NPTS_DIA)
  REAL(C_FLOAT) :: dia_dep(NPTS_DIA), dia_kmespc(NPTS_DIA)

  REAL(C_FLOAT) :: wnumb_w(NWNUMB), wnumb_d(NWNUMB)
  REAL(C_FLOAT) :: cple_k(8, NCPLE), cple_h(NCPLE)

  REAL(C_FLOAT) :: xnl_sigma(NMSC_XNL), xnl_dir_rad(NMDC_XNL), xnl_pwtail1
  REAL(C_FLOAT) :: xnl_ac2(NMDC_XNL, NMSC_XNL, NPTS_51)
  REAL(C_FLOAT) :: xnl_dep52(NPTS_52), xnl_dep53(NPTS_53)

  ! Outputs
  REAL(C_FLOAT) :: ref_wnumb(NWNUMB), ref_cmpcg(NWNUMB)
  REAL(C_FLOAT) :: ref_xc_webb(NCPLE), ref_xc_hh(NCPLE), ref_dscale(4)
  REAL(C_FLOAT) :: ref_mdia4_mem(NMDC_DIA, NMSC_DIA, NPTS_DIA)
  REAL(C_FLOAT) :: ref_mdia4_ra(NMDC_DIA, NMSC_DIA, NPTS_DIA), ref_mdia4_da(NMDC_DIA, NMSC_DIA, NPTS_DIA)
  REAL(C_FLOAT) :: ref_mdia4_r0(NMDC_DIA, NMSC_DIA, NPTS_DIA), ref_mdia4_r1(NMDC_DIA, NMSC_DIA, NPTS_DIA)
  REAL(C_FLOAT) :: ref_snl8_mem(NMDC_DIA, NMSC_DIA, NPTS_DIA)
  REAL(C_FLOAT) :: ref_snl8_ra(NMDC_DIA, NMSC_DIA, NPTS_DIA), ref_snl8_da(NMDC_DIA, NMSC_DIA, NPTS_DIA)
  REAL(C_FLOAT) :: ref_snl8_r0(NMDC_DIA, NMSC_DIA, NPTS_DIA), ref_snl8_r1(NMDC_DIA, NMSC_DIA, NPTS_DIA)

  REAL(C_FLOAT) :: ref_51_xnl(NMSC_XNL, NMDC_XNL, NPTS_51), ref_51_diag(NMSC_XNL, NMDC_XNL, NPTS_51)
  REAL(C_FLOAT) :: ref_51_mem(NMDC_XNL, NMSC_XNL, NPTS_51)
  REAL(C_FLOAT) :: ref_51_ra(NMDC_XNL, NMSC_XNL), ref_51_da(NMDC_XNL, NMSC_XNL)
  REAL(C_FLOAT) :: ref_52_xnl(NMSC_XNL, NMDC_XNL, NPTS_52), ref_52_diag(NMSC_XNL, NMDC_XNL, NPTS_52)
  REAL(C_FLOAT) :: ref_52_mem(NMDC_XNL, NMSC_XNL, NPTS_52)
  REAL(C_FLOAT) :: ref_53_xnl(NMSC_XNL, NMDC_XNL, NPTS_53), ref_53_diag(NMSC_XNL, NMDC_XNL, NPTS_53)
  REAL(C_FLOAT) :: ref_53_mem(NMDC_XNL, NMSC_XNL, NPTS_53)

  INTEGER(C_INT32_T), ALLOCATABLE :: tab_nloc_flat(:)
  REAL(C_FLOAT), ALLOCATABLE :: tab_zz_flat(:)

  ! SWAN work arrays
  REAL :: ac2_d(NMDC_DIA, NMSC_DIA, NMCGRD), mem_d(NMDC_DIA, NMSC_DIA, NMCGRD)
  REAL :: dep2_d(NMCGRD)
  REAL :: imatra_d(NMDC_DIA, NMSC_DIA), imatda_d(NMDC_DIA, NMSC_DIA)
  REAL :: redc0_d(NMDC_DIA, NMSC_DIA, MREDS), redc1_d(NMDC_DIA, NMSC_DIA, MREDS)
  REAL :: plnl4s_d(NMDC_DIA, NMSC_DIA, 1)
  REAL :: xis_f4, snlc1, dal1, dal2, dal3, fachfr
  INTEGER :: wwint(24)
  REAL :: wwawg(8), wwswg(8)
  REAL, ALLOCATABLE :: ue(:,:), sa1(:,:), sa2(:,:), sfnl(:,:)

  REAL :: spcdir_x(NMDC_XNL, 6), dird_deg(NMDC_XNL)
  REAL :: ac2_x(NMDC_XNL, NMSC_XNL, NMCGRD), mem_x(NMDC_XNL, NMSC_XNL, NMCGRD)
  REAL :: dep2_x(NMCGRD), aquad(NMSC_XNL, NMDC_XNL), aquad_zero(NMSC_XNL, NMDC_XNL)
  REAL :: xnl_out(NMSC_XNL, NMDC_XNL), diag_out(NMSC_XNL, NMDC_XNL)
  REAL :: imatra_x(NMDC_XNL, NMSC_XNL), imatda_x(NMDC_XNL, NMSC_XNL)
  REAL :: redc0_x(NMDC_XNL, NMSC_XNL, MREDS), redc1_x(NMDC_XNL, NMSC_XNL, MREDS)
  REAL :: plnl4s_x(NMDC_XNL, NMSC_XNL, 1)
  REAL :: dep_init51(1), dep_init52(1), dep_init53(NPTS_53)
  LOGICAL :: is_open

  narg = COMMAND_ARGUMENT_COUNT()
  IF (narg /= 2) THEN
    WRITE (*, '(A)') 'Usage: xnl_ref_driver <inputs.bin> <ref_outputs.bin>'
    STOP 2
  END IF
  CALL GET_COMMAND_ARGUMENT(1, in_path)
  CALL GET_COMMAND_ARGUMENT(2, out_path)

  uin = 41
  OPEN(UNIT=uin, FILE=TRIM(in_path), ACCESS='STREAM', FORM='UNFORMATTED', &
       STATUS='OLD', ACTION='READ', IOSTAT=ios)
  IF (ios /= 0) STOP 3

  READ(uin) magic, mdc_d_in, msc_d_in, mdc_x_in, msc_x_in
  IF (magic /= K_IN_MAGIC .OR. mdc_d_in /= NMDC_DIA .OR. msc_d_in /= NMSC_DIA .OR. &
      mdc_x_in /= NMDC_XNL .OR. msc_x_in /= NMSC_XNL) STOP 4

  READ(uin) dia_spcsig, dia_ddir, dia_pwtail1, dia_ac2, dia_dep, dia_kmespc, dia_idcmin, dia_idcmax
  READ(uin) wnumb_w, wnumb_d, cple_k, cple_h
  READ(uin) xnl_sigma, xnl_dir_rad, xnl_pwtail1, xnl_ac2, xnl_dep52, xnl_dep53, xnl_idcmin, xnl_idcmax
  CLOSE(uin)

  ! Initialize SWAN globals matching serial swanmain.ftn defaults
  INODE     = 1
  NPROC     = 1
  IAMMASTER = .TRUE.
  LTRACE    = .FALSE.
  TESTFL    = .FALSE.
  ITEST     = 0
  PRINTF    = 6
  PRTEST    = 6
  SCREEN    = 6
  NPTST     = 1
  IPTST     = 1
  PI        = 4.0 * ATAN(1.0)
  PI2       = 2.0 * PI
  GRAV      = 9.81
  DEPMIN    = 0.05
  PWIND(16) = 1.28
  PWIND(17) = 1025.0
  PQUAD(1)  = 0.25
  PQUAD(2)  = 3.0E7
  PQUAD(3)  = 5.5
  PQUAD(4)  = 0.833
  PQUAD(5)  = -1.25
  CALL init_constants

  ! -------------------------------------------------------------------------
  ! 1. Service & coupling unit references (serv_xnl4v5.o & mod_xnl4v5.o)
  ! -------------------------------------------------------------------------
  DO i = 1, NWNUMB
    ref_wnumb(i) = z_wnumb(wnumb_w(i), wnumb_d(i), GRAV)
    CALL z_cmpcg(wnumb_w(i), wnumb_d(i), GRAV, ref_cmpcg(i))
  END DO
  DO i = 1, NCPLE
    ref_xc_webb(i) = xc_webb(cple_k(1,i), cple_k(2,i), cple_k(3,i), cple_k(4,i), &
                             cple_k(5,i), cple_k(6,i), cple_k(7,i), cple_k(8,i), GRAV)
    ref_xc_hh(i)   = xc_hh  (cple_k(1,i), cple_k(2,i), cple_k(3,i), cple_k(4,i), &
                             cple_k(5,i), cple_k(6,i), cple_k(7,i), cple_k(8,i), cple_h(i))
  END DO
  DO i = 1, NMSC_XNL
    DO j = 1, NMDC_XNL
      aquad(i, j) = xnl_ac2(j, i, 1)
    END DO
  END DO
  aquad_zero = 0.0
  iq_test = 0
  iq_stack = 0
  iq_trace = 0
  CALL q_dscale(aquad, xnl_sigma, xnl_dir_rad, NMSC_XNL, NMDC_XNL, xnl_dep52(1), GRAV, ref_dscale(1))
  CALL q_dscale(aquad, xnl_sigma, xnl_dir_rad, NMSC_XNL, NMDC_XNL, xnl_dep52(2), GRAV, ref_dscale(2))
  CALL q_dscale(aquad, xnl_sigma, xnl_dir_rad, NMSC_XNL, NMDC_XNL, xnl_dep52(3), GRAV, ref_dscale(3))
  CALL q_dscale(aquad_zero, xnl_sigma, xnl_dir_rad, NMSC_XNL, NMDC_XNL, xnl_dep52(1), GRAV, ref_dscale(4))

  ! -------------------------------------------------------------------------
  ! 2. IQUAD = 4 (MDIA 6-component SWSNL4 + FAC4WW + RANGE4 + FILNL3)
  ! -------------------------------------------------------------------------
  MDC    = NMDC_DIA
  MSC    = NMSC_DIA
  MCGRD  = NMCGRD
  DDIR   = dia_ddir
  PWTAIL(1) = dia_pwtail1
  IQUAD  = 4
  MDIA   = 6
  IF (ALLOCATED(LAMBDA)) DEALLOCATE(LAMBDA, CNL4_1, CNL4_2)
  ALLOCATE(LAMBDA(MDIA), CNL4_1(MDIA), CNL4_2(MDIA))
  LAMBDA = (/0.08, 0.09, 0.11, 0.15, 0.16, 0.29/)
  CNL4_1 = (/8.77, -13.82, 10.02, -15.92, 14.41, 0.65/)
  CNL4_2 = CNL4_1
  ! Match swanmain.o <swinit_> (.LC365 = 0x4b68e237) where PI = 4*ATAN(1) is constant-folded at swanmain.f:1422
  CNL4_1 = CNL4_1 * ((2. * (4.0 * ATAN(1.0)))**9)
  CNL4_2 = CNL4_2 * ((2. * (4.0 * ATAN(1.0)))**9)

  ac2_d = 0.0
  mem_d = 0.0
  dep2_d = 10.0
  DO pt = 1, NPTS_DIA
    ac2_d(:, :, pt + 1) = dia_ac2(:, :, pt)
    dep2_d(pt + 1) = dia_dep(pt)
    KCGRD(1) = pt + 1
    DO idia = 1, MDIA
      PQUAD(1) = LAMBDA(idia)
      CALL FAC4WW(xis_f4, snlc1, dal1, dal2, dal3, dia_spcsig, wwint, wwawg, wwswg)
      fachfr = 1.0 / (xis_f4 ** PWTAIL(1))
      CALL RANGE4(wwint, 1, MDC)
      CALL SWSNL4(wwint, wwawg, dia_spcsig, snlc1, dal1, dal2, dal3, dep2_d, &
                  ac2_d, dia_kmespc(pt), mem_d, fachfr, idia, 1)
    END DO
    ref_mdia4_mem(:, :, pt) = mem_d(:, :, pt + 1)
    imatra_d = 0.0; imatda_d = 0.0; redc0_d = 0.0; redc1_d = 0.0; plnl4s_d = 0.0
    CALL FILNL3(dia_idcmin, dia_idcmax, imatra_d, imatda_d, ac2_d, mem_d, &
                plnl4s_d, MSC, redc0_d, redc1_d)
    ref_mdia4_ra(:, :, pt) = imatra_d
    ref_mdia4_da(:, :, pt) = imatda_d
    ref_mdia4_r0(:, :, pt) = redc0_d(:, :, 1)
    ref_mdia4_r1(:, :, pt) = redc1_d(:, :, 1)
  END DO

  ! -------------------------------------------------------------------------
  ! 3. IQUAD = 8 (SWSNL8 piecewise-constant explicit DIA + FAC4WW + FILNL3)
  ! -------------------------------------------------------------------------
  IQUAD    = 8
  PQUAD(1) = 0.25
  PQUAD(2) = 3.0E7
  CALL FAC4WW(xis_f4, snlc1, dal1, dal2, dal3, dia_spcsig, wwint, wwawg, wwswg)
  fachfr = 1.0 / (xis_f4 ** PWTAIL(1))
  CALL RANGE4(wwint, 1, MDC)
  wwint_i32 = wwint
  ALLOCATE(ue(MSC4MI:MSC4MA, MDC4MI:MDC4MA), sa1(MSC4MI:MSC4MA, MDC4MI:MDC4MA), &
           sa2(MSC4MI:MSC4MA, MDC4MI:MDC4MA), sfnl(MSC4MI:MSC4MA, MDC4MI:MDC4MA))
  mem_d = 0.0
  DO pt = 1, NPTS_DIA
    KCGRD(1) = pt + 1
    ue = 0.0; sa1 = 0.0; sa2 = 0.0; sfnl = 0.0
    CALL SWSNL8(wwint, ue, sa1, sa2, dia_spcsig, snlc1, dal1, dal2, dal3, sfnl, &
                dep2_d, ac2_d, dia_kmespc(pt), mem_d, fachfr)
    ref_snl8_mem(:, :, pt) = mem_d(:, :, pt + 1)
    imatra_d = 0.0; imatda_d = 0.0; redc0_d = 0.0; redc1_d = 0.0; plnl4s_d = 0.0
    CALL FILNL3(dia_idcmin, dia_idcmax, imatra_d, imatda_d, ac2_d, mem_d, &
                plnl4s_d, MSC, redc0_d, redc1_d)
    ref_snl8_ra(:, :, pt) = imatra_d
    ref_snl8_da(:, :, pt) = imatda_d
    ref_snl8_r0(:, :, pt) = redc0_d(:, :, 1)
    ref_snl8_r1(:, :, pt) = redc1_d(:, :, 1)
  END DO
  DEALLOCATE(ue, sa1, sa2, sfnl)

  ! -------------------------------------------------------------------------
  ! 4. IQUAD = 51 (Deep-water XNL / WRT: XNL_INIT(1), XNL_MAIN, SWINTFXNL, FILNL3)
  ! -------------------------------------------------------------------------
  MDC = NMDC_XNL
  MSC = NMSC_XNL
  MCGRD = NMCGRD
  PWTAIL(1) = xnl_pwtail1
  spcdir_x = 0.0
  spcdir_x(:, 1) = xnl_dir_rad
  dird_deg = xnl_dir_rad * 180.0 / PI

  dep_init51(1) = 50.0
  iqerr = 0
  CALL xnl_init(xnl_sigma, dird_deg, NMSC_XNL, NMDC_XNL, -xnl_pwtail1, GRAV, &
                dep_init51, 1, 1, 3, INODE, iqerr)
  IF (iqerr /= 0) STOP 11

  mkq_o  = NMSC_XNL * (NMSC_XNL + 1) / 2
  maq_o  = NMDC_XNL / 2 + 1
  kloc_o = klocus
  ALLOCATE(tab_nloc_flat(mkq_o * maq_o), tab_zz_flat(mkq_o * maq_o * kloc_o))
  DO kmem = 1, mkq_o
    DO amem = 1, maq_o
      tab_nloc_flat((kmem - 1) * maq_o + amem) = quad_nloc(kmem, amem)
      DO il = 1, kloc_o
        tab_zz_flat(((kmem - 1) * maq_o + (amem - 1)) * kloc_o + il) = quad_zz(kmem, amem, il)
      END DO
    END DO
  END DO

  ac2_x = 0.0; mem_x = 0.0; dep2_x = 50.0
  DO pt = 1, NPTS_51
    ac2_x(:, :, pt + 1) = xnl_ac2(:, :, pt)
    KCGRD(1) = pt + 1
    DO i = 1, NMSC_XNL
      DO j = 1, NMDC_XNL
        aquad(i, j) = xnl_ac2(j, i, pt)
      END DO
    END DO
    xnl_out = 0.0; diag_out = 0.0; iqerr = 0
    CALL xnl_main(aquad, xnl_sigma, xnl_dir_rad, NMSC_XNL, NMDC_XNL, 50.0, 1, &
                  xnl_out, diag_out, INODE, iqerr)
    IF (iqerr /= 0) STOP 12
    ref_51_xnl(:, :, pt)  = xnl_out
    ref_51_diag(:, :, pt) = diag_out

    iqerr = 0
    CALL SWINTFXNL(ac2_x, xnl_sigma, spcdir_x, NMDC_XNL, NMSC_XNL, NMCGRD, &
                   dep2_x, 51, mem_x, KCGRD, 7, iqerr)
    IF (iqerr /= 0) STOP 13
    ref_51_mem(:, :, pt) = mem_x(:, :, pt + 1)
  END DO
  KCGRD(1) = 2
  imatra_x = 0.0; imatda_x = 0.0; redc0_x = 0.0; redc1_x = 0.0; plnl4s_x = 0.0
  CALL FILNL3(xnl_idcmin, xnl_idcmax, imatra_x, imatda_x, ac2_x, mem_x, &
              plnl4s_x, NMSC_XNL, redc0_x, redc1_x)
  ref_51_ra = imatra_x
  ref_51_da = imatda_x

  ! Close log/prt units cleanly before next xnl_init
  INQUIRE(UNIT=luq_log, OPENED=is_open); IF (is_open) CLOSE(luq_log)
  INQUIRE(UNIT=luq_prt, OPENED=is_open); IF (is_open) CLOSE(luq_prt)

  ! -------------------------------------------------------------------------
  ! 5. IQUAD = 52 (Deep-water XNL / WRT + WAM/HH depth scaling Q_DSCALE)
  ! -------------------------------------------------------------------------
  dep_init52(1) = xnl_dep52(1)
  iqerr = 0
  CALL xnl_init(xnl_sigma, dird_deg, NMSC_XNL, NMDC_XNL, -xnl_pwtail1, GRAV, &
                dep_init52, 1, 2, 3, INODE, iqerr)
  IF (iqerr /= 0) STOP 21

  mem_x = 0.0
  DO pt = 1, NPTS_52
    ac2_x(:, :, pt + 1) = xnl_ac2(:, :, pt)
    dep2_x(pt + 1) = xnl_dep52(pt)
    KCGRD(1) = pt + 1
    DO i = 1, NMSC_XNL
      DO j = 1, NMDC_XNL
        aquad(i, j) = xnl_ac2(j, i, pt)
      END DO
    END DO
    xnl_out = 0.0; diag_out = 0.0; iqerr = 0
    CALL xnl_main(aquad, xnl_sigma, xnl_dir_rad, NMSC_XNL, NMDC_XNL, xnl_dep52(pt), 2, &
                  xnl_out, diag_out, INODE, iqerr)
    IF (iqerr /= 0) STOP 22
    ref_52_xnl(:, :, pt)  = xnl_out
    ref_52_diag(:, :, pt) = diag_out

    iqerr = 0
    CALL SWINTFXNL(ac2_x, xnl_sigma, spcdir_x, NMDC_XNL, NMSC_XNL, NMCGRD, &
                   dep2_x, 52, mem_x, KCGRD, 7, iqerr)
    IF (iqerr /= 0) STOP 23
    ref_52_mem(:, :, pt) = mem_x(:, :, pt + 1)
  END DO

  INQUIRE(UNIT=luq_log, OPENED=is_open); IF (is_open) CLOSE(luq_log)
  INQUIRE(UNIT=luq_prt, OPENED=is_open); IF (is_open) CLOSE(luq_prt)

  ! -------------------------------------------------------------------------
  ! 6. IQUAD = 53 (Full finite-depth XNL / WRT: IQ_QUAD=3, XC_HH, multi-depth!)
  ! -------------------------------------------------------------------------
  dep_init53 = xnl_dep53
  iqerr = 0
  CALL xnl_init(xnl_sigma, dird_deg, NMSC_XNL, NMDC_XNL, -xnl_pwtail1, GRAV, &
                dep_init53, NPTS_53, 3, 3, INODE, iqerr)
  IF (iqerr /= 0) STOP 31

  ! Write header + earlier blocks, then capture finite-depth 7.0m table after pt=2 call!
  uout = 42
  OPEN(UNIT=uout, FILE=TRIM(out_path), ACCESS='STREAM', FORM='UNFORMATTED', &
       STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios)
  IF (ios /= 0) STOP 40

  WRITE(uout) K_OUT_MAGIC
  WRITE(uout) ref_wnumb, ref_cmpcg, ref_xc_webb, ref_xc_hh, ref_dscale
  WRITE(uout) ref_mdia4_mem, ref_mdia4_ra, ref_mdia4_da, ref_mdia4_r0, ref_mdia4_r1
  WRITE(uout) wwint_i32, ref_snl8_mem, ref_snl8_ra, ref_snl8_da, ref_snl8_r0, ref_snl8_r1
  WRITE(uout) INT(mkq_o, C_INT32_T), INT(maq_o, C_INT32_T), INT(kloc_o, C_INT32_T)
  WRITE(uout) tab_nloc_flat, tab_zz_flat
  WRITE(uout) ref_51_xnl, ref_51_diag, ref_51_mem, ref_51_ra, ref_51_da
  WRITE(uout) ref_52_xnl, ref_52_diag, ref_52_mem

  mem_x = 0.0
  DO pt = 1, NPTS_53
    k = MOD(pt - 1, NPTS_51) + 1
    ac2_x(:, :, pt + 1) = xnl_ac2(:, :, k)
    dep2_x(pt + 1) = xnl_dep53(pt)
    KCGRD(1) = pt + 1
    DO i = 1, NMSC_XNL
      DO j = 1, NMDC_XNL
        aquad(i, j) = xnl_ac2(j, i, k)
      END DO
    END DO
    xnl_out = 0.0; diag_out = 0.0; iqerr = 0
    CALL xnl_main(aquad, xnl_sigma, xnl_dir_rad, NMSC_XNL, NMDC_XNL, xnl_dep53(pt), 3, &
                  xnl_out, diag_out, INODE, iqerr)
    IF (iqerr /= 0) STOP 32
    ref_53_xnl(:, :, pt)  = xnl_out
    ref_53_diag(:, :, pt) = diag_out

    ! Capture 7.0m finite-depth table (pt == 2) right while it is loaded in m_xnldata!
    IF (pt == 2) THEN
      DO kmem = 1, mkq_o
        DO amem = 1, maq_o
          tab_nloc_flat((kmem - 1) * maq_o + amem) = quad_nloc(kmem, amem)
          DO il = 1, kloc_o
            tab_zz_flat(((kmem - 1) * maq_o + (amem - 1)) * kloc_o + il) = quad_zz(kmem, amem, il)
          END DO
        END DO
      END DO
    END IF

    iqerr = 0
    CALL SWINTFXNL(ac2_x, xnl_sigma, spcdir_x, NMDC_XNL, NMSC_XNL, NMCGRD, &
                   dep2_x, 53, mem_x, KCGRD, 7, iqerr)
    IF (iqerr /= 0) STOP 33
    ref_53_mem(:, :, pt) = mem_x(:, :, pt + 1)
  END DO

  WRITE(uout) tab_nloc_flat, tab_zz_flat
  WRITE(uout) ref_53_xnl, ref_53_diag, ref_53_mem
  CLOSE(uout)

  INQUIRE(UNIT=luq_log, OPENED=is_open); IF (is_open) CLOSE(luq_log)
  INQUIRE(UNIT=luq_prt, OPENED=is_open); IF (is_open) CLOSE(luq_prt)
  DEALLOCATE(tab_nloc_flat, tab_zz_flat)

  WRITE (*, '(A)') '[PASS] xnl_ref_driver wrote verbatim SWAN 41.51 reference outputs'
END PROGRAM xnl_ref_driver
