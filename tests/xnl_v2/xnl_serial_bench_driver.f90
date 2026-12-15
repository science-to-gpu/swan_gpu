! Pristine SWAN 41.51 serial gfortran WRT/XNL timing driver (ADR-0008 G3 denominator).
!
! Links VERBATIM against the compiled pristine serial SWAN 41.51 object files
! (oracle/build/serial/*.o, zero edits to external/) and benchmarks XNL_MAIN on
! MSC=31, MDC=36 (0.04-1.0 Hz, full circle) for:
!   - IQUAD=51 (deep water, d=50.0 m)
!   - IQUAD=52 (deep + WAM/HH depth scaling Q_DSCALE, d=15.0 m)
!   - IQUAD=53 (full finite-depth XC_HH, d=10.0 m)
!
! Also optionally dumps the exact MSC=31, MDC=36 spectrum, grid, and XNL_MAIN
! output (plus SWAN's Q_CHKCONS values) to a binary/text file for independent
! FP64 conservation verification.
!
! Usage:
!   xnl_serial_bench_driver <n_trials> <pts_per_trial> <out_tsv> [dump_cons.bin]
PROGRAM xnl_serial_bench_driver
  USE, INTRINSIC :: ISO_FORTRAN_ENV, ONLY: INT64, REAL64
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

  INTEGER, PARAMETER :: NMSC = 31
  INTEGER, PARAMETER :: NMDC = 36
  INTEGER(C_INT32_T), PARAMETER :: K_CONS_MAGIC = INT(Z'584E4331', C_INT32_T)

  CHARACTER(LEN=512) :: arg_trials, arg_pts, out_tsv, dump_path
  INTEGER :: narg, n_trials, pts_per_trial, itrial, ipt, iqerr, i, j, ios, uout, ubin
  INTEGER(INT64) :: c0, c1, crate
  REAL(REAL64) :: dt_ms, t_init51_ms, t_init52_ms, t_init53_ms
  LOGICAL :: is_open, do_dump

  REAL :: sigma(NMSC), dir_rad(NMDC), dird_deg(NMDC)
  REAL :: aquad(NMSC, NMDC), xnl_out(NMSC, NMDC), diag_out(NMSC, NMDC)
  REAL :: xnl_51(NMSC, NMDC), xnl_52(NMSC, NMDC), xnl_53(NMSC, NMDC)
  REAL :: dep51(1), dep52(1), dep53(1)
  REAL :: f_low, f_high, freq, fp, s_j, alpha_j, gamma_j, sigma_j, arg_e, d_dir, theta, dth, cos2
  REAL :: sum_e51, sum_a51, sum_mx51, sum_my51
  REAL :: sum_e52, sum_a52, sum_mx52, sum_my52
  REAL :: sum_e53, sum_a53, sum_mx53, sum_my53
  REAL(C_FLOAT) :: c_sigma(NMSC), c_dir(NMDC)
  REAL(C_FLOAT) :: c_qk51(NMSC), c_qdk51(NMSC), c_qsig51(NMSC)
  REAL(C_FLOAT) :: c_qk53(NMSC), c_qdk53(NMSC), c_qsig53(NMSC)
  REAL(C_FLOAT) :: c_xnl51(NMSC, NMDC), c_xnl52(NMSC, NMDC), c_xnl53(NMSC, NMDC)
  REAL(C_FLOAT) :: c_chk51(4), c_chk52(4), c_chk53(4)
  REAL(REAL64), ALLOCATABLE :: ms51(:), ms52(:), ms53(:)

  narg = COMMAND_ARGUMENT_COUNT()
  IF (narg < 3 .OR. narg > 4) THEN
    WRITE (*, '(A)') 'Usage: xnl_serial_bench_driver <n_trials> <pts_per_trial> <out_tsv> [dump_cons.bin]'
    STOP 2
  END IF
  CALL GET_COMMAND_ARGUMENT(1, arg_trials)
  CALL GET_COMMAND_ARGUMENT(2, arg_pts)
  CALL GET_COMMAND_ARGUMENT(3, out_tsv)
  READ(arg_trials, *) n_trials
  READ(arg_pts, *) pts_per_trial
  IF (n_trials < 1 .OR. pts_per_trial < 1) STOP 3
  do_dump = (narg == 4)
  IF (do_dump) CALL GET_COMMAND_ARGUMENT(4, dump_path)

  ALLOCATE(ms51(n_trials), ms52(n_trials), ms53(n_trials))
  CALL SYSTEM_CLOCK(COUNT_RATE=crate)

  ! Initialize SWAN globals matching pristine serial swanmain.ftn defaults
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
  MDC       = NMDC
  MSC       = NMSC
  PWTAIL(1) = 4.0
  CALL init_constants

  ! Geometric frequency grid: 0.04 .. 1.0 Hz, MSC=31, full circle MDC=36
  f_low  = 0.04
  f_high = 1.00
  DO i = 1, NMSC
    freq = f_low * (f_high / f_low) ** (REAL(i - 1) / REAL(NMSC - 1))
    sigma(i) = PI2 * freq
  END DO
  d_dir = PI2 / REAL(NMDC)
  DO j = 1, NMDC
    dir_rad(j) = REAL(j - 1) * d_dir
    dird_deg(j) = dir_rad(j) * 180.0 / PI
  END DO

  ! Realistic JONSWAP (fp=0.125 Hz, gamma=3.3, Hs~2.0m) x cos^2 directional spectrum
  fp = 0.125
  alpha_j = 0.0081
  gamma_j = 3.3
  DO i = 1, NMSC
    freq = sigma(i) / PI2
    IF (freq <= fp) THEN
      sigma_j = 0.07
    ELSE
      sigma_j = 0.09
    END IF
    arg_e = -0.5 * ((freq - fp) / (sigma_j * fp)) ** 2
    s_j = alpha_j * (GRAV**2) / ((PI2**4) * (freq**5)) * EXP(-1.25 * (fp / freq)**4) * (gamma_j ** EXP(arg_e))
    DO j = 1, NMDC
      theta = dir_rad(j) - 0.35
      dth = COS(theta)
      IF (dth > 0.0) THEN
        cos2 = (2.0 / PI) * (dth ** 2)
      ELSE
        cos2 = 1.0E-6
      END IF
      ! Convert E(f, theta) to SWAN action density A(sigma, theta) = E(sigma, theta) / sigma
      aquad(i, j) = (s_j / PI2) * cos2 / sigma(i)
    END DO
  END DO

  iq_test = 0
  iq_stack = 0
  iq_trace = 0

  ! -------------------------------------------------------------------------
  ! Mode 1: IQUAD=51 (deep, d=50.0 m)
  ! -------------------------------------------------------------------------
  dep51(1) = 50.0
  CALL SYSTEM_CLOCK(c0)
  iqerr = 0
  CALL xnl_init(sigma, dird_deg, NMSC, NMDC, -PWTAIL(1), GRAV, dep51, 1, 1, 3, INODE, iqerr)
  CALL SYSTEM_CLOCK(c1)
  IF (iqerr /= 0) STOP 11
  t_init51_ms = REAL(c1 - c0, REAL64) * 1000.0_REAL64 / REAL(crate, REAL64)

  ! Warmup call
  xnl_out = 0.0; diag_out = 0.0; iqerr = 0
  CALL xnl_main(aquad, sigma, dir_rad, NMSC, NMDC, 50.0, 1, xnl_out, diag_out, INODE, iqerr)
  IF (iqerr /= 0) STOP 12
  xnl_51 = xnl_out
  c_qk51   = q_k(1:NMSC)
  c_qdk51  = q_dk(1:NMSC)
  c_qsig51 = q_sig(1:NMSC)
  CALL q_chkcons(xnl_51, NMSC, NMDC, sum_e51, sum_a51, sum_mx51, sum_my51)

  DO itrial = 1, n_trials
    CALL SYSTEM_CLOCK(c0)
    DO ipt = 1, pts_per_trial
      xnl_out = 0.0; diag_out = 0.0; iqerr = 0
      CALL xnl_main(aquad, sigma, dir_rad, NMSC, NMDC, 50.0, 1, xnl_out, diag_out, INODE, iqerr)
      IF (iqerr /= 0) STOP 13
    END DO
    CALL SYSTEM_CLOCK(c1)
    dt_ms = REAL(c1 - c0, REAL64) * 1000.0_REAL64 / REAL(crate, REAL64)
    ms51(itrial) = dt_ms / REAL(pts_per_trial, REAL64)
  END DO

  INQUIRE(UNIT=luq_log, OPENED=is_open); IF (is_open) CLOSE(luq_log)
  INQUIRE(UNIT=luq_prt, OPENED=is_open); IF (is_open) CLOSE(luq_prt)

  ! -------------------------------------------------------------------------
  ! Mode 2: IQUAD=52 (deep + WAM dscale at d=15.0 m)
  ! -------------------------------------------------------------------------
  dep52(1) = 15.0
  CALL SYSTEM_CLOCK(c0)
  iqerr = 0
  CALL xnl_init(sigma, dird_deg, NMSC, NMDC, -PWTAIL(1), GRAV, dep52, 1, 2, 3, INODE, iqerr)
  CALL SYSTEM_CLOCK(c1)
  IF (iqerr /= 0) STOP 21
  t_init52_ms = REAL(c1 - c0, REAL64) * 1000.0_REAL64 / REAL(crate, REAL64)

  xnl_out = 0.0; diag_out = 0.0; iqerr = 0
  CALL xnl_main(aquad, sigma, dir_rad, NMSC, NMDC, 15.0, 2, xnl_out, diag_out, INODE, iqerr)
  IF (iqerr /= 0) STOP 22
  xnl_52 = xnl_out
  CALL q_chkcons(xnl_52, NMSC, NMDC, sum_e52, sum_a52, sum_mx52, sum_my52)

  DO itrial = 1, n_trials
    CALL SYSTEM_CLOCK(c0)
    DO ipt = 1, pts_per_trial
      xnl_out = 0.0; diag_out = 0.0; iqerr = 0
      CALL xnl_main(aquad, sigma, dir_rad, NMSC, NMDC, 15.0, 2, xnl_out, diag_out, INODE, iqerr)
      IF (iqerr /= 0) STOP 23
    END DO
    CALL SYSTEM_CLOCK(c1)
    dt_ms = REAL(c1 - c0, REAL64) * 1000.0_REAL64 / REAL(crate, REAL64)
    ms52(itrial) = dt_ms / REAL(pts_per_trial, REAL64)
  END DO

  INQUIRE(UNIT=luq_log, OPENED=is_open); IF (is_open) CLOSE(luq_log)
  INQUIRE(UNIT=luq_prt, OPENED=is_open); IF (is_open) CLOSE(luq_prt)

  ! -------------------------------------------------------------------------
  ! Mode 3: IQUAD=53 (finite depth XC_HH at d=10.0 m)
  ! -------------------------------------------------------------------------
  dep53(1) = 10.0
  CALL SYSTEM_CLOCK(c0)
  iqerr = 0
  CALL xnl_init(sigma, dird_deg, NMSC, NMDC, -PWTAIL(1), GRAV, dep53, 1, 3, 3, INODE, iqerr)
  CALL SYSTEM_CLOCK(c1)
  IF (iqerr /= 0) STOP 31
  t_init53_ms = REAL(c1 - c0, REAL64) * 1000.0_REAL64 / REAL(crate, REAL64)

  xnl_out = 0.0; diag_out = 0.0; iqerr = 0
  CALL xnl_main(aquad, sigma, dir_rad, NMSC, NMDC, 10.0, 3, xnl_out, diag_out, INODE, iqerr)
  IF (iqerr /= 0) STOP 32
  xnl_53 = xnl_out
  c_qk53   = q_k(1:NMSC)
  c_qdk53  = q_dk(1:NMSC)
  c_qsig53 = q_sig(1:NMSC)
  CALL q_chkcons(xnl_53, NMSC, NMDC, sum_e53, sum_a53, sum_mx53, sum_my53)

  DO itrial = 1, n_trials
    CALL SYSTEM_CLOCK(c0)
    DO ipt = 1, pts_per_trial
      xnl_out = 0.0; diag_out = 0.0; iqerr = 0
      CALL xnl_main(aquad, sigma, dir_rad, NMSC, NMDC, 10.0, 3, xnl_out, diag_out, INODE, iqerr)
      IF (iqerr /= 0) STOP 33
    END DO
    CALL SYSTEM_CLOCK(c1)
    dt_ms = REAL(c1 - c0, REAL64) * 1000.0_REAL64 / REAL(crate, REAL64)
    ms53(itrial) = dt_ms / REAL(pts_per_trial, REAL64)
  END DO

  INQUIRE(UNIT=luq_log, OPENED=is_open); IF (is_open) CLOSE(luq_log)
  INQUIRE(UNIT=luq_prt, OPENED=is_open); IF (is_open) CLOSE(luq_prt)

  ! Write TSV timings
  uout = 43
  OPEN(UNIT=uout, FILE=TRIM(out_tsv), STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios)
  IF (ios /= 0) STOP 40
  WRITE(uout, '(A,F12.4,A,F12.4,A,F12.4)') '# init_ms: iquad51=', t_init51_ms, &
        ' iquad52=', t_init52_ms, ' iquad53=', t_init53_ms
  WRITE(uout, '(A)') 'trial	iquad51_ms_per_pt	iquad52_d15_ms_per_pt	iquad53_d10_ms_per_pt'
  DO itrial = 1, n_trials
    WRITE(uout, '(I4,A,F12.6,A,F12.6,A,F12.6)') itrial, CHAR(9), ms51(itrial), &
          CHAR(9), ms52(itrial), CHAR(9), ms53(itrial)
  END DO
  CLOSE(uout)

  ! Optional conservation binary dump
  IF (do_dump) THEN
    c_sigma = sigma
    c_dir   = dir_rad
    c_xnl51 = xnl_51
    c_xnl52 = xnl_52
    c_xnl53 = xnl_53
    c_chk51 = (/ sum_a51, sum_e51, sum_mx51, sum_my51 /)
    c_chk52 = (/ sum_a52, sum_e52, sum_mx52, sum_my52 /)
    c_chk53 = (/ sum_a53, sum_e53, sum_mx53, sum_my53 /)
    ubin = 44
    OPEN(UNIT=ubin, FILE=TRIM(dump_path), ACCESS='STREAM', FORM='UNFORMATTED', &
         STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios)
    IF (ios /= 0) STOP 41
    WRITE(ubin) K_CONS_MAGIC, INT(NMSC, C_INT32_T), INT(NMDC, C_INT32_T)
    WRITE(ubin) c_sigma, c_dir
    WRITE(ubin) c_qk51, c_qdk51, c_qsig51, c_xnl51, c_chk51
    WRITE(ubin) c_xnl52, c_chk52
    WRITE(ubin) c_qk53, c_qdk53, c_qsig53, c_xnl53, c_chk53
    CLOSE(ubin)
  END IF

  DEALLOCATE(ms51, ms52, ms53)
  WRITE (*, '(A)') '[PASS] xnl_serial_bench_driver completed'
END PROGRAM xnl_serial_bench_driver
