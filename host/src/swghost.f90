! swghost.f90 — SWAN_GPU host glue: the dispatch seam between SWAN's Fortran front end and libswg.
!
! SWAN 41.51 swanmain.ftn:751-775 (the SWCOMP / SwanCompUnstruc call site). host/patches wraps that
! call:   IF (SWGPRE(AC1, COMPDA, CROSS, BGRIDP, IT)) THEN <original solver call> ENDIF ; CALL SWGPST(...)
!
! SWGPRE hands the normalized state (after ERRCHK and boundary preparation) to the core through the C
! ABI in src/abi/swg.h: effective options, grids, the structured visitation metadata and the mutable
! solve state, each with explicit type, extents, lower bounds, unit and sentinel. The core's gate
! decides; in milestone M0 every path is cpu-only, so SWGPRE returns .TRUE. and SWAN's own solver runs
! the whole solve. Nothing here changes a value the Fortran solver reads.
!
! Free-form Fortran 2008, compiled by SWAN's Makefile with the same flags as the rest of the host.
MODULE SWGHOST
  USE, INTRINSIC :: ISO_C_BINDING
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: SWGPRE, SWGPST

  ! mirror of src/abi/swg.h (checked at run time through swg_abi_version)
  INTEGER(C_INT32_T), PARAMETER :: HOST_ABI_VERSION = 3
  INTEGER(C_INT32_T), PARAMETER :: SWG_CASE = 1, SWG_STEP = 2, SWG_STATE = 3
  INTEGER(C_INT32_T), PARAMETER :: SWG_I32 = 1, SWG_F32 = 2, SWG_F64 = 3
  INTEGER(C_INT32_T), PARAMETER :: SWG_OK = 0, SWG_CPU_PATH = 1
  INTEGER(C_INT32_T), PARAMETER :: SWG_UNTIL_SOLVE = 3
  INTEGER(C_INT32_T), PARAMETER :: SWG_TO_HOST = 1, SWG_FROM_HOST = 2

  TYPE(C_PTR), SAVE :: HANDLE = C_NULL_PTR   ! handle of the solve being dispatched
  LOGICAL, SAVE     :: CPUPATH = .FALSE.     ! the Fortran solver runs this solve
  INTEGER(C_INT32_T), SAVE :: NERR = 0       ! first error status of the current spec build
  ! what failed first while no handle could carry the reason: field, shape, swg_last_error()
  CHARACTER(LEN=200), SAVE :: ERRTXT = ' '
  ! canonical empty entry for an optional host array that SWAN did not allocate (extent 0, no data)
  INTEGER(C_INT32_T), SAVE, TARGET :: NOI32(1) = 0
  ! Explicit predecessor (ABI 3): name of the end state the core handed over in the last dispatch, and
  ! the time step of that dispatch. 0 = the last dispatch left no such state.
  INTEGER(C_INT64_T), SAVE :: PRED_TOKEN = 0
  INTEGER, SAVE            :: PRED_IT = 0

  ! structured visitation metadata (borrowed by the spec, hence module storage)
  INTEGER(C_INT32_T), SAVE, TARGET :: SWP_IX1(4), SWP_IX2(4), SWP_IY1(4), SWP_IY2(4)
  INTEGER(C_INT32_T), SAVE, TARGET :: SWP_KSX(4), SWP_KSY(4), SWP_IYSTEP(4)
  ! unstructured (OPTG = 5) topology and sweep metadata copied out of SWAN's grid objects (borrowed by the
  ! spec, hence module storage; reallocated per dispatch, lane m4-unstruct-dag, ADR-0007)
  REAL, SAVE, ALLOCATABLE, TARGET :: UNS_XY(:,:)                       ! (2, nverts) VERTX, VERTY
  INTEGER(C_INT32_T), SAVE, ALLOCATABLE, TARGET :: UNS_VATTI(:,:)      ! (2, nverts) VMARKER, VBC
  INTEGER(C_INT32_T), SAVE, ALLOCATABLE, TARGET :: UNS_CELLV(:,:)      ! (3, ncells) CELLV1..CELLV3
  INTEGER(C_INT32_T), SAVE, ALLOCATABLE, TARGET :: UNS_VCPTR(:)        ! (nverts+1) CSR, 1-based
  INTEGER(C_INT32_T), SAVE, ALLOCATABLE, TARGET :: UNS_VCELL(:)        ! (nnz) cells around vertices, jc order
  INTEGER(C_INT32_T), SAVE, ALLOCATABLE, TARGET :: UNS_MASK(:,:)       ! (nnz, nsweep) cell in sweep, n = nsweep
  INTEGER(C_INT32_T), SAVE, ALLOCATABLE, TARGET :: UNS_MASK1(:)        ! (nnz) cell in sweep, n = 1
  ! copies of SwanCompdata's vlist, flist, fptr, nfront (SWAN declares them without TARGET)
  INTEGER(C_INT32_T), SAVE, ALLOCATABLE, TARGET :: UNS_VLIST(:,:), UNS_FLIST(:,:), UNS_FPTR(:,:), UNS_NFRONT(:)

  INTERFACE
    FUNCTION swg_abi_version() BIND(C, NAME='swg_abi_version') RESULT(V)
      IMPORT :: C_INT32_T
      INTEGER(C_INT32_T) :: V
    END FUNCTION
    FUNCTION swg_spec_new(SPEC) BIND(C, NAME='swg_spec_new') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), INTENT(OUT) :: SPEC
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_free(SPEC) BIND(C, NAME='swg_spec_free') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: SPEC
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_put_i32(SPEC, NAME, KLASS, VAL) BIND(C, NAME='swg_spec_put_i32') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_CHAR
      TYPE(C_PTR), VALUE :: SPEC
      CHARACTER(KIND=C_CHAR), INTENT(IN) :: NAME(*)
      INTEGER(C_INT32_T), VALUE :: KLASS, VAL
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_put_logical(SPEC, NAME, KLASS, VAL) BIND(C, NAME='swg_spec_put_logical') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_CHAR
      TYPE(C_PTR), VALUE :: SPEC
      CHARACTER(KIND=C_CHAR), INTENT(IN) :: NAME(*)
      INTEGER(C_INT32_T), VALUE :: KLASS, VAL
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_put_f32(SPEC, NAME, KLASS, UNIT, VAL) BIND(C, NAME='swg_spec_put_f32') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_CHAR, C_FLOAT
      TYPE(C_PTR), VALUE :: SPEC
      CHARACTER(KIND=C_CHAR), INTENT(IN) :: NAME(*), UNIT(*)
      INTEGER(C_INT32_T), VALUE :: KLASS
      REAL(C_FLOAT), VALUE :: VAL
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_put_f64(SPEC, NAME, KLASS, UNIT, VAL) BIND(C, NAME='swg_spec_put_f64') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_CHAR, C_DOUBLE
      TYPE(C_PTR), VALUE :: SPEC
      CHARACTER(KIND=C_CHAR), INTENT(IN) :: NAME(*), UNIT(*)
      INTEGER(C_INT32_T), VALUE :: KLASS
      REAL(C_DOUBLE), VALUE :: VAL
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_put_text(SPEC, NAME, KLASS, TEXT) BIND(C, NAME='swg_spec_put_text') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_CHAR
      TYPE(C_PTR), VALUE :: SPEC
      CHARACTER(KIND=C_CHAR), INTENT(IN) :: NAME(*), TEXT(*)
      INTEGER(C_INT32_T), VALUE :: KLASS
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_put_array(SPEC, NAME, KLASS, DTYPE, RANK, SHP, LBND, UNIT, HASSEN, SENTINEL, DATA) &
        BIND(C, NAME='swg_spec_put_array') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_INT64_T, C_CHAR
      TYPE(C_PTR), VALUE :: SPEC
      CHARACTER(KIND=C_CHAR), INTENT(IN) :: NAME(*), UNIT(*)
      INTEGER(C_INT32_T), VALUE :: KLASS, DTYPE, RANK, HASSEN
      INTEGER(C_INT64_T), INTENT(IN) :: SHP(*), LBND(*)
      INTEGER(C_INT64_T), VALUE :: SENTINEL
      TYPE(C_PTR), VALUE :: DATA
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_spec_put_predecessor(SPEC, TOKEN) BIND(C, NAME='swg_spec_put_predecessor') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_INT64_T
      TYPE(C_PTR), VALUE :: SPEC
      INTEGER(C_INT64_T), VALUE :: TOKEN
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_state_token(H, TOKEN) BIND(C, NAME='swg_state_token') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_INT64_T
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT64_T), INTENT(OUT) :: TOKEN
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_create(SPEC, H) BIND(C, NAME='swg_create') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: SPEC
      TYPE(C_PTR), INTENT(OUT) :: H
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_admitted(H) BIND(C, NAME='swg_admitted') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_advance(H, UNTIL, BACKEND) BIND(C, NAME='swg_advance') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT32_T), VALUE :: UNTIL
      INTEGER(C_INT32_T), INTENT(OUT) :: BACKEND
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_snapshot(H) BIND(C, NAME='swg_snapshot') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_restore(H) BIND(C, NAME='swg_restore') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_sync(H, HOST, COLUMNS, DIRECTION, EPOCH) BIND(C, NAME='swg_sync') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_INT64_T, C_CHAR
      TYPE(C_PTR), VALUE :: H, HOST
      CHARACTER(KIND=C_CHAR), INTENT(IN) :: COLUMNS(*)
      INTEGER(C_INT32_T), VALUE :: DIRECTION
      INTEGER(C_INT64_T), INTENT(OUT) :: EPOCH
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_destroy(H) BIND(C, NAME='swg_destroy') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_last_error() BIND(C, NAME='swg_last_error') RESULT(TXT)
      IMPORT :: C_PTR
      TYPE(C_PTR) :: TXT
    END FUNCTION
    ! C standard library strlen (ISO C 7.24.6.3): the extent of the NUL-terminated text of swg_last_error()
    FUNCTION c_strlen(S) BIND(C, NAME='strlen') RESULT(N)
      IMPORT :: C_PTR, C_SIZE_T
      TYPE(C_PTR), VALUE :: S
      INTEGER(C_SIZE_T) :: N
    END FUNCTION
    FUNCTION swg_solve_iterations(H) BIND(C, NAME='swg_solve_iterations') RESULT(N)
      IMPORT :: C_PTR, C_INT32_T
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT32_T) :: N
    END FUNCTION
    FUNCTION swg_solve_iteration(H, ITER, ACCUR) BIND(C, NAME='swg_solve_iteration') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_FLOAT
      TYPE(C_PTR), VALUE :: H
      INTEGER(C_INT32_T), VALUE :: ITER
      REAL(C_FLOAT), INTENT(OUT) :: ACCUR
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
    FUNCTION swg_reason(H, BUF, LENBUF) BIND(C, NAME='swg_reason') RESULT(ST)
      IMPORT :: C_PTR, C_INT32_T, C_CHAR
      TYPE(C_PTR), VALUE :: H
      CHARACTER(KIND=C_CHAR), INTENT(OUT) :: BUF(*)
      INTEGER(C_INT32_T), VALUE :: LENBUF
      INTEGER(C_INT32_T) :: ST
    END FUNCTION
  END INTERFACE

CONTAINS

  ! ---------------------------------------------------------------------------------------------
  ! .TRUE.  → the caller runs SWAN's own solver for this solve (whole-solve CPU path)
  ! .FALSE. → the core solved it (not reachable in M0) or a fatal error was raised through MSGERR
  LOGICAL FUNCTION SWGPRE(AC1, COMPDA, CROSS, BGRIDP, IT)
    USE SWCOMM3, ONLY: NSTATC
    REAL, INTENT(INOUT), TARGET, CONTIGUOUS    :: AC1(:,:,:), COMPDA(:,:)
    INTEGER, INTENT(INOUT), TARGET, CONTIGUOUS :: CROSS(:), BGRIDP(:)
    INTEGER, INTENT(IN) :: IT
    TYPE(C_PTR) :: SPEC
    INTEGER(C_INT32_T) :: ST, ST2, BACKEND
    INTEGER(C_INT64_T) :: EPOCH
    LOGICAL :: TOOK
    CHARACTER(LEN=160) :: TXT

    SWGPRE  = .FALSE.
    CPUPATH = .FALSE.
    HANDLE  = C_NULL_PTR
    IF (swg_abi_version() /= HOST_ABI_VERSION) THEN
      CALL MSGERR(4, 'SWAN_GPU: libswg ABI version does not match the host glue')
      RETURN
    END IF
    NERR = 0
    ERRTXT = ' '
    ST = swg_spec_new(SPEC)
    IF (ST < 0) THEN
      CALL LASTERR(TXT)
      CALL SETERR(ST, 'cannot create the dispatch spec: '//TRIM(TXT))
      CALL FATAL(ST)
      RETURN
    END IF
    CALL PUT_CASE(SPEC, CROSS, BGRIDP)
    CALL PUT_STEP(SPEC, IT)
    CALL PUT_STATE(SPEC, AC1, COMPDA)
    ! Explicit predecessor. The host attests the chain only where SWAN's own time loop guarantees it:
    ! the previous dispatch was solved by the core and handed over (PRED_TOKEN), this dispatch is the
    ! next time step of a nonstationary run (IT = PRED_IT + 1). Every time loop starts with the dispatch
    ! IT = 1 (swanmain.ftn:613/629 IT0 = 0 | 1, :753 solve only for IT > 0), so IT = PRED_IT + 1 >= 2 is a
    ! later step of the SAME loop, and between the two dispatches the loop executes only swanmain.ftn
    ! :771-742: HSOBND and SWOUTP (read AC2), the IEM surf beat (LSRFB: refused by the slice), and
    ! SNEXTI (:7160-7228), which the core replays on the device. Anything else — another COMPUTE, INIT,
    ! a hotfile, a solve on the Fortran path — gets no token: the state is uploaded.
    IF (PRED_TOKEN /= 0 .AND. NSTATC == 1 .AND. IT == PRED_IT + 1) THEN
      CALL CHK(swg_spec_put_predecessor(SPEC, PRED_TOKEN), 'PREDECESSOR')
    END IF
    PRED_TOKEN = 0
    ST = NERR
    IF (ST >= 0) ST = swg_create(SPEC, HANDLE)
    IF (ST >= 0) THEN
      TOOK = .FALSE.
      IF (swg_admitted(HANDLE) == 1) THEN
        ! the device may make progress and then meet an unvalidated path: keep the pre-solve state
        ST = swg_snapshot(HANDLE)
        TOOK = ST == SWG_OK
      END IF
      IF (ST >= 0) ST = swg_advance(HANDLE, SWG_UNTIL_SOLVE, BACKEND)
      IF (ST == SWG_CPU_PATH) THEN
        IF (TOOK) THEN
          ST2 = swg_restore(HANDLE)
          IF (ST2 < 0) ST = ST2
        END IF
        IF (ST == SWG_CPU_PATH) THEN
          SWGPRE  = .TRUE.
          CPUPATH = .TRUE.
        END IF
      ELSE IF (ST == SWG_OK) THEN
        ! the core solved: hand the state columns to the host consumers (output, HSOBND, next COMPUTE)
        ST = swg_sync(HANDLE, SPEC, CSTR('*'), SWG_TO_HOST, EPOCH)
        IF (ST == SWG_OK) THEN
          ! the name of the handed-over end state, for the next time step (nonstationary chains only)
          IF (NSTATC == 1) THEN
            ST2 = swg_state_token(HANDLE, PRED_TOKEN)
            IF (ST2 /= SWG_OK) PRED_TOKEN = 0
          ELSE
            PRED_TOKEN = 0
          END IF
          PRED_IT = IT
          ! ... and write the lines SWCOMP writes for this solve
          CALL SOLVE_PRINT(IT)
        END IF
      END IF
    END IF
    IF (C_ASSOCIATED(HANDLE)) CALL NOTE(ST, BACKEND)
    IF (ST < 0) CALL FATAL(ST)
    ST2 = swg_spec_free(SPEC)
  END FUNCTION SWGPRE

  ! ---------------------------------------------------------------------------------------------
  ! PRINT/SCREEN lines of a solve the core ran — the statements of SWAN 41.51 SWCOMP with their
  ! formats and conditions: swancom1.ftn:1008 (SWPRSET), 1892-1908 (formats 313-315, per sweep),
  ! 2327-2337 (formats 112/113, per iteration). The iteration log comes from the core.
  SUBROUTINE SOLVE_PRINT(IT)
    USE OCPCOMM4
    USE SWCOMM1
    USE SWCOMM2
    USE SWCOMM3
    USE SWCOMM4
    USE M_PARALL, ONLY: IAMMASTER
    USE M_GENARR, ONLY: SPCSIG, SPCDIR
    INTEGER, INTENT(IN) :: IT
    INTEGER :: ITER, SWPDIR, NITER, KWIND, KWCAP, KQUAD
    INTEGER(C_INT32_T) :: ST
    REAL(C_FLOAT) :: ACCUR
    REAL :: GRWOLD, ALFAT
    LOGICAL :: PRECOR
    IF (IT .EQ. 1 .AND. ITEST.GE.1) CALL SWPRSET (SPCSIG,SPCDIR)
    PRECOR = (IWIND.GE.3 .AND. NSTATC.EQ.0 .AND. ICOND.NE.4)
    KWIND = IWIND
    KWCAP = IWCAP
    KQUAD = IQUAD
    GRWOLD = PNUMS(20)
    ALFAT = PNUMS(30)
    NITER = swg_solve_iterations(HANDLE)
    DO ITER = 1, NITER
      IF (PRECOR) THEN
        IF (ITER .EQ. 1) THEN
          KWIND = IWIND
          KWCAP = IWCAP
          KQUAD = IQUAD
          GRWOLD = PNUMS(20)
          ALFAT = PNUMS(30)
          IWIND = 2
          IWCAP = 0
          IQUAD = 0
          PNUMS(20) = 1.E22
          PNUMS(30) = 0.
        ELSE IF (ITER .EQ. 2) THEN
          IWIND = KWIND
          IWCAP = KWCAP
          IQUAD = KQUAD
          PNUMS(20) = GRWOLD
          PNUMS(30) = ALFAT
        END IF
      END IF
      IF (PRECOR .AND. ITER .LE. 2) THEN
        WRITE(PRINTF,*)' -----------------------------------------', &
                       '----------------------'
        IF (ITER .EQ. 1) THEN
          WRITE(PRINTF,*) ' First guess by 2nd generation model', &
                          ' flags for first iteration:'
        ELSE IF (ITER .EQ. 2) THEN
          WRITE(PRINTF,*) ' Options given by user are activated', &
                          ' for proceeding calculation:'
        END IF
        WRITE(PRINTF,2001) ITER, PNUMS(20), PNUMS(30)
        WRITE(PRINTF,2002) IWIND, IWCAP, IQUAD
        WRITE(PRINTF,2003) ITRIAD, IBOT , ISURF
        WRITE(PRINTF,2005) IVEG, ITURBV, IMUD, IBRAG
        WRITE(PRINTF,2006) IICE, ICEWIND
        WRITE(PRINTF,*)' -----------------------------------------', &
                       '----------------------'
      END IF
      DO SWPDIR = 1, 4
        IF (SCREEN.NE.PRINTF) THEN
          IF (NSTATC.EQ.1) THEN
            IF (IAMMASTER) WRITE(SCREEN,313) CHTIME, IT, ITER, SWPDIR
          ELSE
            WRITE(PRINTF,314) ITER, SWPDIR
            IF (IAMMASTER) THEN
              IF (SWPDIR.EQ.1) THEN
                WRITE(SCREEN,314) ITER, SWPDIR
              ELSE
                WRITE(SCREEN,315) ITER, SWPDIR
              END IF
            END IF
          ENDIF
        ENDIF
      END DO
      ST = swg_solve_iteration(HANDLE, INT(ITER, C_INT32_T), ACCUR)
      IF (ST /= SWG_OK) THEN
        CALL MSGERR(4, 'SWAN_GPU: iteration log of the core is not readable')
        RETURN
      END IF
      ! SWAN 41.51 swancom1.ftn:2347 SWCOMP: saved module state of the iteration loop that a later
      ! Fortran solve reads (BKD breaker index, swancom1.ftn:5953). Never reset on fallback: the
      ! Fortran loop then applies the same statement itself.
      IF (MODGAM .AND. ACCUR.GE.PNUMS(37)) MODGAM = .FALSE.
      IF (PNUMS(21).EQ.1. .AND. ITER.EQ.1) THEN
        WRITE(PRINTF,113)
        IF (NSTATC.EQ.0.AND.IAMMASTER) WRITE(SCREEN,113)
      ELSE
        WRITE(PRINTF,112) ACCUR,PNUMS(4)
        IF (NSTATC.EQ.0.AND.IAMMASTER) WRITE(SCREEN,112) ACCUR,PNUMS(4)
      END IF
    END DO
 313 FORMAT ('+time ', A18, ', step ',I6, '; iteration ',I4, '; sweep ',I1)
 314 FORMAT (' iteration ', I4, '; sweep ', I1)
 315 FORMAT ('+iteration ', I4, '; sweep ', I1)
 112 FORMAT(' accuracy OK in ',F6.2,' % of wet grid points (',F6.2,' % required)',/ )
 113 FORMAT(' not possible to compute, first iteration',/)
 2001 FORMAT('  ITER    ',I4,' GRWMX    ',E12.4,' ALFA     ',E12.4)
 2002 FORMAT('  IWIND   ',I4,' IWCAP   ',I4,' IQUAD   ',I4)
 2003 FORMAT('  ITRIAD  ',I4,' IBOT    ',I4,' ISURF   ',I4)
 2005 FORMAT('  IVEG    ',I4,' ITURBV  ',I4,' IMUD    ',I4,'        IBRAG ',I4)
 2006 FORMAT('  IICE    ',I4,' ICEWIND   ',F5.2)
  END SUBROUTINE SOLVE_PRINT

  ! ---------------------------------------------------------------------------------------------
  ! One line per solve in PRINT with the exact prefix ' SWG: ' (backend, reason). The run record
  ! (swg_run.jsonl) stays authoritative; output comparisons against serial SWAN drop these lines and
  ! assert that their number equals the number of solves.
  SUBROUTINE NOTE(ST, BACKEND)
    USE OCPCOMM4, ONLY: PRINTF
    INTEGER(C_INT32_T), INTENT(IN) :: ST, BACKEND
    CHARACTER(LEN=240) :: MSG
    CHARACTER(LEN=8) :: NAME
    IF (ST < 0) THEN
      NAME = 'none'
    ELSE IF (ST == SWG_CPU_PATH .OR. BACKEND == 0) THEN
      NAME = 'fortran'
    ELSE IF (BACKEND == 1) THEN
      NAME = 'cpu'
    ELSE
      NAME = 'cuda'
    END IF
    CALL REASON(MSG)
    WRITE (PRINTF, '(A)') ' SWG: solve backend='//TRIM(NAME)//' reason='//TRIM(MSG)
  END SUBROUTINE NOTE

  ! reason text of the current dispatch: a failure of the spec build recorded by CHK (it stopped
  ! the dispatch before the core saw the spec, so no handle carries it), else the handle's gate
  ! verdict or error; blank only when neither exists
  SUBROUTINE REASON(MSG)
    CHARACTER(LEN=*), INTENT(OUT) :: MSG
    CHARACTER(KIND=C_CHAR) :: BUF(240)
    INTEGER :: I
    INTEGER(C_INT32_T) :: ST2
    MSG = ERRTXT
    IF (LEN_TRIM(MSG) > 0 .OR. .NOT. C_ASSOCIATED(HANDLE)) RETURN
    ST2 = swg_reason(HANDLE, BUF, INT(SIZE(BUF), C_INT32_T))
    IF (ST2 /= SWG_OK) RETURN
    DO I = 1, MIN(SIZE(BUF), LEN(MSG))
      IF (BUF(I) == C_NULL_CHAR) EXIT
      MSG(I:I) = BUF(I)
    END DO
  END SUBROUTINE REASON

  ! text of swg_last_error(): the core's error of the calling thread for calls without a handle.
  ! The core guarantees only the NUL-terminated extent of that string (src/abi/abi.cpp, c_str()), so
  ! the Fortran pointer is associated with exactly the M = MIN(strlen, LEN(MSG)) characters that are
  ! copied, never with the width of MSG (Fortran 2018 18.2.3.3: the shape must lie inside the C object).
  SUBROUTINE LASTERR(MSG)
    CHARACTER(LEN=*), INTENT(OUT) :: MSG
    TYPE(C_PTR) :: P
    CHARACTER(KIND=C_CHAR), POINTER :: BUF(:)
    INTEGER(C_SIZE_T) :: N
    INTEGER :: I, M
    MSG = ' '
    P = swg_last_error()
    IF (.NOT. C_ASSOCIATED(P)) RETURN
    N = c_strlen(P)
    IF (N <= 0_C_SIZE_T) RETURN                    ! empty text (size_t above HUGE(N) wraps negative: no text)
    M = INT(MIN(N, INT(LEN(MSG), C_SIZE_T)))       ! compared in C_SIZE_T: M <= LEN(MSG) fits a default INTEGER
    CALL C_F_POINTER(P, BUF, (/ M /))
    DO I = 1, M
      MSG(I:I) = BUF(I)
    END DO
  END SUBROUTINE LASTERR

  ! ---------------------------------------------------------------------------------------------
  ! after the solve: hand the host-solved state back (epoch) and close the dispatch
  SUBROUTINE SWGPST(AC1, COMPDA)
    REAL, INTENT(INOUT), TARGET, CONTIGUOUS :: AC1(:,:,:), COMPDA(:,:)
    TYPE(C_PTR) :: SPEC
    INTEGER(C_INT32_T) :: ST, ST2
    INTEGER(C_INT64_T) :: EPOCH
    LOGICAL, EXTERNAL :: STPNOW

    IF (.NOT. C_ASSOCIATED(HANDLE)) RETURN
    IF (CPUPATH .AND. .NOT. STPNOW()) THEN
      NERR = 0
      ERRTXT = ' '
      ST = swg_spec_new(SPEC)
      IF (ST >= 0) THEN
        CALL PUT_STATE(SPEC, AC1, COMPDA)
        ST = NERR
        IF (ST >= 0) ST = swg_sync(HANDLE, SPEC, CSTR('*'), SWG_FROM_HOST, EPOCH)
        IF (ST < 0) CALL FATAL(ST)
        ST2 = swg_spec_free(SPEC)
      END IF
    END IF
    ST = swg_destroy(HANDLE)
    HANDLE  = C_NULL_PTR
    CPUPATH = .FALSE.
  END SUBROUTINE SWGPST

  ! ---------------------------------------------------------------------------------------------
  ! the reason is never blank: the recorded spec failure, else the handle's text, else
  ! swg_last_error() (a failure of swg_create itself, before a handle exists)
  SUBROUTINE FATAL(ST)
    INTEGER(C_INT32_T), INTENT(IN) :: ST
    CHARACTER(LEN=240) :: MSG
    CHARACTER(LEN=12) :: CODE
    CALL REASON(MSG)
    IF (LEN_TRIM(MSG) == 0) CALL LASTERR(MSG)
    IF (LEN_TRIM(MSG) == 0) MSG = 'no error text from libswg'
    WRITE (CODE, '(I0)') ST
    CALL MSGERR(4, 'SWAN_GPU dispatch failed (status '//TRIM(CODE)//'): '//TRIM(MSG))
  END SUBROUTINE FATAL

  FUNCTION CSTR(S) RESULT(C)
    CHARACTER(LEN=*), INTENT(IN) :: S
    CHARACTER(KIND=C_CHAR, LEN=LEN_TRIM(S)+1) :: C
    C = TRIM(S)//C_NULL_CHAR
  END FUNCTION CSTR

  ! Status of one spec call. The first failure keeps its status and, because no handle exists yet,
  ! its context for REASON: field name, shape (arrays) and the core's swg_last_error() text.
  SUBROUTINE CHK(ST, NAME, SHP)
    INTEGER(C_INT32_T), INTENT(IN) :: ST
    CHARACTER(LEN=*), INTENT(IN) :: NAME
    INTEGER(C_INT64_T), INTENT(IN), OPTIONAL :: SHP(:)
    CHARACTER(LEN=160) :: TXT
    CHARACTER(LEN=96) :: DIMS
    INTEGER :: I, K
    IF (ST >= 0 .OR. NERR /= 0) RETURN
    CALL LASTERR(TXT)
    IF (LEN_TRIM(TXT) == 0) TXT = 'no error text from libswg'
    DIMS = 'scalar'
    IF (PRESENT(SHP)) THEN
      DIMS = 'shape ('
      K = 8
      DO I = 1, SIZE(SHP)
        IF (I > 1) THEN
          DIMS(K:K) = ','
          K = K+1
        END IF
        WRITE (DIMS(K:), '(I0)') SHP(I)
        K = LEN_TRIM(DIMS)+1
      END DO
      DIMS(K:K) = ')'
    END IF
    CALL SETERR(ST, "field '"//TRIM(NAME)//"' "//TRIM(DIMS)//': '//TRIM(TXT))
  END SUBROUTINE CHK

  ! record the first failure of the current spec build (status + text)
  SUBROUTINE SETERR(ST, TXT)
    INTEGER(C_INT32_T), INTENT(IN) :: ST
    CHARACTER(LEN=*), INTENT(IN) :: TXT
    IF (NERR /= 0) RETURN
    NERR = ST
    ERRTXT = TXT
  END SUBROUTINE SETERR

  ! .TRUE. if a host array the core needs is allocated; otherwise the spec build fails closed with
  ! the field name (never SIZE/C_LOC of an unallocated array)
  LOGICAL FUNCTION NEED(ALLOC, NAME)
    LOGICAL, INTENT(IN) :: ALLOC
    CHARACTER(LEN=*), INTENT(IN) :: NAME
    NEED = ALLOC
    IF (.NOT. ALLOC) CALL SETERR(-1_C_INT32_T, "field '"//TRIM(NAME)//"' is not allocated by SWAN")
  END FUNCTION NEED

  SUBROUTINE PUTI(SPEC, NAME, KLASS, VAL)
    TYPE(C_PTR), INTENT(IN) :: SPEC
    CHARACTER(LEN=*), INTENT(IN) :: NAME
    INTEGER(C_INT32_T), INTENT(IN) :: KLASS
    INTEGER, INTENT(IN) :: VAL
    CALL CHK(swg_spec_put_i32(SPEC, CSTR(NAME), KLASS, INT(VAL, C_INT32_T)), NAME)
  END SUBROUTINE PUTI

  SUBROUTINE PUTL(SPEC, NAME, KLASS, VAL)
    TYPE(C_PTR), INTENT(IN) :: SPEC
    CHARACTER(LEN=*), INTENT(IN) :: NAME
    INTEGER(C_INT32_T), INTENT(IN) :: KLASS
    LOGICAL, INTENT(IN) :: VAL
    ! canonical logical: 0 | 1, never the compiler's bit pattern
    CALL CHK(swg_spec_put_logical(SPEC, CSTR(NAME), KLASS, MERGE(1_C_INT32_T, 0_C_INT32_T, VAL)), NAME)
  END SUBROUTINE PUTL

  SUBROUTINE PUTR(SPEC, NAME, KLASS, UNIT, VAL)
    TYPE(C_PTR), INTENT(IN) :: SPEC
    CHARACTER(LEN=*), INTENT(IN) :: NAME, UNIT
    INTEGER(C_INT32_T), INTENT(IN) :: KLASS
    REAL, INTENT(IN) :: VAL
    IF (STORAGE_SIZE(VAL) == 32) THEN
      CALL CHK(swg_spec_put_f32(SPEC, CSTR(NAME), KLASS, CSTR(UNIT), REAL(VAL, C_FLOAT)), NAME)
    ELSE
      CALL CHK(swg_spec_put_f64(SPEC, CSTR(NAME), KLASS, CSTR(UNIT), REAL(VAL, C_DOUBLE)), NAME)
    END IF
  END SUBROUTINE PUTR

  SUBROUTINE PUTD(SPEC, NAME, KLASS, UNIT, VAL)
    TYPE(C_PTR), INTENT(IN) :: SPEC
    CHARACTER(LEN=*), INTENT(IN) :: NAME, UNIT
    INTEGER(C_INT32_T), INTENT(IN) :: KLASS
    REAL(KIND=8), INTENT(IN) :: VAL
    CALL CHK(swg_spec_put_f64(SPEC, CSTR(NAME), KLASS, CSTR(UNIT), REAL(VAL, C_DOUBLE)), NAME)
  END SUBROUTINE PUTD

  ! default-REAL array of any rank, passed with its extents; storage order is Fortran's
  SUBROUTINE PUTRA(SPEC, NAME, KLASS, UNIT, A, RANK, SHP)
    TYPE(C_PTR), INTENT(IN) :: SPEC
    CHARACTER(LEN=*), INTENT(IN) :: NAME, UNIT
    INTEGER(C_INT32_T), INTENT(IN) :: KLASS
    REAL, INTENT(IN), TARGET :: A(*)
    INTEGER, INTENT(IN) :: RANK, SHP(RANK)
    INTEGER(C_INT64_T) :: S8(4), L8(4)
    INTEGER(C_INT32_T) :: DT
    TYPE(C_PTR) :: P
    S8 = 1
    L8 = 1
    S8(1:RANK) = INT(SHP, C_INT64_T)
    DT = MERGE(SWG_F32, SWG_F64, STORAGE_SIZE(A) == 32)
    P = C_NULL_PTR
    IF (PRODUCT(S8(1:RANK)) > 0) P = C_LOC(A)
    CALL CHK(swg_spec_put_array(SPEC, CSTR(NAME), KLASS, DT, INT(RANK, C_INT32_T), S8, L8, &
                                CSTR(UNIT), 0_C_INT32_T, 0_C_INT64_T, P), NAME, S8(1:RANK))
  END SUBROUTINE PUTRA

  SUBROUTINE PUTR1(SPEC, NAME, KLASS, UNIT, A, N)
    TYPE(C_PTR), INTENT(IN) :: SPEC
    CHARACTER(LEN=*), INTENT(IN) :: NAME, UNIT
    INTEGER(C_INT32_T), INTENT(IN) :: KLASS
    INTEGER, INTENT(IN) :: N
    REAL, INTENT(IN), TARGET :: A(N)
    CALL PUTRA(SPEC, NAME, KLASS, UNIT, A, 1, (/ N /))
  END SUBROUTINE PUTR1

  ! default-INTEGER array; SENTINEL < 0 means none
  SUBROUTINE PUTIA(SPEC, NAME, KLASS, A, RANK, SHP, SENTINEL)
    TYPE(C_PTR), INTENT(IN) :: SPEC
    CHARACTER(LEN=*), INTENT(IN) :: NAME
    INTEGER(C_INT32_T), INTENT(IN) :: KLASS
    INTEGER(C_INT32_T), INTENT(IN), TARGET :: A(*)
    INTEGER, INTENT(IN) :: RANK, SHP(RANK), SENTINEL
    INTEGER(C_INT64_T) :: S8(4), L8(4)
    TYPE(C_PTR) :: P
    S8 = 1
    L8 = 1
    S8(1:RANK) = INT(SHP, C_INT64_T)
    P = C_NULL_PTR
    IF (PRODUCT(S8(1:RANK)) > 0) P = C_LOC(A)
    CALL CHK(swg_spec_put_array(SPEC, CSTR(NAME), KLASS, SWG_I32, INT(RANK, C_INT32_T), S8, L8, &
                                CSTR(' '), MERGE(1_C_INT32_T, 0_C_INT32_T, SENTINEL >= 0), &
                                INT(MAX(SENTINEL, 0), C_INT64_T), P), NAME, S8(1:RANK))
  END SUBROUTINE PUTIA

  ! ---------------------------------------------------------------------------------------------
  ! immutable case data: effective options after ERRCHK, grids, visitation metadata
  SUBROUTINE PUT_CASE(SPEC, CROSS, BGRIDP)
    USE OCPCOMM2, ONLY: VERTXT
    USE OCPCOMM4, ONLY: ITEST, ITRACE
    USE SWCOMM1
    USE SWCOMM2
    USE SWCOMM3
    USE SWCOMM4
    USE M_GENARR, ONLY: KGRPNT, XCGRID, YCGRID, SPCSIG, SPCDIR, XYTST
    USE M_WCAP, ONLY: SIGPOW
    USE M_SNL3, ONLY: TCOLL, MSC4D
    USE M_PARALL, ONLY: PARLL, NPROC, INODE, LMXF, LMXL, LMYF, LMYL, IHALOX, IHALOY, MXF, MYF
    USE SwanGriddata, ONLY: nverts, ncells, nfaces
    TYPE(C_PTR), INTENT(IN) :: SPEC
    INTEGER, INTENT(IN), TARGET, CONTIGUOUS :: CROSS(:), BGRIDP(:)
    CHARACTER(LEN=8) :: XYUNIT

    ! the ABI declares default INTEGER as int32
    IF (KIND(MXC) /= C_INT32_T) CALL SETERR(-1_C_INT32_T, 'default INTEGER of the host is not 32 bit')
    CALL CHK(swg_spec_put_text(SPEC, CSTR('SWAN.VERSION'), SWG_CASE, CSTR(VERTXT)), 'SWAN.VERSION')
    ! --- dimensions and grid type
    CALL PUTI(SPEC, 'OPTG', SWG_CASE, OPTG)
    CALL PUTI(SPEC, 'MXC', SWG_CASE, MXC)
    CALL PUTI(SPEC, 'MYC', SWG_CASE, MYC)
    CALL PUTI(SPEC, 'MCGRD', SWG_CASE, MCGRD)
    CALL PUTI(SPEC, 'MDC', SWG_CASE, MDC)
    CALL PUTI(SPEC, 'MSC', SWG_CASE, MSC)
    CALL PUTI(SPEC, 'MCMVAR', SWG_CASE, MCMVAR)
    CALL PUTI(SPEC, 'MICMAX', SWG_CASE, MICMAX)
    ! --- host decomposition (the reference is the serial build: NPROC = 1, no halo)
    CALL PUTL(SPEC, 'PARLL', SWG_CASE, PARLL)
    CALL PUTI(SPEC, 'NPROC', SWG_CASE, NPROC)
    CALL PUTI(SPEC, 'INODE', SWG_CASE, INODE)
    CALL PUTL(SPEC, 'LMXF', SWG_CASE, LMXF)
    CALL PUTL(SPEC, 'LMXL', SWG_CASE, LMXL)
    CALL PUTL(SPEC, 'LMYF', SWG_CASE, LMYF)
    CALL PUTL(SPEC, 'LMYL', SWG_CASE, LMYL)
    CALL PUTI(SPEC, 'IHALOX', SWG_CASE, IHALOX)
    CALL PUTI(SPEC, 'IHALOY', SWG_CASE, IHALOY)
    CALL PUTI(SPEC, 'MXF', SWG_CASE, MXF)
    CALL PUTI(SPEC, 'MYF', SWG_CASE, MYF)
    ! --- effective integer options (SWCOMM3/SWCOMM4/TIMECOMM names)
    CALL PUTI(SPEC, 'ICOND', SWG_CASE, ICOND)
    CALL PUTI(SPEC, 'ITERMX', SWG_CASE, ITERMX)
    CALL PUTI(SPEC, 'MXITST', SWG_CASE, MXITST)
    CALL PUTI(SPEC, 'MXITNS', SWG_CASE, MXITNS)
    CALL PUTI(SPEC, 'NSTATC', SWG_CASE, NSTATC)
    CALL PUTI(SPEC, 'NSTATM', SWG_CASE, NSTATM)
    CALL PUTI(SPEC, 'NCOMPT', SWG_CASE, NCOMPT)
    CALL PUTI(SPEC, 'PROPSC', SWG_CASE, PROPSC)
    CALL PUTI(SPEC, 'PROPFL', SWG_CASE, PROPFL)
    CALL PUTI(SPEC, 'PROPSS', SWG_CASE, PROPSS)
    CALL PUTI(SPEC, 'PROPSN', SWG_CASE, PROPSN)
    CALL PUTI(SPEC, 'KSPHER', SWG_CASE, KSPHER)
    CALL PUTI(SPEC, 'KREPTX', SWG_CASE, KREPTX)
    CALL PUTI(SPEC, 'IGEN', SWG_CASE, IGEN)
    CALL PUTI(SPEC, 'IWIND', SWG_CASE, IWIND)
    CALL PUTI(SPEC, 'IDRAG', SWG_CASE, IDRAG)
    CALL PUTI(SPEC, 'IWCAP', SWG_CASE, IWCAP)
    CALL PUTI(SPEC, 'IWCCUR', SWG_CASE, IWCCUR)
    CALL PUTI(SPEC, 'IQUAD', SWG_CASE, IQUAD)
    CALL PUTI(SPEC, 'ITRIAD', SWG_CASE, ITRIAD)
    CALL PUTI(SPEC, 'IBIPH', SWG_CASE, IBIPH)
    CALL PUTI(SPEC, 'ISURF', SWG_CASE, ISURF)
    CALL PUTI(SPEC, 'IFRSRF', SWG_CASE, IFRSRF)
    CALL PUTI(SPEC, 'IDISRF', SWG_CASE, IDISRF)
    CALL PUTI(SPEC, 'IBOT', SWG_CASE, IBOT)
    CALL PUTI(SPEC, 'ICUR', SWG_CASE, ICUR)
    CALL PUTI(SPEC, 'IDIFFR', SWG_CASE, IDIFFR)
    CALL PUTI(SPEC, 'LSETUP', SWG_CASE, LSETUP)
    CALL PUTI(SPEC, 'NUMOBS', SWG_CASE, NUMOBS)
    CALL PUTI(SPEC, 'IREFR', SWG_CASE, IREFR)
    CALL PUTI(SPEC, 'ITFRE', SWG_CASE, ITFRE)
    CALL PUTI(SPEC, 'IMUD', SWG_CASE, IMUD)
    CALL PUTI(SPEC, 'IVEG', SWG_CASE, IVEG)
    CALL PUTI(SPEC, 'ITURBV', SWG_CASE, ITURBV)
    CALL PUTI(SPEC, 'IBRAG', SWG_CASE, IBRAG)
    CALL PUTI(SPEC, 'IQCM', SWG_CASE, IQCM)
    CALL PUTI(SPEC, 'IICE', SWG_CASE, IICE)
    CALL PUTI(SPEC, 'ICOR', SWG_CASE, ICOR)
    CALL PUTI(SPEC, 'NCOR', SWG_CASE, NCOR)
    CALL PUTI(SPEC, 'IDBR', SWG_CASE, IDBR)
    CALL PUTI(SPEC, 'IDIF', SWG_CASE, IDIF)
    CALL PUTI(SPEC, 'IINC', SWG_CASE, IINC)
    CALL PUTI(SPEC, 'IPRE', SWG_CASE, IPRE)
    CALL PUTI(SPEC, 'NPTST', SWG_CASE, NPTST)
    CALL PUTI(SPEC, 'ITEST', SWG_CASE, ITEST)
    CALL PUTI(SPEC, 'ITRACE', SWG_CASE, ITRACE)
    CALL PUTI(SPEC, 'MTC', SWG_CASE, MTC)
    ! --- effective logical options
    CALL PUTL(SPEC, 'ONED', SWG_CASE, ONED)
    CALL PUTL(SPEC, 'FULCIR', SWG_CASE, FULCIR)
    CALL PUTL(SPEC, 'ACUPDA', SWG_CASE, ACUPDA)
    CALL PUTL(SPEC, 'BNDCHK', SWG_CASE, BNDCHK)
    CALL PUTL(SPEC, 'BRESCL', SWG_CASE, BRESCL)
    CALL PUTL(SPEC, 'OFFSRC', SWG_CASE, OFFSRC)
    CALL PUTL(SPEC, 'LADDS', SWG_CASE, LADDS)
    CALL PUTL(SPEC, 'CSETUP', SWG_CASE, CSETUP)
    CALL PUTL(SPEC, 'LSRFB', SWG_CASE, LSRFB)
    CALL PUTL(SPEC, 'DYNDEP', SWG_CASE, DYNDEP)
    CALL PUTL(SPEC, 'VARWI', SWG_CASE, VARWI)
    CALL PUTL(SPEC, 'VARFR', SWG_CASE, VARFR)
    CALL PUTL(SPEC, 'VARWLV', SWG_CASE, VARWLV)
    CALL PUTL(SPEC, 'CCURV', SWG_CASE, CCURV)
    ! --- real parameters
    CALL PUTR(SPEC, 'DEPMIN', SWG_CASE, 'm', DEPMIN)
    CALL PUTR(SPEC, 'DX', SWG_CASE, 'm', DX)
    CALL PUTR(SPEC, 'DY', SWG_CASE, 'm', DY)
    CALL PUTR(SPEC, 'DDIR', SWG_CASE, 'rad', DDIR)
    CALL PUTR(SPEC, 'FRINTF', SWG_CASE, '', FRINTF)
    CALL PUTR(SPEC, 'FRINTH', SWG_CASE, '', FRINTH)
    CALL PUTR(SPEC, 'SLOW', SWG_CASE, 'rad/s', SLOW)
    CALL PUTR(SPEC, 'SHIG', SWG_CASE, 'rad/s', SHIG)
    CALL PUTR(SPEC, 'GRAV', SWG_CASE, 'm/s2', GRAV)
    CALL PUTR(SPEC, 'RHO', SWG_CASE, 'kg/m3', RHO)
    CALL PUTR(SPEC, 'PI', SWG_CASE, '', PI)
    CALL PUTR(SPEC, 'U10', SWG_CASE, 'm/s', U10)
    CALL PUTR(SPEC, 'WDIC', SWG_CASE, 'rad', WDIC)
    CALL PUTR(SPEC, 'ALPC', SWG_CASE, 'rad', ALPC)
    CALL PUTR(SPEC, 'XPC', SWG_CASE, 'm', XPC)
    CALL PUTR(SPEC, 'YPC', SWG_CASE, 'm', YPC)
    CALL PUTR(SPEC, 'XCLEN', SWG_CASE, 'm', XCLEN)
    CALL PUTR(SPEC, 'YCLEN', SWG_CASE, 'm', YCLEN)
    CALL PUTR(SPEC, 'DNORTH', SWG_CASE, 'deg', DNORTH)
    ! SET NAUTICAL / CARTESIAN convention (SWAN 41.51 swmod1.ftn:2719 SWCOMM3 BNAUT, set swanpre1.ftn:2188-2191):
    ! 0 = Cartesian, 1 = Nautical (lane m1b-promote-debt, INBOX m2-inverse-engine 2026-12-07T04:14)
    CALL PUTL(SPEC, 'BNAUT', SWG_CASE, BNAUT)
    ! number of boundary spectra (swmod1.ftn:1622 SWCOMM2 NBSPEC; review m1b-m1pos §3.4: never assumed)
    CALL PUTI(SPEC, 'NBSPEC', SWG_CASE, NBSPEC)
    CALL PUTR(SPEC, 'REARTH', SWG_CASE, 'm', REARTH)
    CALL PUTR(SPEC, 'XOFFS', SWG_CASE, ' ', XOFFS)
    CALL PUTR(SPEC, 'YOFFS', SWG_CASE, ' ', YOFFS)
    CALL PUTR(SPEC, 'CDCAP', SWG_CASE, ' ', CDCAP)
    CALL PUTR(SPEC, 'ICEWIND', SWG_CASE, ' ', ICEWIND)
    IF (ITRIAD > 0) THEN
      CALL PUTL(SPEC, 'TCOLL', SWG_CASE, TCOLL)
      CALL PUTI(SPEC, 'MSC4D', SWG_CASE, MSC4D)
    ELSE
      CALL PUTL(SPEC, 'TCOLL', SWG_CASE, .FALSE.)
      CALL PUTI(SPEC, 'MSC4D', SWG_CASE, 0)
    END IF
    ! --- parameter arrays (1-based, SWAN's own indices)
    CALL PUTR1(SPEC, 'PNUMS', SWG_CASE, '', PNUMS, SIZE(PNUMS))
    CALL PUTR1(SPEC, 'PWIND', SWG_CASE, '', PWIND, SIZE(PWIND))
    CALL PUTR1(SPEC, 'PWCAP', SWG_CASE, '', PWCAP, SIZE(PWCAP))
    CALL PUTR1(SPEC, 'PBOT', SWG_CASE, '', PBOT, SIZE(PBOT))
    CALL PUTR1(SPEC, 'PSURF', SWG_CASE, '', PSURF, SIZE(PSURF))
    CALL PUTR1(SPEC, 'PTRIAD', SWG_CASE, '', PTRIAD, SIZE(PTRIAD))
    CALL PUTR1(SPEC, 'PQUAD', SWG_CASE, '', PQUAD, SIZE(PQUAD))
    CALL PUTR1(SPEC, 'PSETUP', SWG_CASE, '', PSETUP, SIZE(PSETUP))
    CALL PUTR1(SPEC, 'PDIFFR', SWG_CASE, '', PDIFFR, SIZE(PDIFFR))
    CALL PUTR1(SPEC, 'PWTAIL', SWG_CASE, '', PWTAIL, SIZE(PWTAIL))
    ! --- COMPDA column indices (1-based column of each named field)
    CALL PUTI(SPEC, 'JABIN', SWG_CASE, JABIN)
    CALL PUTI(SPEC, 'JABLK', SWG_CASE, JABLK)
    CALL PUTI(SPEC, 'JAICE2', SWG_CASE, JAICE2)
    CALL PUTI(SPEC, 'JAICE3', SWG_CASE, JAICE3)
    CALL PUTI(SPEC, 'JAOLD', SWG_CASE, JAOLD)
    CALL PUTI(SPEC, 'JASTD2', SWG_CASE, JASTD2)
    CALL PUTI(SPEC, 'JASTD3', SWG_CASE, JASTD3)
    CALL PUTI(SPEC, 'JBIPH', SWG_CASE, JBIPH)
    CALL PUTI(SPEC, 'JBOTLV', SWG_CASE, JBOTLV)
    CALL PUTI(SPEC, 'JCDRAG', SWG_CASE, JCDRAG)
    CALL PUTI(SPEC, 'JDHS', SWG_CASE, JDHS)
    CALL PUTI(SPEC, 'JDIS0', SWG_CASE, JDIS0)
    CALL PUTI(SPEC, 'JDIS1', SWG_CASE, JDIS1)
    CALL PUTI(SPEC, 'JDISS', SWG_CASE, JDISS)
    CALL PUTI(SPEC, 'JDP1', SWG_CASE, JDP1)
    CALL PUTI(SPEC, 'JDP2', SWG_CASE, JDP2)
    CALL PUTI(SPEC, 'JDP3', SWG_CASE, JDP3)
    CALL PUTI(SPEC, 'JDPSAV', SWG_CASE, JDPSAV)
    CALL PUTI(SPEC, 'JDSS2', SWG_CASE, JDSS2)
    CALL PUTI(SPEC, 'JDSS3', SWG_CASE, JDSS3)
    CALL PUTI(SPEC, 'JDSXB', SWG_CASE, JDSXB)
    CALL PUTI(SPEC, 'JDSXI', SWG_CASE, JDSXI)
    CALL PUTI(SPEC, 'JDSXL', SWG_CASE, JDSXL)
    CALL PUTI(SPEC, 'JDSXM', SWG_CASE, JDSXM)
    CALL PUTI(SPEC, 'JDSXS', SWG_CASE, JDSXS)
    CALL PUTI(SPEC, 'JDSXT', SWG_CASE, JDSXT)
    CALL PUTI(SPEC, 'JDSXV', SWG_CASE, JDSXV)
    CALL PUTI(SPEC, 'JDSXW', SWG_CASE, JDSXW)
    CALL PUTI(SPEC, 'JDTM', SWG_CASE, JDTM)
    CALL PUTI(SPEC, 'JFRC2', SWG_CASE, JFRC2)
    CALL PUTI(SPEC, 'JFRC3', SWG_CASE, JFRC3)
    CALL PUTI(SPEC, 'JGAMMA', SWG_CASE, JGAMMA)
    CALL PUTI(SPEC, 'JGEN0', SWG_CASE, JGEN0)
    CALL PUTI(SPEC, 'JGEN1', SWG_CASE, JGEN1)
    CALL PUTI(SPEC, 'JGENR', SWG_CASE, JGENR)
    CALL PUTI(SPEC, 'JGSXW', SWG_CASE, JGSXW)
    CALL PUTI(SPEC, 'JHICE2', SWG_CASE, JHICE2)
    CALL PUTI(SPEC, 'JHICE3', SWG_CASE, JHICE3)
    CALL PUTI(SPEC, 'JHS', SWG_CASE, JHS)
    CALL PUTI(SPEC, 'JHSIBC', SWG_CASE, JHSIBC)
    CALL PUTI(SPEC, 'JHSS2', SWG_CASE, JHSS2)
    CALL PUTI(SPEC, 'JHSS3', SWG_CASE, JHSS3)
    CALL PUTI(SPEC, 'JLEAK', SWG_CASE, JLEAK)
    CALL PUTI(SPEC, 'JLEK1', SWG_CASE, JLEK1)
    CALL PUTI(SPEC, 'JMAT5', SWG_CASE, JMAT5)
    CALL PUTI(SPEC, 'JMAT6', SWG_CASE, JMAT6)
    CALL PUTI(SPEC, 'JMATD', SWG_CASE, JMATD)
    CALL PUTI(SPEC, 'JMATL', SWG_CASE, JMATL)
    CALL PUTI(SPEC, 'JMATR', SWG_CASE, JMATR)
    CALL PUTI(SPEC, 'JMATU', SWG_CASE, JMATU)
    CALL PUTI(SPEC, 'JMUDL1', SWG_CASE, JMUDL1)
    CALL PUTI(SPEC, 'JMUDL2', SWG_CASE, JMUDL2)
    CALL PUTI(SPEC, 'JMUDL3', SWG_CASE, JMUDL3)
    CALL PUTI(SPEC, 'JNPLA2', SWG_CASE, JNPLA2)
    CALL PUTI(SPEC, 'JNPLA3', SWG_CASE, JNPLA3)
    CALL PUTI(SPEC, 'JP4D', SWG_CASE, JP4D)
    CALL PUTI(SPEC, 'JP4S', SWG_CASE, JP4S)
    CALL PUTI(SPEC, 'JPBOT', SWG_CASE, JPBOT)
    CALL PUTI(SPEC, 'JPBRAG', SWG_CASE, JPBRAG)
    CALL PUTI(SPEC, 'JPBTFR', SWG_CASE, JPBTFR)
    CALL PUTI(SPEC, 'JPICE', SWG_CASE, JPICE)
    CALL PUTI(SPEC, 'JPMUD', SWG_CASE, JPMUD)
    CALL PUTI(SPEC, 'JPQCS', SWG_CASE, JPQCS)
    CALL PUTI(SPEC, 'JPSWEL', SWG_CASE, JPSWEL)
    CALL PUTI(SPEC, 'JPTRI', SWG_CASE, JPTRI)
    CALL PUTI(SPEC, 'JPTURB', SWG_CASE, JPTURB)
    CALL PUTI(SPEC, 'JPVEGT', SWG_CASE, JPVEGT)
    CALL PUTI(SPEC, 'JPWBRK', SWG_CASE, JPWBRK)
    CALL PUTI(SPEC, 'JPWCAP', SWG_CASE, JPWCAP)
    CALL PUTI(SPEC, 'JPWNDD', SWG_CASE, JPWNDD)
    CALL PUTI(SPEC, 'JPWNDS', SWG_CASE, JPWNDS)
    CALL PUTI(SPEC, 'JQB', SWG_CASE, JQB)
    CALL PUTI(SPEC, 'JRADS', SWG_CASE, JRADS)
    CALL PUTI(SPEC, 'JRED0', SWG_CASE, JRED0)
    CALL PUTI(SPEC, 'JRED1', SWG_CASE, JRED1)
    CALL PUTI(SPEC, 'JREDS', SWG_CASE, JREDS)
    CALL PUTI(SPEC, 'JRSXB', SWG_CASE, JRSXB)
    CALL PUTI(SPEC, 'JRSXC', SWG_CASE, JRSXC)
    CALL PUTI(SPEC, 'JRSXQ', SWG_CASE, JRSXQ)
    CALL PUTI(SPEC, 'JRSXT', SWG_CASE, JRSXT)
    CALL PUTI(SPEC, 'JSETUP', SWG_CASE, JSETUP)
    CALL PUTI(SPEC, 'JSTP', SWG_CASE, JSTP)
    CALL PUTI(SPEC, 'JTAUW', SWG_CASE, JTAUW)
    CALL PUTI(SPEC, 'JTRA0', SWG_CASE, JTRA0)
    CALL PUTI(SPEC, 'JTRA1', SWG_CASE, JTRA1)
    CALL PUTI(SPEC, 'JTRAN', SWG_CASE, JTRAN)
    CALL PUTI(SPEC, 'JTSS2', SWG_CASE, JTSS2)
    CALL PUTI(SPEC, 'JTSS3', SWG_CASE, JTSS3)
    CALL PUTI(SPEC, 'JTSXG', SWG_CASE, JTSXG)
    CALL PUTI(SPEC, 'JTSXS', SWG_CASE, JTSXS)
    CALL PUTI(SPEC, 'JTSXT', SWG_CASE, JTSXT)
    CALL PUTI(SPEC, 'JTURB2', SWG_CASE, JTURB2)
    CALL PUTI(SPEC, 'JTURB3', SWG_CASE, JTURB3)
    CALL PUTI(SPEC, 'JUBOT', SWG_CASE, JUBOT)
    CALL PUTI(SPEC, 'JURSEL', SWG_CASE, JURSEL)
    CALL PUTI(SPEC, 'JUSTAR', SWG_CASE, JUSTAR)
    CALL PUTI(SPEC, 'JVX1', SWG_CASE, JVX1)
    CALL PUTI(SPEC, 'JVX2', SWG_CASE, JVX2)
    CALL PUTI(SPEC, 'JVX3', SWG_CASE, JVX3)
    CALL PUTI(SPEC, 'JVY1', SWG_CASE, JVY1)
    CALL PUTI(SPEC, 'JVY2', SWG_CASE, JVY2)
    CALL PUTI(SPEC, 'JVY3', SWG_CASE, JVY3)
    CALL PUTI(SPEC, 'JWLV1', SWG_CASE, JWLV1)
    CALL PUTI(SPEC, 'JWLV2', SWG_CASE, JWLV2)
    CALL PUTI(SPEC, 'JWLV3', SWG_CASE, JWLV3)
    CALL PUTI(SPEC, 'JWX2', SWG_CASE, JWX2)
    CALL PUTI(SPEC, 'JWX3', SWG_CASE, JWX3)
    CALL PUTI(SPEC, 'JWY2', SWG_CASE, JWY2)
    CALL PUTI(SPEC, 'JWY3', SWG_CASE, JWY3)
    CALL PUTI(SPEC, 'JZEL', SWG_CASE, JZEL)
    ! --- spectral grid: SPCSIG(MSC) relative frequency; SPCDIR(MDC,6) = theta, cos, sin, cos^2,
    !     cos*sin, sin^2 (swmod1.ftn / swanpre1.ftn SSFILL)
    !     (allocated with CGRID, swanpre1.ftn:1797-1798)
    IF (NEED(ALLOCATED(SPCSIG), 'SPCSIG')) CALL PUTRA(SPEC, 'SPCSIG', SWG_CASE, 'rad/s', SPCSIG, 1, (/ MSC /))
    IF (NEED(ALLOCATED(SPCDIR), 'SPCDIR')) CALL PUTRA(SPEC, 'SPCDIR', SWG_CASE, 'rad', SPCDIR, 2, (/ MDC, 6 /))
    CALL PUTRA(SPEC, 'SIGPOW', SWG_CASE, ' ', SIGPOW, 2, (/ MSC, 6 /))
    ! output requests that read QB (IVTYPE 8): with ISURF = 0 the oracle's QB is undefined (quirk Q1)
    CALL PUTI(SPEC, 'OUTREQ.QB', SWG_CASE, MIN(1, OUTREQ_COUNT(8)))
    ! --- test points: SWAN 41.51 allocates XYTST only inside its TEST command (swanpre1.ftn:581-615;
    !     XYTST(0) for TEST without POINTS). A deck without TEST leaves it unallocated: SIZE(XYTST) is
    !     then undefined, so the same empty entry is registered instead (ADR-0004 §5).
    !     The fallback call site itself (swanmain.ftn:761-768) passes XYTST exactly as pristine SWAN does (L0087).
    IF (ALLOCATED(XYTST)) THEN
      CALL PUTIA(SPEC, 'XYTST', SWG_CASE, XYTST, 1, (/ SIZE(XYTST) /), -1)
    ELSE
      CALL PUTIA(SPEC, 'XYTST', SWG_CASE, NOI32, 1, (/ 0 /), -1)
    END IF
    ! --- obstacle crossings: the caller's CROSS is always allocated before the solve
    !     (swanmain.ftn:488-499: 2*MCGRD | nfaces with obstacles, else extent 0)
    CALL PUTIA(SPEC, 'CROSS', SWG_CASE, CROSS, 1, (/ SIZE(CROSS) /), -1)
    ! boundary grid points refreshed by SNEXTI (swanmain.ftn:7198-7222): 6 integers per point
    CALL PUTI(SPEC, 'NBGRPT', SWG_CASE, NBGRPT)
    CALL PUTIA(SPEC, 'BGRIDP', SWG_CASE, BGRIDP, 1, (/ 6*NBGRPT /), -1)
    IF (OPTG /= 5) THEN
      ! --- structured grid: KGRPNT(MXC,MYC) maps (ix,iy) to the compressed point index 1..MCGRD;
      !     index 1 is the permanent-dry slot shared by every excluded point (sentinel)
      XYUNIT = 'm'
      IF (KSPHER > 0) XYUNIT = 'deg'
      !     (allocated by swanpre1.ftn:5049 and :1818-1819)
      IF (NEED(ALLOCATED(KGRPNT), 'KGRPNT')) CALL PUTIA(SPEC, 'KGRPNT', SWG_CASE, KGRPNT, 2, (/ MXC, MYC /), 1)
      IF (NEED(ALLOCATED(XCGRID), 'XCGRID')) CALL PUTRA(SPEC, 'XCGRID', SWG_CASE, TRIM(XYUNIT), XCGRID, 2, (/ MXC, MYC /))
      IF (NEED(ALLOCATED(YCGRID), 'YCGRID')) CALL PUTRA(SPEC, 'YCGRID', SWG_CASE, TRIM(XYUNIT), YCGRID, 2, (/ MXC, MYC /))
      CALL SWEEP_BOUNDS()
      CALL PUTI(SPEC, 'SWEEP.COUNT', SWG_CASE, 4)
      CALL PUTIA(SPEC, 'SWEEP.IX1', SWG_CASE, SWP_IX1, 1, (/ 4 /), -1)
      CALL PUTIA(SPEC, 'SWEEP.IX2', SWG_CASE, SWP_IX2, 1, (/ 4 /), -1)
      CALL PUTIA(SPEC, 'SWEEP.IY1', SWG_CASE, SWP_IY1, 1, (/ 4 /), -1)
      CALL PUTIA(SPEC, 'SWEEP.IY2', SWG_CASE, SWP_IY2, 1, (/ 4 /), -1)
      CALL PUTIA(SPEC, 'SWEEP.KSX', SWG_CASE, SWP_KSX, 1, (/ 4 /), -1)
      CALL PUTIA(SPEC, 'SWEEP.KSY', SWG_CASE, SWP_KSY, 1, (/ 4 /), -1)
      CALL PUTIA(SPEC, 'SWEEP.IYSTEP', SWG_CASE, SWP_IYSTEP, 1, (/ 4 /), -1)
    ELSE
      ! --- unstructured mesh: sizes only; the actual fptr/flist visitation is exported by a later
      !     lane (design §4.1), until then the gate keeps these solves on the Fortran path
      CALL PUTI(SPEC, 'NVERTS', SWG_CASE, nverts)
      CALL PUTI(SPEC, 'NCELLS', SWG_CASE, ncells)
      CALL PUTI(SPEC, 'NFACES', SWG_CASE, nfaces)
      CALL PUTI(SPEC, 'SWEEP.COUNT', SWG_CASE, 0)
      ! mesh topology + SWAN's own sweep visitation (UNS.*): informational for the DAG builder
      ! (src/sched/unstruct_dag.h); SWEEP.COUNT stays 0, so the gate keeps OPTG = 5 on the Fortran path
      CALL PUT_UNSTRUCT(SPEC)
    END IF
  END SUBROUTINE PUT_CASE

  ! ---------------------------------------------------------------------------------------------
  ! OPTG = 5: mesh topology and the exact serial sweep visitation of SwanCompUnstruc (ADR-0007).
  ! All indices are SWAN's (1-based vertex / cell ids, 1-based fptr). Exported entries (class CASE):
  !   UNS.TOPOLOGY      1 = everything below present, 0 = SwanVertlist's lists not allocated (nothing else)
  !   UNS.VERTXY        (2,nverts) vert(j)%attr(VERTX:VERTY)        SwanGridobjects.ftn90 verttype
  !   UNS.VATTI         (2,nverts) vert(j)%atti(VMARKER), atti(VBC)
  !   UNS.CELLV         (3,ncells) cell(c)%atti(CELLV1:CELLV3)
  !   UNS.VCELL.PTR     (nverts+1) CSR: the cells of vertex j are UNS.VCELL(PTR(j):PTR(j+1)-1) ...
  !   UNS.VCELL         (nnz)      ... = vert(j)%cell(jc)%atti(CELLID), jc = 1..vert(j)%noc
  !   UNS.NSWEEP, UNS.ITSWP, UNS.FULCIR, UNS.ASORT (rad, after SwanVertlist's -PI/nsweep shift)
  !   UNS.VLIST (nverts,nsweep), UNS.FLIST (nverts,nsweep), UNS.NFRONT (nsweep), UNS.FPTR (maxfr+1,nsweep)
  !                     SwanCompdata (SwanVertlist.ftn90:177-342); serial order = FLIST (default !GRAPH build)
  !   UNS.SWPMASK       (nnz,nsweep) 1 = SwanCompUnstruc does not CYCLE cell jc of vertex j in sweep s
  !                     with n = nsweep (iterations < ITSWP or .NOT.FULCIR), SwanCompUnstruc.ftn90:925-981
  !   UNS.SWPMASK1      (nnz) the same for n = 1 (iterations >= ITSWP with FULCIR; list of sweep 1)
  ! Nothing here changes a value SWAN reads; structured cases never reach this routine.
  SUBROUTINE PUT_UNSTRUCT(SPEC)
    USE SWCOMM3, ONLY: PI, PI2, FULCIR
    USE SWCOMM4, ONLY: KSPHER
    USE SwanGriddata, ONLY: nverts, ncells, nsweep, asort
    USE SwanGridobjects, ONLY: verttype, celltype, gridobject, VERTX, VERTY, VMARKER, VBC, CELLID, &
                               CELLV1, CELLV2, CELLV3
    USE SwanCompdata, ONLY: vlist, flist, fptr, nfront
    TYPE(C_PTR), INTENT(IN) :: SPEC
    ! SwanCompUnstruc.ftn90:126 `integer, parameter :: itswp = 4` (local there, mirrored here)
    INTEGER, PARAMETER :: ITSWP = 4
    TYPE(verttype), DIMENSION(:), POINTER :: VERT
    TYPE(celltype), DIMENSION(:), POINTER :: CELL
    INTEGER :: J, JC, K, NNZ, ICELL, ISW

    ! (the grid objects themselves exist whenever OPTG = 5 reaches a COMPUTE: SwanInitCompGrid)
    IF (.NOT.(ALLOCATED(vlist) .AND. ALLOCATED(flist) .AND. ALLOCATED(fptr) .AND. ALLOCATED(nfront)) &
        .OR. nsweep < 1) THEN
      CALL PUTI(SPEC, 'UNS.TOPOLOGY', SWG_CASE, 0)
      RETURN
    END IF
    VERT => gridobject%vert_grid
    CELL => gridobject%cell_grid
    IF (ALLOCATED(UNS_XY)) DEALLOCATE(UNS_XY)
    IF (ALLOCATED(UNS_VATTI)) DEALLOCATE(UNS_VATTI)
    IF (ALLOCATED(UNS_CELLV)) DEALLOCATE(UNS_CELLV)
    IF (ALLOCATED(UNS_VCPTR)) DEALLOCATE(UNS_VCPTR)
    IF (ALLOCATED(UNS_VCELL)) DEALLOCATE(UNS_VCELL)
    IF (ALLOCATED(UNS_MASK)) DEALLOCATE(UNS_MASK)
    IF (ALLOCATED(UNS_MASK1)) DEALLOCATE(UNS_MASK1)
    IF (ALLOCATED(UNS_VLIST)) DEALLOCATE(UNS_VLIST)
    IF (ALLOCATED(UNS_FLIST)) DEALLOCATE(UNS_FLIST)
    IF (ALLOCATED(UNS_FPTR)) DEALLOCATE(UNS_FPTR)
    IF (ALLOCATED(UNS_NFRONT)) DEALLOCATE(UNS_NFRONT)
    ALLOCATE(UNS_VLIST(SIZE(vlist,1), SIZE(vlist,2)), UNS_FLIST(SIZE(flist,1), SIZE(flist,2)))
    ALLOCATE(UNS_FPTR(SIZE(fptr,1), SIZE(fptr,2)), UNS_NFRONT(SIZE(nfront)))
    UNS_VLIST = vlist
    UNS_FLIST = flist
    UNS_FPTR = fptr
    UNS_NFRONT = nfront
    ALLOCATE(UNS_XY(2, nverts), UNS_VATTI(2, nverts), UNS_CELLV(3, ncells), UNS_VCPTR(nverts+1))
    NNZ = 0
    DO J = 1, nverts
      UNS_XY(1, J) = VERT(J)%attr(VERTX)
      UNS_XY(2, J) = VERT(J)%attr(VERTY)
      UNS_VATTI(1, J) = VERT(J)%atti(VMARKER)
      UNS_VATTI(2, J) = VERT(J)%atti(VBC)
      UNS_VCPTR(J) = NNZ + 1
      NNZ = NNZ + VERT(J)%noc
    END DO
    UNS_VCPTR(nverts+1) = NNZ + 1
    DO ICELL = 1, ncells
      UNS_CELLV(1, ICELL) = CELL(ICELL)%atti(CELLV1)
      UNS_CELLV(2, ICELL) = CELL(ICELL)%atti(CELLV2)
      UNS_CELLV(3, ICELL) = CELL(ICELL)%atti(CELLV3)
    END DO
    ALLOCATE(UNS_VCELL(NNZ), UNS_MASK(NNZ, nsweep), UNS_MASK1(NNZ))
    DO J = 1, nverts
      DO JC = 1, VERT(J)%noc
        K = UNS_VCPTR(J) + JC - 1
        ICELL = VERT(J)%cell(JC)%atti(CELLID)
        UNS_VCELL(K) = ICELL
        DO ISW = 1, nsweep
          UNS_MASK(K, ISW) = MERGE(1_C_INT32_T, 0_C_INT32_T, IN_SWEEP(J, ICELL, ISW, nsweep))
        END DO
        UNS_MASK1(K) = MERGE(1_C_INT32_T, 0_C_INT32_T, IN_SWEEP(J, ICELL, 1, 1))
      END DO
    END DO
    CALL PUTI(SPEC, 'UNS.TOPOLOGY', SWG_CASE, 1)
    CALL PUTI(SPEC, 'UNS.NSWEEP', SWG_CASE, nsweep)
    CALL PUTI(SPEC, 'UNS.ITSWP', SWG_CASE, ITSWP)
    CALL PUTL(SPEC, 'UNS.FULCIR', SWG_CASE, FULCIR)
    CALL PUTR(SPEC, 'UNS.ASORT', SWG_CASE, 'rad', asort)
    CALL PUTRA(SPEC, 'UNS.VERTXY', SWG_CASE, TRIM(MERGE('deg', 'm  ', KSPHER > 0)), UNS_XY, 2, (/ 2, nverts /))
    CALL PUTIA(SPEC, 'UNS.VATTI', SWG_CASE, UNS_VATTI, 2, (/ 2, nverts /), -1)
    CALL PUTIA(SPEC, 'UNS.CELLV', SWG_CASE, UNS_CELLV, 2, (/ 3, ncells /), -1)
    CALL PUTIA(SPEC, 'UNS.VCELL.PTR', SWG_CASE, UNS_VCPTR, 1, (/ nverts+1 /), -1)
    CALL PUTIA(SPEC, 'UNS.VCELL', SWG_CASE, UNS_VCELL, 1, (/ NNZ /), -1)
    CALL PUTIA(SPEC, 'UNS.VLIST', SWG_CASE, UNS_VLIST, 2, SHAPE(UNS_VLIST), -1)
    CALL PUTIA(SPEC, 'UNS.FLIST', SWG_CASE, UNS_FLIST, 2, SHAPE(UNS_FLIST), -1)
    CALL PUTIA(SPEC, 'UNS.NFRONT', SWG_CASE, UNS_NFRONT, 1, SHAPE(UNS_NFRONT), -1)
    CALL PUTIA(SPEC, 'UNS.FPTR', SWG_CASE, UNS_FPTR, 2, SHAPE(UNS_FPTR), -1)
    CALL PUTIA(SPEC, 'UNS.SWPMASK', SWG_CASE, UNS_MASK, 2, (/ NNZ, nsweep /), -1)
    CALL PUTIA(SPEC, 'UNS.SWPMASK1', SWG_CASE, UNS_MASK1, 1, (/ NNZ /), -1)

  CONTAINS

    ! .TRUE. when SwanCompUnstruc processes cell ICELL of vertex IVERT in sweep SWPDIR of N sweeps,
    ! i.e. does not reach `cycle celloop`: SwanCompUnstruc.ftn90:925-934 (th1/th2 of the vertex in the
    ! cell), :948-981 (wrap and sweep bounds), with sdir = asort + PI/N + (SWPDIR-1)*PI2/N accumulated
    ! exactly as :835 and :1347 do (REAL arithmetic, same operation order).
    LOGICAL FUNCTION IN_SWEEP(IVERT, ICELL, SWPDIR, N)
      INTEGER, INTENT(IN) :: IVERT, ICELL, SWPDIR, N
      INTEGER :: KK, IS
      REAL :: SDIR, TH1, TH2, THMIN, THMAX
      INTEGER :: V(3)
      IN_SWEEP = .FALSE.
      V(1) = CELL(ICELL)%atti(CELLV1)
      V(2) = CELL(ICELL)%atti(CELLV2)
      V(3) = CELL(ICELL)%atti(CELLV3)
      TH1 = 0.
      TH2 = 0.
      DO KK = 1, 3
        IF (V(KK) == IVERT) THEN
          TH1 = CELL(ICELL)%geom(KK)%th1
          TH2 = CELL(ICELL)%geom(KK)%th2
          EXIT
        END IF
      END DO
      IF (KK > 3) RETURN   ! vertex not in cell: cannot happen for SWAN's own adjacency
      SDIR = asort + PI/REAL(N)
      DO IS = 2, SWPDIR
        SDIR = SDIR + PI2/REAL(N)
      END DO
      IF (TH1 < asort .AND. TH2 < asort) THEN
        TH1 = TH1 + PI2
        TH2 = TH2 + PI2
      END IF
      IF (TH1 > asort+PI2 .AND. TH2 > asort+PI2) THEN
        TH1 = TH1 - PI2
        TH2 = TH2 - PI2
      END IF
      THMIN = SDIR - PI/REAL(N)
      THMAX = SDIR + PI/REAL(N)
      IF (TH1 < asort .AND. SWPDIR == N) THEN
        THMIN = THMIN - PI2
        THMAX = THMAX - PI2
      END IF
      IF (TH2 > asort+PI2 .AND. SWPDIR == 1) THEN
        THMIN = THMIN + PI2
        THMAX = THMAX + PI2
      END IF
      IN_SWEEP = .NOT.((THMIN < TH1 .AND. THMAX < TH1) .OR. (THMIN > TH2 .AND. THMAX > TH2))
    END FUNCTION IN_SWEEP

  END SUBROUTINE PUT_UNSTRUCT

  ! ---------------------------------------------------------------------------------------------
  ! Sub-rectangle, direction and step of the four structured sweeps exactly as SWCOMP sets them.
  ! SWAN 41.51 swancom1.ftn:1741-1827 (the IF (SWPDIR.EQ.n) blocks and the ONED override).
  ! The serial loop is   DO IY = IY1, IY2, -IYSTEP ;  DO IX = IX1, IX2, -KSX   (swancom1.ftn:1949-1990
  ! with NPROC = 1). Stencil slot 2 is (IX+KSX, IY), slot 3 is (IX, IY+KSY) (swancom1.ftn:3040-3047).
  SUBROUTINE SWEEP_BOUNDS()
    USE SWCOMM3, ONLY: MXC, MYC, ONED
    USE SWCOMM4, ONLY: KREPTX
    USE M_PARALL, ONLY: LMXF, LMXL, LMYF, LMYL, IHALOX, IHALOY
    INTEGER :: SWPDIR, KSX, KSY, IX1, IX2, IY1, IY2, IYSTEP
    DO SWPDIR = 1, 4
      IF (SWPDIR == 1) THEN
        KSX = -1
        KSY = -1
        IF (KREPTX == 0) THEN
          IX1 = 2
          IF (.NOT.LMXF) IX1 = IX1-1+IHALOX
        ELSE
          IX1 = 1
        END IF
        IX2 = MXC
        IY1 = 2
        IY2 = MYC
        IF (.NOT.LMXL) IX2 = IX2-IHALOX
        IF (.NOT.LMYF) IY1 = IY1-1+IHALOY
        IF (.NOT.LMYL) IY2 = IY2-IHALOY
      ELSE IF (SWPDIR == 2) THEN
        KSX = +1
        KSY = -1
        IF (KREPTX == 0) THEN
          IX1 = MXC-1
          IF (.NOT.LMXL) IX1 = IX1+1-IHALOX
        ELSE
          IX1 = MXC
        END IF
        IX2 = 1
        IY1 = 2
        IY2 = MYC
        IF (.NOT.LMXF) IX2 = IX2+IHALOX
        IF (.NOT.LMYF) IY1 = IY1-1+IHALOY
        IF (.NOT.LMYL) IY2 = IY2-IHALOY
      ELSE IF (SWPDIR == 3) THEN
        KSX = +1
        KSY = +1
        IF (KREPTX == 0) THEN
          IX1 = MXC-1
          IF (.NOT.LMXL) IX1 = IX1+1-IHALOX
        ELSE
          IX1 = MXC
        END IF
        IX2 = 1
        IY1 = MYC-1
        IY2 = 1
        IF (.NOT.LMXF) IX2 = IX2+IHALOX
        IF (.NOT.LMYL) IY1 = IY1+1-IHALOY
        IF (.NOT.LMYF) IY2 = IY2+IHALOY
      ELSE
        KSX = -1
        KSY = +1
        IF (KREPTX == 0) THEN
          IX1 = 2
          IF (.NOT.LMXF) IX1 = IX1-1+IHALOX
        ELSE
          IX1 = 1
        END IF
        IX2 = MXC
        IY1 = MYC-1
        IY2 = 1
        IF (.NOT.LMXL) IX2 = IX2-IHALOX
        IF (.NOT.LMYL) IY1 = IY1+1-IHALOY
        IF (.NOT.LMYF) IY2 = IY2+IHALOY
      END IF
      IYSTEP = KSY
      IF (ONED) THEN
        IY1    = 1
        IY2    = 1
        KSY    = 0
        IYSTEP = 1
      END IF
      SWP_IX1(SWPDIR) = IX1
      SWP_IX2(SWPDIR) = IX2
      SWP_IY1(SWPDIR) = IY1
      SWP_IY2(SWPDIR) = IY2
      SWP_KSX(SWPDIR) = KSX
      SWP_KSY(SWPDIR) = KSY
      SWP_IYSTEP(SWPDIR) = IYSTEP
    END DO
  END SUBROUTINE SWEEP_BOUNDS

  ! ---------------------------------------------------------------------------------------------
  ! time-step fields
  ! Number of occurrences of output quantity IVT in the output requests
  ! (traversal as SWAN 41.51 swanout1.ftn:285-303 SWOUTP; OQI(3) = number of quantities of a request)
  INTEGER FUNCTION OUTREQ_COUNT(IVT)
    USE OUTP_DATA, ONLY: ORQDAT, FORQ, NREOQ
    INTEGER, INTENT(IN) :: IVT
    TYPE(ORQDAT), POINTER :: CORQ
    INTEGER :: IRQ, NVAR
    OUTREQ_COUNT = 0
    IF (NREOQ <= 0) RETURN
    CORQ => FORQ
    DO IRQ = 1, NREOQ
      NVAR = CORQ%OQI(3)
      IF (NVAR > 0) OUTREQ_COUNT = OUTREQ_COUNT + COUNT(CORQ%IVTYP(1:NVAR) == IVT)
      IF (IRQ < NREOQ) CORQ => CORQ%NEXTORQ
    END DO
  END FUNCTION OUTREQ_COUNT

  SUBROUTINE PUT_STEP(SPEC, IT)
    USE TIMECOMM, ONLY: DT, TIMCO
    USE SWCOMM2, ONLY: RDTIM
    TYPE(C_PTR), INTENT(IN) :: SPEC
    INTEGER, INTENT(IN) :: IT
    CALL PUTI(SPEC, 'IT', SWG_STEP, IT)
    CALL PUTD(SPEC, 'DT', SWG_STEP, 's', DT)
    CALL PUTD(SPEC, 'TIMCO', SWG_STEP, 's', TIMCO)
    CALL PUTD(SPEC, 'RDTIM', SWG_STEP, '1/s', RDTIM)
  END SUBROUTINE PUT_STEP

  ! ---------------------------------------------------------------------------------------------
  ! mutable solve state. AC2(MDC,MSC,MCGRD) and AC1 are action densities N(theta,sigma) per point,
  ! direction index fastest. COMPDA(MCGRD,MCMVAR) mixes forcing and solver-written columns; until
  ! the access audit (lane m0-oracle) classifies every column it is handed over whole as mutable
  ! state, which is the fail-safe class (snapshot/restore/sync cover it).
  SUBROUTINE PUT_STATE(SPEC, AC1, COMPDA)
    USE SWCOMM3, ONLY: MDC, MSC, MCGRD, MCMVAR
    USE M_GENARR, ONLY: AC2
    TYPE(C_PTR), INTENT(IN) :: SPEC
    REAL, INTENT(INOUT), TARGET, CONTIGUOUS :: AC1(:,:,:), COMPDA(:,:)
    ! AC2 is allocated by swanpre1.ftn:5123; AC1 and COMPDA are the caller's allocated arrays
    ! (swanmain.ftn:529-586, AC1(0,0,0) for a stationary run without S&L)
    IF (NEED(ALLOCATED(AC2), 'AC2')) CALL PUTRA(SPEC, 'AC2', SWG_STATE, 'm2s2/rad2', AC2, 3, SHAPE(AC2))
    CALL PUTRA(SPEC, 'AC1', SWG_STATE, 'm2s2/rad2', AC1, 3, SHAPE(AC1))
    CALL PUTRA(SPEC, 'COMPDA', SWG_STATE, ' ', COMPDA, 2, SHAPE(COMPDA))
  END SUBROUTINE PUT_STATE

END MODULE SWGHOST
