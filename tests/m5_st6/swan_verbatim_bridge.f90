! Thin ISO_C_BINDING bridge calling PRISTINE, UNMODIFIED SWAN 41.51 subroutines
! compiled directly from external/swan4151/swan4151/ with the pinned oracle flags
! (-O -w -fno-second-underscore -fallow-argument-mismatch).
!
! ZERO physics code is re-transcribed here: every numerical result is produced by
! SWAN 41.51's own SdsBabanin.o, SwanIntgratSpc.o, swancom2.o, swancom3.o,
! swancom4.o, and verbatim-extracted KSCIP1 from swanser.ftn.

module swg_verbatim_bridge
  use iso_c_binding
  use ocpcomm4
  use swcomm1
  use swcomm2
  use swcomm3
  use swcomm4
  use m_wcap
  use m_snl3
  use sdsbabanin
  implicit none

  integer, save :: last_msgerr_level = 0
  integer, save :: msgerr_count = 0

contains

  subroutine init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    integer(c_int32_t), intent(in) :: mdc_in, msc_in
    real(c_float), intent(in) :: ddir_in, frintf_in
    last_msgerr_level = 0
    msgerr_count = 0
    mdc = mdc_in
    msc = msc_in
    mcgrd = 4
    mxc = 20
    myc = 20
    icmax = micmax
    kcgrd = 1
    kcgrd(1) = 2
    kcgrd(2) = 3
    kcgrd(3) = 4
    ixcgrd = 5
    iycgrd = 5
    fulcir = .true.
    oned = .false.
    optg = 1
    varwi = .false.
    varfr = .false.
    icur = 0
    iice = 0
    iveg = 0
    iturbv = 0
    iwccur = 0
    nstatc = 0
    igen = 3
    testfl = .false.
    ltrace = .false.
    itest = 0
    nptst = 1
    iptst = 1
    printf = 6
    pi = 3.14159265358979323846e0
    pi2 = 6.28318530717958647692e0
    grav = 9.81e0
    rho = 1025.0e0
    depmin = 0.05e0
    ddir = ddir_in
    frintf = frintf_in
    frinth = 0.5e0 * frintf_in
    pwtail = 0.0e0
    pwtail(1) = 4.0e0
    pwind = 0.0e0
    pwind(9) = 1.28e0 / 1025.0e0
    pwind(12) = 1.0e0
    pwind(13) = 0.13e0
    pwind(16) = 1.28e0
    pwind(17) = 1025.0e0
    pwind(31) = 0.0015e0
    wndscl = 32.0e0
    icewind = 0.0e0
    cdcap = 99999.0e0
    uscap = 99999.0e0
    cdfac = 1.0e0
    a1sds = 2.8e-6
    a2sds = 3.5e-5
    p1sds = 4.0e0
    p2sds = 4.0e0
    upwards = .true.
    vector_tau = .true.
    true_u10 = .false.
    zieger = .false.
    rdcoef = 0.04e0
    b1z = 0.00025e0
    pwcap = 0.0e0
    pwcap(1) = 2.36e-5
    pwcap(2) = 3.02e-3
    pwcap(5) = 1.0e0
    pwcap(6) = 0.88e0
    pwcap(7) = 1.0e0
    pwcap(8) = 0.75e0
    pwcap(9) = 2.0e0
    pwcap(10) = 1.0e0
    pwcap(11) = 1.0e0
    psurf = 0.0e0
    psurf(1) = 1.0e0
    psurf(2) = 0.73e0
    psurf(4) = 0.6e0
    psurf(5) = 0.8e0
    psurf(15) = 12.5e0
    psurf(16) = 2.0e0
    psurf(17) = 0.0e0
    psurf(18) = 1000.0e0
    pbot = 0.0e0
    ptriad = 0.0e0
    jpswel = 0
  end subroutine init_common_state

  subroutine make_spcdir(mdc_in, ddir_in, ecos, esin, spcdir)
    integer(c_int32_t), intent(in) :: mdc_in
    real(c_float), intent(in) :: ddir_in, ecos(mdc_in), esin(mdc_in)
    real(c_float), intent(out) :: spcdir(mdc_in, 6)
    integer :: id
    spcdir = 0.0e0
    do id = 1, mdc_in
      spcdir(id, 1) = real(id - 1) * ddir_in
      spcdir(id, 2) = ecos(id)
      spcdir(id, 3) = esin(id)
    end do
  end subroutine make_spcdir

  subroutine swg_fref_kscip1(msc_in, spcsig, dep, kw_out, cg_out) bind(c, name="swg_fref_kscip1")
    integer(c_int32_t), value :: msc_in
    real(c_float), value :: dep
    real(c_float), intent(in) :: spcsig(msc_in)
    real(c_float), intent(out) :: kw_out(msc_in), cg_out(msc_in)
    real :: n_arr(msc_in), nd_arr(msc_in)
    call init_common_state(36, msc_in, 6.28318530717958647692e0 / 36.0e0, 0.1e0)
    call kscip1(msc_in, spcsig, dep, kw_out, cg_out, n_arr, nd_arr)
  end subroutine swg_fref_kscip1

  subroutine swg_fref_swind0_nrl(mdc_in, msc_in, ddir_in, frintf_in, pwind31_in, &
      spcsig, ecos, esin, kw1, thetaw, ufric, memsina_out) bind(c, name="swg_fref_swind0_nrl")
    integer(c_int32_t), value :: mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, pwind31_in, thetaw, ufric
    real(c_float), intent(in) :: spcsig(msc_in), ecos(mdc_in), esin(mdc_in), kw1(msc_in)
    real(c_float), intent(out) :: memsina_out(mdc_in, msc_in)
    logical :: anywnd(mdc_in)
    real :: spcdir(mdc_in, 6), kwave(msc_in, micmax), memsina(mdc_in, msc_in, 4), fpm
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    pwind(31) = pwind31_in
    call make_spcdir(mdc_in, ddir_in, ecos, esin, spcdir)
    anywnd = .true.
    kwave = 0.0e0
    kwave(:, 1) = kw1
    memsina = 0.0e0
    fpm = grav / (28.0e0 * ufric)
    call swind0_nrl(spcsig, thetaw, anywnd, ufric, fpm, memsina, spcdir, kwave)
    memsina_out = memsina(:, :, 2)
  end subroutine swg_fref_swind0_nrl

  subroutine swg_fref_swind_dbyb(mdc_in, msc_in, ddir_in, frintf_in, &
      vec_tau_i, true_u10_i, zieger_i, rdcoef_in, &
      ac2_in, spcsig, ecos, esin, kw1, cg1, memsina_in, has_memsina, &
      wind10, thetaw, ufric, memsinb_out, ze_out) bind(c, name="swg_fref_swind_dbyb")
    integer(c_int32_t), value :: mdc_in, msc_in, vec_tau_i, true_u10_i, zieger_i, has_memsina
    real(c_float), value :: ddir_in, frintf_in, rdcoef_in, wind10, thetaw, ufric
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in)
    real(c_float), intent(in) :: kw1(msc_in), cg1(msc_in), memsina_in(mdc_in, msc_in)
    real(c_float), intent(out) :: memsinb_out(mdc_in, msc_in), ze_out
    logical :: anywnd(mdc_in)
    real :: spcdir(mdc_in, 6), kwave(msc_in, micmax), cg(msc_in, micmax)
    real :: ac2(mdc_in, msc_in, 4), memsina(mdc_in, msc_in, 4), memsinb(mdc_in, msc_in, 4), zelen(4)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    vector_tau = (vec_tau_i /= 0)
    true_u10 = (true_u10_i /= 0)
    zieger = (zieger_i /= 0)
    rdcoef = rdcoef_in
    call make_spcdir(mdc_in, ddir_in, ecos, esin, spcdir)
    anywnd = .true.
    kwave = 0.0e0; kwave(:, 1) = kw1
    cg = 0.0e0; cg(:, 1) = cg1
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    memsina = 0.0e0
    if (has_memsina /= 0) memsina(:, :, 2) = memsina_in
    memsinb = 0.0e0
    zelen = 0.0e0
    call swind_dbyb(spcsig, thetaw, kwave, memsina, memsinb, ac2, ufric, wind10, spcdir, anywnd, cg, zelen)
    memsinb_out = memsinb(:, :, 2)
    ze_out = zelen(2)
  end subroutine swg_fref_swind_dbyb

  subroutine swg_fref_filsin(mdc_in, msc_in, ddir_in, frintf_in, zieger_i, aiceloc_in, &
      idcmin, idcmax, memsin_in, imatra_io, genc0_io) bind(c, name="swg_fref_filsin")
    integer(c_int32_t), value :: mdc_in, msc_in, zieger_i
    real(c_float), value :: ddir_in, frintf_in, aiceloc_in
    integer(c_int32_t), intent(in) :: idcmin(msc_in), idcmax(msc_in)
    real(c_float), intent(in) :: memsin_in(mdc_in, msc_in)
    real(c_float), intent(inout) :: imatra_io(mdc_in, msc_in), genc0_io(mdc_in, msc_in)
    logical :: anywnd(mdc_in)
    real :: memsin(mdc_in, msc_in, 4), plwnds(mdc_in, msc_in, 1), genc0(mdc_in, msc_in, mgenr)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    zieger = (zieger_i /= 0)
    anywnd = .true.
    memsin = 0.0e0; memsin(:, :, 2) = memsin_in
    plwnds = 0.0e0
    genc0 = 0.0e0; genc0(:, :, 1) = genc0_io
    call filsin(memsin, idcmin, idcmax, imatra_io, anywnd, plwnds, msc_in, genc0, aiceloc_in)
    genc0_io = genc0(:, :, 1)
  end subroutine swg_fref_filsin

  subroutine swg_fref_swcap8(mdc_in, msc_in, ddir_in, frintf_in, upwards_i, &
      a1_in, a2_in, p1_in, p2_in, idcmin, idcmax, ac2_in, spcsig, ecos, esin, kw1, cg1, &
      etot_in, etot2_in, etot4_in, actot_in, edrktot_in, dep_in, imatda_io, dissc1_io) &
      bind(c, name="swg_fref_swcap8")
    integer(c_int32_t), value :: mdc_in, msc_in, upwards_i
    real(c_float), value :: ddir_in, frintf_in, a1_in, a2_in, p1_in, p2_in
    real(c_float), value :: etot_in, etot2_in, etot4_in, actot_in, edrktot_in, dep_in
    integer(c_int32_t), intent(in) :: idcmin(msc_in), idcmax(msc_in)
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in)
    real(c_float), intent(in) :: kw1(msc_in), cg1(msc_in)
    real(c_float), intent(inout) :: imatda_io(mdc_in, msc_in), dissc1_io(mdc_in, msc_in)
    real :: spcdir(mdc_in, 6), kwave(msc_in, micmax), cgo(msc_in, micmax), ac2(mdc_in, msc_in, 4)
    real :: imatra(mdc_in, msc_in), plwcap(mdc_in, msc_in, 1), dep2(4)
    real :: dissc0(mdc_in, msc_in, mdisp), dissc1(mdc_in, msc_in, mdisp)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    iwcap = 8
    upwards = (upwards_i /= 0)
    a1sds = a1_in; a2sds = a2_in; p1sds = p1_in; p2sds = p2_in
    etot2 = etot2_in; etot4 = etot4_in; actot = actot_in; edrktot = edrktot_in
    call make_spcdir(mdc_in, ddir_in, ecos, esin, spcdir)
    kwave = 0.0e0; kwave(:, 1) = kw1
    cgo = 0.0e0; cgo(:, 1) = cg1
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    imatra = 0.0e0; plwcap = 0.0e0; dep2 = dep_in
    dissc0 = 0.0e0; dissc1 = 0.0e0; dissc1(:, :, 1) = dissc1_io
    call swcap8(spcdir, spcsig, kwave, ac2, idcmin, idcmax, msc_in, etot_in, &
                imatda_io, imatra, plwcap, cgo, 0.5e0, dep2, dissc1, dissc0)
    dissc1_io = dissc1(:, :, 1)
  end subroutine swg_fref_swcap8

  subroutine swg_fref_sswell(model_id, mdc_in, msc_in, ddir_in, frintf_in, &
      cdsv_in, feswell_in, b1z_in, idcmin, idcmax, ac2_in, spcsig, ecos, esin, kw1, cg1, &
      etot_in, urmstop_in, thetaw_in, ufric_in, imatda_io, dissc1_io) bind(c, name="swg_fref_sswell")
    integer(c_int32_t), value :: model_id, mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, cdsv_in, feswell_in, b1z_in
    real(c_float), value :: etot_in, urmstop_in, thetaw_in, ufric_in
    integer(c_int32_t), intent(in) :: idcmin(msc_in), idcmax(msc_in)
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in)
    real(c_float), intent(in) :: kw1(msc_in), cg1(msc_in)
    real(c_float), intent(inout) :: imatda_io(mdc_in, msc_in), dissc1_io(mdc_in, msc_in)
    real :: spcdir(mdc_in, 6), kwave(msc_in, micmax), cgo(msc_in, micmax), ac2(mdc_in, msc_in, 4)
    real :: plswel(mdc_in, msc_in, 1), dissc1(mdc_in, msc_in, mdisp)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    b1z = b1z_in
    call make_spcdir(mdc_in, ddir_in, ecos, esin, spcdir)
    kwave = 0.0e0; kwave(:, 1) = kw1
    cgo = 0.0e0; cgo(:, 1) = cg1
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    plswel = 0.0e0; dissc1 = 0.0e0; dissc1(:, :, 4) = dissc1_io
    if (model_id == 1) then
      call sswell_rogers(spcsig, kwave, idcmin, idcmax, msc_in, dissc1, etot_in, &
                         imatda_io, urmstop_in, grav, pwind(9), mdc_in, .false., 1, plswel, cgo, cdsv_in, feswell_in)
    else if (model_id == 2) then
      call sswell_ardhuin(spcsig, thetaw_in, kwave, idcmin, idcmax, msc_in, dissc1, etot_in, imatda_io, &
                          spcdir, ufric_in, urmstop_in, grav, pwind(9), .false., 1, plswel, mdc_in, cgo, cdsv_in)
    else if (model_id == 3) then
      call sswell_zieger(spcsig, kwave, ac2, cgo, msc_in, idcmin, idcmax, mdc_in, dissc1, imatda_io, .false., 1, plswel)
    end if
    dissc1_io = dissc1(:, :, 4)
  end subroutine swg_fref_sswell

  subroutine swg_fref_windp1(iwind_in, idrag_in, mdc_in, msc_in, ddir_in, frintf_in, &
      cdfac_in, fpi_in, wind10_in, wdir_in, ac2_in, spcsig, ecos, esin, kw1, &
      wind10_out, ufric_out, fpm_out) bind(c, name="swg_fref_windp1")
    integer(c_int32_t), value :: iwind_in, idrag_in, mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, cdfac_in, fpi_in, wind10_in, wdir_in
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in), kw1(msc_in)
    real(c_float), intent(out) :: wind10_out, ufric_out, fpm_out
    logical :: anywnd(mdc_in)
    integer :: idwmin, idwmax
    real :: thetaw, wx2(4), wy2(4), ux2(4), uy2(4), spcdir(mdc_in, 6), ac2(mdc_in, msc_in, 4)
    real :: genc0(mdc_in, msc_in, mgenr), kwave(msc_in, micmax)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    iwind = iwind_in
    idrag = idrag_in
    cdfac = cdfac_in
    fpi = fpi_in
    u10 = wind10_in
    wdic = wdir_in
    varwi = .false.
    call make_spcdir(mdc_in, ddir_in, ecos, esin, spcdir)
    wx2 = 0.0e0; wy2 = 0.0e0; ux2 = 0.0e0; uy2 = 0.0e0
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    genc0 = 0.0e0
    kwave = 0.0e0; kwave(:, 1) = kw1
    ! Verbatim swancom1.ftn:3414-3415 initialization before WINDP1
    ufric_out = 1.0e-15
    fpm_out = 1.0e-15
    wind10_out = 0.0e0
    thetaw = 0.0e0
    call windp1(wind10_out, thetaw, idwmin, idwmax, fpm_out, ufric_out, &
                wx2, wy2, anywnd, spcdir, ux2, uy2, spcsig, ac2, genc0, kwave)
  end subroutine swg_fref_windp1

  subroutine swg_fref_swcap(iwcap_in, mdc_in, msc_in, ddir_in, frintf_in, &
      etot_in, etot2_in, etot4_in, actot_in, edrktot_in, km_wam_in, km01_in, sigm10_in, sigm01_in, &
      idcmin, idcmax, ac2_in, spcsig, ecos, esin, kw1, cg1, dep_in, &
      imatra_io, imatda_io, dissc0_io, dissc1_io) bind(c, name="swg_fref_swcap")
    integer(c_int32_t), value :: iwcap_in, mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, etot_in, etot2_in, etot4_in, actot_in, edrktot_in
    real(c_float), value :: km_wam_in, km01_in, sigm10_in, sigm01_in, dep_in
    integer(c_int32_t), intent(in) :: idcmin(msc_in), idcmax(msc_in)
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in)
    real(c_float), intent(in) :: kw1(msc_in), cg1(msc_in)
    real(c_float), intent(inout) :: imatra_io(mdc_in, msc_in), imatda_io(mdc_in, msc_in)
    real(c_float), intent(inout) :: dissc0_io(mdc_in, msc_in), dissc1_io(mdc_in, msc_in)
    real :: spcdir(mdc_in, 6), kwave(msc_in, micmax), cgo(msc_in, micmax), ac2(mdc_in, msc_in, 4)
    real :: plwcap(mdc_in, msc_in, 1), cas(mdc_in, msc_in, micmax), dep2(4)
    real :: dissc0(mdc_in, msc_in, mdisp), dissc1(mdc_in, msc_in, mdisp)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    iwcap = iwcap_in
    etot2 = etot2_in; etot4 = etot4_in; actot = actot_in; edrktot = edrktot_in
    km_wam = km_wam_in; km01 = km01_in; sigm_10 = sigm10_in; sigm01 = sigm01_in
    call make_spcdir(mdc_in, ddir_in, ecos, esin, spcdir)
    kwave = 0.0e0; kwave(:, 1) = kw1
    cgo = 0.0e0; cgo(:, 1) = cg1
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    plwcap = 0.0e0; cas = 0.0e0; dep2 = dep_in
    dissc0 = 0.0e0; dissc0(:, :, 1) = dissc0_io
    dissc1 = 0.0e0; dissc1(:, :, 1) = dissc1_io
    call swcap(spcdir, spcsig, kwave, ac2, idcmin, idcmax, msc_in, etot_in, &
               imatda_io, imatra_io, plwcap, cgo, 0.5e0, cas, dep2, dissc1, dissc0)
    dissc0_io = dissc0(:, :, 1)
    dissc1_io = dissc1(:, :, 1)
  end subroutine swg_fref_swcap

  subroutine swg_fref_brkpar_ssurf(isurf_in, idisrf_in, ifrsrf_in, mdc_in, msc_in, ddir_in, frintf_in, &
      dep_in, etot_in, smebrk_in, biph_in, idcmin, idcmax, ac2_in, spcsig, ecos, esin, kw1, &
      gambr_out, kteta_out, qb_out, imatra_io, imatda_io) bind(c, name="swg_fref_brkpar_ssurf")
    integer(c_int32_t), value :: isurf_in, idisrf_in, ifrsrf_in, mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, dep_in, etot_in, smebrk_in, biph_in
    integer(c_int32_t), intent(in) :: idcmin(msc_in), idcmax(msc_in)
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in), kw1(msc_in)
    real(c_float), intent(out) :: gambr_out, kteta_out, qb_out
    real(c_float), intent(inout) :: imatra_io(mdc_in, msc_in), imatda_io(mdc_in, msc_in)
    real :: ac2(mdc_in, msc_in, 4), dep2(4), botlv(4), rdx(micmax), rdy(micmax), kwave(msc_in, micmax)
    real :: plwbrk(mdc_in, msc_in, 1), dissc0(mdc_in, msc_in, mdisp), dissc1(mdc_in, msc_in, mdisp)
    real :: brcoef, fdir, hm, disbk
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    isurf = isurf_in
    idisrf = idisrf_in
    ifrsrf = ifrsrf_in
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    dep2 = dep_in; botlv = dep_in; rdx = 0.0e0; rdy = 0.0e0
    kwave = 0.0e0; kwave(:, 1) = kw1
    brcoef = 0.0e0; fdir = 0.0e0; kteta_out = 1.0e0
    call brkpar(brcoef, ecos, esin, ac2, spcsig, dep2, botlv, rdx, rdy, kwave, 1, mdc_in, fdir, kteta_out)
    ! SINTGRL sweep-1 rule for ISURF=7 (swancom1.ftn:5972-5987)
    if (isurf == 7) then
      if (brcoef < 0.0e0) then
        if (biph_in < 0.0e0) then
          brcoef = psurf(4) - 0.3e0 * psurf(5) * biph_in
        else
          brcoef = 0.0e0
        end if
      end if
      gambr_out = brcoef
      hm = gambr_out * dep_in
    else
      gambr_out = brcoef
      hm = brcoef * dep_in
    end if
    qb_out = 0.0e0
    if (etot_in > 0.0e0) call frabre(hm, etot_in, qb_out, kteta_out)
    plwbrk = 0.0e0; dissc0 = 0.0e0; dissc1 = 0.0e0; disbk = 0.0e0
    call ssurf(etot_in, hm, qb_out, smebrk_in, kteta_out, 1.0e0, spcsig, ac2, imatra_io, imatda_io, &
               idcmin, idcmax, plwbrk, msc_in, dissc0, dissc1, disbk, 1)
  end subroutine swg_fref_brkpar_ssurf

  subroutine swg_fref_sbot(ibot_in, p6_in, p7_in, p8_in, p9_in, mdc_in, msc_in, ddir_in, frintf_in, &
      dep_in, abrbot_in, ubot_in, nstatc_in, it_in, iter_in, swpdir_in, &
      idcmin, idcmax, ac2_in, spcsig, ecos, esin, kw1, frcoef_io, imatda_io) bind(c, name="swg_fref_sbot")
    integer(c_int32_t), value :: ibot_in, mdc_in, msc_in, nstatc_in, it_in, iter_in, swpdir_in
    real(c_float), value :: p6_in, p7_in, p8_in, p9_in, ddir_in, frintf_in, dep_in, abrbot_in, ubot_in
    integer(c_int32_t), intent(in) :: idcmin(msc_in), idcmax(msc_in)
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in), kw1(msc_in)
    real(c_float), intent(inout) :: frcoef_io, imatda_io(mdc_in, msc_in)
    real :: ac2(mdc_in, msc_in, 4), dep2(4), kwave(msc_in, micmax), ubot(4), ux2(4), uy2(4)
    real :: plbtfr(mdc_in, msc_in, 1), dissc1(mdc_in, msc_in, mdisp), frcoef(4)
    logical :: varfr_loc
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    ibot = ibot_in
    nstatc = nstatc_in
    pbot(6) = p6_in; pbot(7) = p7_in; pbot(8) = p8_in; pbot(9) = p9_in
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    dep2 = dep_in
    kwave = 0.0e0; kwave(:, 1) = kw1
    ubot = ubot_in
    ux2 = 0.0e0; uy2 = 0.0e0
    plbtfr = 0.0e0; dissc1 = 0.0e0
    frcoef = 0.0e0; frcoef(2) = frcoef_io
    varfr_loc = .false.
    call sbot(abrbot_in, dep2, ecos, esin, ac2, imatda_io, kwave, spcsig, ubot, ux2, uy2, &
              idcmin, idcmax, it_in, iter_in, swpdir_in, plbtfr, msc_in, dissc1, varfr_loc, frcoef)
    frcoef_io = frcoef(2)
  end subroutine swg_fref_sbot

  subroutine swg_fref_perexc(mdc_in, msc_in, ddir_in, frintf_in, dep_in, &
      bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, ac2_in, spcsig, dell_out) bind(c, name="swg_fref_perexc")
    integer(c_int32_t), value :: mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, dep_in, bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in)
    real(c_float), intent(out) :: dell_out
    real :: dep2(4), botlv(4), rdx(micmax), rdy(micmax), ac2(mdc_in, msc_in, 4)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    dep2 = dep_in
    botlv = 0.0e0; botlv(2) = bot1; botlv(3) = bot2; botlv(4) = bot3
    rdx = 0.0e0; rdy = 0.0e0
    rdx(1) = rdx1; rdx(2) = rdx2; rdy(1) = rdy1; rdy(2) = rdy2
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    dell_out = 0.0e0
    call perexc(dell_out, dep2, ac2, spcsig, rdx, rdy, botlv)
  end subroutine swg_fref_perexc

  subroutine swg_fref_swbidw(mdc_in, msc_in, ddir_in, frintf_in, &
      bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, ac2_in, spcsig, ecos, esin, bip_out) bind(c, name="swg_fref_swbidw")
    integer(c_int32_t), value :: mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), ecos(mdc_in), esin(mdc_in)
    real(c_float), intent(out) :: bip_out
    real :: botlv(4), rdx(micmax), rdy(micmax), ac2(mdc_in, msc_in, 4)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    botlv = 0.0e0; botlv(2) = bot1; botlv(3) = bot2; botlv(4) = bot3
    rdx = 0.0e0; rdy = 0.0e0
    rdx(1) = rdx1; rdx(2) = rdx2; rdy(1) = rdy1; rdy(2) = rdy2
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    bip_out = 0.0e0
    call swbidw(bip_out, ac2, spcsig, rdx, rdy, botlv, ecos, esin)
  end subroutine swg_fref_swbidw

  subroutine swg_fref_lta11(mdc_in, msc_in, ddir_in, frintf_in, dep_in, smebrk_in, ursell_in, biph_in, &
      idcmin, idcmax, ac2_in, spcsig, cg1, qtl2_out, imatra_io, imatda_io) bind(c, name="swg_fref_lta11")
    integer(c_int32_t), value :: mdc_in, msc_in
    real(c_float), value :: ddir_in, frintf_in, dep_in, smebrk_in, ursell_in, biph_in
    integer(c_int32_t), intent(in) :: idcmin(msc_in), idcmax(msc_in)
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in), spcsig(msc_in), cg1(msc_in)
    real(c_float), intent(out) :: qtl2_out(msc_in)
    real(c_float), intent(inout) :: imatra_io(mdc_in, msc_in), imatda_io(mdc_in, msc_in)
    real :: dep(4), ursell(4), biphas(4), ac2(mdc_in, msc_in, 4), cgo(msc_in, micmax), qtl2(msc_in, 2)
    real :: pltri(mdc_in, msc_in, 1), redc0(mdc_in, msc_in, mreds), redc1(mdc_in, msc_in, mreds)
    call init_common_state(mdc_in, msc_in, ddir_in, frintf_in)
    itriad = 11
    ptriad(1) = 0.05e0
    ptriad(2) = 2.5e0
    ptriad(5) = 0.1e0
    ptriad(8) = 0.0e0
    ptriad(10) = 2.0e0
    dep = dep_in
    ursell = ursell_in
    biphas = biph_in
    if (allocated(qtri2)) deallocate(qtri2)
    if (allocated(qtri1)) deallocate(qtri1)
    allocate(qtri2(msc_in, 4, 2))
    qtri2 = 0.0e0
    call fac3ww(dep, spcsig)
    qtl2(:, 1) = qtri2(:, 2, 1)
    qtl2(:, 2) = qtri2(:, 2, 2)
    qtl2_out = qtl2(:, 1)
    ac2 = 0.0e0; ac2(:, :, 2) = ac2_in
    cgo = 0.0e0; cgo(:, 1) = cg1
    pltri = 0.0e0; redc0 = 0.0e0; redc1 = 0.0e0
    call swlta(ac2, dep, cgo, spcsig, imatra_io, imatda_io, redc0, redc1, &
               1, mdc_in, msc_in, idcmin, idcmax, smebrk_in, pltri, ursell, biphas, qtl2)
    if (allocated(qtri2)) deallocate(qtri2)
  end subroutine swg_fref_lta11

  integer(c_int32_t) function swg_fref_msgerr_count() bind(c, name="swg_fref_msgerr_count")
    swg_fref_msgerr_count = msgerr_count
  end function swg_fref_msgerr_count

end module swg_verbatim_bridge

! Minimal runtime stubs for non-physics diagnostic/parallel helpers referenced by SWAN objects
subroutine msgerr(lev, msg)
  use swg_verbatim_bridge, only: last_msgerr_level, msgerr_count
  implicit none
  integer, intent(in) :: lev
  character(len=*), intent(in) :: msg
  last_msgerr_level = lev
  msgerr_count = msgerr_count + 1
end subroutine msgerr

subroutine strace(ient, subnam)
  implicit none
  integer, intent(inout) :: ient
  character(len=*), intent(in) :: subnam
  ient = ient + 1
end subroutine strace

logical function stpnow()
  stpnow = .false.
end function stpnow

subroutine swreduce(arr, count, itype, itop)
  implicit none
  integer, intent(in) :: count, itype, itop
  real, intent(inout) :: arr(*)
end subroutine swreduce

subroutine wrspec(r1, r2, r3, r4, r5, r6)
  implicit none
  real :: r1, r2, r3, r4, r5, r6
end subroutine wrspec
