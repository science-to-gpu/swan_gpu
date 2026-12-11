! Verbatim SWAN 41.51 unstructured oracle reference driver (lane stage2-unstruct-exec).
! Linked directly against unmodified precompiled pinned serial oracle object files
! ($SWG_ROOT_MAIN/oracle/build/serial/*.o, exe sha256 bbd80445..., zero manual Fortran transcription).
! Exposes C-callable entry points exercising verbatim SwanGridCell, SwanGradDepthorK, SwanGradVel,
! SwanDispParm, SwanPropvelX, SwanSweepSel, SwanPropvelS, SwanTranspX, SwanTranspAc, SwanConvAccur,
! and SwanConvStopc.
module swg_unstruct_ref_driver
  use, intrinsic :: iso_c_binding
  use OCPCOMM4
  use SWCOMM2
  use SWCOMM3
  use SWCOMM4
  use M_PARALL
  use SwanGriddata
  use SwanGridobjects
  use SwanCompdata
  implicit none

contains

  subroutine ensure_common_init(pi_in, grav_in, depmin_in, kspher_in, rearth_in, yoffs_in)
    real(c_float), intent(in) :: pi_in, grav_in, depmin_in, rearth_in, yoffs_in
    integer(c_int32_t), intent(in) :: kspher_in
    LTRACE = .false.
    ITEST = 0
    ITRACE = 0
    TESTFL = .false.
    PARLL = .false.
    NPROC = 1
    INODE = 1
    IAMMASTER = .true.
    NPTST = 0
    IQCM = 0
    IDIFFR = 0
    IMUD = 0
    VARMUD = .false.
    PMUD = 0.0
    NUMOBS = 0
    WAVAGE = 0.0
    PI = pi_in
    PI2 = 2.0 * pi_in
    DEGRAD = pi_in / 180.0
    GRAV = grav_in
    DEPMIN = depmin_in
    KSPHER = kspher_in
    REARTH = rearth_in
    LENDEG = rearth_in * pi_in / 180.0
    YOFFS = yoffs_in
    XOFFS = 0.0
    ICMAX = 3
    OPTG = 5
  end subroutine ensure_common_init

  ! Setup unstructured gridobject via verbatim SwanGridVert + SwanGridCell and return cell geometry & nextcell.
  subroutine swan_ref_grid_cell(nv, nc, vx, vy, vmk, cellv, pi_in, &
                                rdx1, rdx2, rdy1, rdy2, th1, th2, cx, cy, carea, &
                                vcell_ptr, vcell, vnext) bind(C, name='swan_ref_grid_cell')
    integer(c_int32_t), value :: nv, nc
    real(c_float), intent(in) :: vx(nv), vy(nv)
    integer(c_int32_t), intent(in) :: vmk(nv), cellv(3, nc)
    real(c_float), value :: pi_in
    real(c_float), intent(out) :: rdx1(3, nc), rdx2(3, nc), rdy1(3, nc), rdy2(3, nc)
    real(c_float), intent(out) :: th1(3, nc), th2(3, nc), cx(nc), cy(nc), carea(nc)
    integer(c_int32_t), intent(out) :: vcell_ptr(nv + 1)
    integer(c_int32_t), intent(out) :: vcell(*), vnext(*)
    integer :: ic, iv, j, k

    call ensure_common_init(pi_in, 9.81, 0.05, 0, 6366197.5, 0.0)
    nverts = nv
    ncells = nc
    if (associated(gridobject%vert_grid)) deallocate(gridobject%vert_grid)
    if (associated(gridobject%cell_grid)) deallocate(gridobject%cell_grid)
    allocate(gridobject%vert_grid(nv))
    allocate(gridobject%cell_grid(nc))

    call SwanGridVert(nv, vx, vy, vmk)
    call SwanGridCell(nc, nv, vx, vy, cellv)

    do ic = 1, nc
      cx(ic) = gridobject%cell_grid(ic)%attr(CELLCX)
      cy(ic) = gridobject%cell_grid(ic)%attr(CELLCY)
      carea(ic) = gridobject%cell_grid(ic)%attr(CELLAREA)
      do j = 1, 3
        rdx1(j, ic) = gridobject%cell_grid(ic)%geom(j)%rdx1
        rdx2(j, ic) = gridobject%cell_grid(ic)%geom(j)%rdx2
        rdy1(j, ic) = gridobject%cell_grid(ic)%geom(j)%rdy1
        rdy2(j, ic) = gridobject%cell_grid(ic)%geom(j)%rdy2
        th1(j, ic)  = gridobject%cell_grid(ic)%geom(j)%th1
        th2(j, ic)  = gridobject%cell_grid(ic)%geom(j)%th2
      end do
    end do

    k = 1
    do iv = 1, nv
      vcell_ptr(iv) = k
      do j = 1, gridobject%vert_grid(iv)%noc
        vcell(k) = gridobject%vert_grid(iv)%cell(j)%atti(CELLID)
        vnext(k) = gridobject%vert_grid(iv)%cell(j)%atti(NEXTCELL)
        k = k + 1
      end do
    end do
    vcell_ptr(nv + 1) = k
  end subroutine swan_ref_grid_cell

  ! Call verbatim SwanGradDepthorK on currently loaded gridobject for all vertices 1..nv.
  subroutine swan_ref_grad_depth_or_k(nv, msc_in, irefr_in, itfre_in, icur_in, pnums32, &
                                      kspher_in, pi_in, grav_in, depmin_in, rearth_in, yoffs_in, &
                                      dep2, spcsig, dhdx_out, dhdy_out, dkdx_out, dkdy_out) &
                                      bind(C, name='swan_ref_grad_depth_or_k')
    integer(c_int32_t), value :: nv, msc_in, irefr_in, itfre_in, icur_in, pnums32, kspher_in
    real(c_float), value :: pi_in, grav_in, depmin_in, rearth_in, yoffs_in
    real(c_float), intent(in) :: dep2(nv), spcsig(msc_in)
    real(c_float), intent(out) :: dhdx_out(nv), dhdy_out(nv), dkdx_out(msc_in, nv), dkdy_out(msc_in, nv)
    real :: mudl2(nv)
    integer :: iv

    call ensure_common_init(pi_in, grav_in, depmin_in, kspher_in, rearth_in, yoffs_in)
    nverts = nv
    MSC = msc_in
    IREFR = irefr_in
    ITFRE = itfre_in
    ICUR = icur_in
    PNUMS = 0.0
    PNUMS(32) = real(pnums32)
    mudl2 = 0.0
    do iv = 1, nv
      call SwanGradDepthorK(dep2, mudl2, spcsig, dhdx_out(iv), dhdy_out(iv), &
                            dkdx_out(1, iv), dkdy_out(1, iv), iv)
    end do
  end subroutine swan_ref_grad_depth_or_k

  ! Call verbatim SwanGradVel on currently loaded gridobject for all vertices 1..nv.
  subroutine swan_ref_grad_vel(nv, irefr_in, itfre_in, kspher_in, pi_in, depmin_in, rearth_in, yoffs_in, &
                               dep2, ux2, uy2, duxdx_out, duxdy_out, duydx_out, duydy_out) &
                               bind(C, name='swan_ref_grad_vel')
    integer(c_int32_t), value :: nv, irefr_in, itfre_in, kspher_in
    real(c_float), value :: pi_in, depmin_in, rearth_in, yoffs_in
    real(c_float), intent(in) :: dep2(nv), ux2(nv), uy2(nv)
    real(c_float), intent(out) :: duxdx_out(nv), duxdy_out(nv), duydx_out(nv), duydy_out(nv)
    integer :: iv

    call ensure_common_init(pi_in, 9.81, depmin_in, kspher_in, rearth_in, yoffs_in)
    nverts = nv
    IREFR = irefr_in
    ITFRE = itfre_in
    ICUR = 1
    do iv = 1, nv
      call SwanGradVel(dep2, ux2, uy2, duxdx_out(iv), duxdy_out(iv), duydx_out(iv), duydy_out(iv), iv)
    end do
  end subroutine swan_ref_grad_vel

  ! Call verbatim SwanDispParm for one 3-vertex stencil.
  subroutine swan_ref_disp_parm(nv, msc_in, vs_in, grav_in, depmin_in, dep2, spcsig, kwave_out, cgo_out) &
      bind(C, name='swan_ref_disp_parm')
    integer(c_int32_t), value :: nv, msc_in
    integer(c_int32_t), intent(in) :: vs_in(3)
    real(c_float), value :: grav_in, depmin_in
    real(c_float), intent(in) :: dep2(nv), spcsig(msc_in)
    real(c_float), intent(out) :: kwave_out(msc_in, 3), cgo_out(msc_in, 3)
    real :: mudl2(nv), dmw(msc_in, 3)

    call ensure_common_init(3.14159274, grav_in, depmin_in, 0, 6366197.5, 0.0)
    nverts = nv
    MSC = msc_in
    vs(1:3) = vs_in(1:3)
    mudl2 = 0.0
    dmw = 0.0
    call SwanDispParm(kwave_out, cgo_out, dmw, dep2, mudl2, spcsig)
  end subroutine swan_ref_disp_parm

  ! Call verbatim SwanPropvelX for one 3-vertex stencil.
  subroutine swan_ref_propvel_x(nv, mdc_in, msc_in, icur_in, vs_in, ux2, uy2, cgo_in, ecos, esin, &
                                cax_out, cay_out) bind(C, name='swan_ref_propvel_x')
    integer(c_int32_t), value :: nv, mdc_in, msc_in, icur_in
    integer(c_int32_t), intent(in) :: vs_in(3)
    real(c_float), intent(in) :: ux2(nv), uy2(nv), cgo_in(msc_in, 3), ecos(mdc_in), esin(mdc_in)
    real(c_float), intent(out) :: cax_out(mdc_in, msc_in, 3), cay_out(mdc_in, msc_in, 3)

    call ensure_common_init(3.14159274, 9.81, 0.05, 0, 6366197.5, 0.0)
    nverts = nv
    MDC = mdc_in
    MSC = msc_in
    ICUR = icur_in
    vs(1:3) = vs_in(1:3)
    call SwanPropvelX(cax_out, cay_out, ux2, uy2, cgo_in, ecos, esin)
  end subroutine swan_ref_propvel_x

  ! Call verbatim SwanSweepSel for one stencil.
  subroutine swan_ref_sweep_sel(mdc_in, msc_in, icur_in, fulcir_in, cax_in, cay_in, rdx_in, rdy_in, spcsig, &
                                idcmin_out, idcmax_out, anybin_out, iscmin_out, iscmax_out, &
                                iddlow_out, iddtop_out, idtot_out, isslow_out, isstop_out, istot_out) &
                                bind(C, name='swan_ref_sweep_sel')
    integer(c_int32_t), value :: mdc_in, msc_in, icur_in, fulcir_in
    real(c_float), intent(in) :: cax_in(mdc_in, msc_in, 3), cay_in(mdc_in, msc_in, 3)
    real(c_float), intent(in) :: rdx_in(2), rdy_in(2), spcsig(msc_in)
    integer(c_int32_t), intent(out) :: idcmin_out(msc_in), idcmax_out(msc_in)
    integer(c_int32_t), intent(out) :: anybin_out(mdc_in, msc_in)
    integer(c_int32_t), intent(out) :: iscmin_out(mdc_in), iscmax_out(mdc_in)
    integer(c_int32_t), intent(out) :: iddlow_out, iddtop_out, idtot_out, isslow_out, isstop_out, istot_out
    logical :: anybin_l(mdc_in, msc_in)
    integer :: id, is

    call ensure_common_init(3.14159274, 9.81, 0.05, 0, 6366197.5, 0.0)
    MDC = mdc_in
    MSC = msc_in
    ICUR = icur_in
    FULCIR = (fulcir_in /= 0)
    call SwanSweepSel(idcmin_out, idcmax_out, anybin_l, iscmin_out, iscmax_out, &
                      iddlow_out, iddtop_out, idtot_out, isslow_out, isstop_out, istot_out, &
                      cax_in, cay_in, rdx_in, rdy_in, spcsig)
    do is = 1, msc_in
      do id = 1, mdc_in
        if (anybin_l(id, is)) then
          anybin_out(id, is) = 1
        else
          anybin_out(id, is) = 0
        end if
      end do
    end do
  end subroutine swan_ref_sweep_sel

  ! Call verbatim SwanPropvelS on currently loaded gridobject for one stencil.
  subroutine swan_ref_propvel_s(nv, mdc_in, msc_in, irefr_in, itfre_in, dyndep_in, icur_in, kspher_in, &
                                vs_in, iddlow_in, iddtop_in, pi_in, grav_in, depmin_in, ddir_in, frintf_in, &
                                rearth_in, yoffs_in, rdtim_in, pnums_in, &
                                ux2, uy2, dep1, dep2, cax_in, cay_in, kwave_in, cgo_in, spcsig, &
                                ecos, esin, coscos, sincos, sinsin, rdx_in, rdy_in, &
                                dhdx, dhdy, dkdx, dkdy, duxdx, duxdy, duydx, duydy, &
                                cad_out, cas_out) bind(C, name='swan_ref_propvel_s')
    integer(c_int32_t), value :: nv, mdc_in, msc_in, irefr_in, itfre_in, dyndep_in, icur_in, kspher_in
    integer(c_int32_t), intent(in) :: vs_in(3)
    integer(c_int32_t), value :: iddlow_in, iddtop_in
    real(c_float), value :: pi_in, grav_in, depmin_in, ddir_in, frintf_in, rearth_in, yoffs_in
    real(c_double), value :: rdtim_in
    real(c_float), intent(in) :: pnums_in(36)
    real(c_float), intent(in) :: ux2(nv), uy2(nv), dep1(nv), dep2(nv)
    real(c_float), intent(in) :: cax_in(mdc_in, msc_in, 3), cay_in(mdc_in, msc_in, 3)
    real(c_float), intent(in) :: kwave_in(msc_in, 3), cgo_in(msc_in, 3), spcsig(msc_in)
    real(c_float), intent(in) :: ecos(mdc_in), esin(mdc_in), coscos(mdc_in), sincos(mdc_in), sinsin(mdc_in)
    real(c_float), intent(in) :: rdx_in(2), rdy_in(2), dhdx, dhdy, dkdx(msc_in), dkdy(msc_in)
    real(c_float), intent(in) :: duxdx, duxdy, duydx, duydy
    real(c_float), intent(out) :: cad_out(mdc_in, msc_in), cas_out(mdc_in, msc_in)

    call ensure_common_init(pi_in, grav_in, depmin_in, kspher_in, rearth_in, yoffs_in)
    nverts = nv
    MDC = mdc_in
    MSC = msc_in
    IREFR = irefr_in
    ITFRE = itfre_in
    DYNDEP = (dyndep_in /= 0)
    ICUR = icur_in
    DDIR = ddir_in
    FRINTF = frintf_in
    RDTIM = rdtim_in
    PNUMS(1:36) = pnums_in(1:36)
    vs(1:3) = vs_in(1:3)
    call SwanPropvelS(cad_out, cas_out, ux2, uy2, dep1, dep2, cax_in, cay_in, kwave_in, cgo_in, spcsig, &
                      iddlow_in, iddtop_in, ecos, esin, coscos, sincos, sinsin, rdx_in, rdy_in, &
                      dhdx, dhdy, dkdx, dkdy, duxdx, duxdy, duydx, duydy)
  end subroutine swan_ref_propvel_s

  ! Call verbatim SwanTranspAc (which calls SwanTranspX + STRSD + optional STRSSI) for one stencil.
  subroutine swan_ref_transp_ac(nv, mdc_in, msc_in, kspher_in, nstatc_in, itermx_in, irefr_in, itfre_in, &
                                dyndep_in, icur_in, fulcir_in, vs_in, coslat_in, &
                                ddir_in, rdtim_in, pnums_in, &
                                ac2_in, ac1_in, cgo_in, cax_in, cay_in, cad_in, cas_in, anybin_in, &
                                rdx_in, rdy_in, spcsig, spcdir, idcmin_in, idcmax_in, iscmin_in, iscmax_in, &
                                iddlow_in, iddtop_in, isslow_in, isstop_in, amat_out, rhs_out) &
                                bind(C, name='swan_ref_transp_ac')
    integer(c_int32_t), value :: nv, mdc_in, msc_in, kspher_in, nstatc_in, itermx_in
    integer(c_int32_t), value :: irefr_in, itfre_in, dyndep_in, icur_in, fulcir_in
    integer(c_int32_t), intent(in) :: vs_in(3)
    real(c_float), intent(in) :: coslat_in(3)
    real(c_float), value :: ddir_in
    real(c_double), value :: rdtim_in
    real(c_float), intent(in) :: pnums_in(36)
    real(c_float), intent(in) :: ac2_in(mdc_in, msc_in, nv), ac1_in(mdc_in, msc_in, nv)
    real(c_float), intent(in) :: cgo_in(msc_in, 3), cax_in(mdc_in, msc_in, 3), cay_in(mdc_in, msc_in, 3)
    real(c_float), intent(in) :: cad_in(mdc_in, msc_in), cas_in(mdc_in, msc_in)
    integer(c_int32_t), intent(in) :: anybin_in(mdc_in, msc_in)
    real(c_float), intent(in) :: rdx_in(2), rdy_in(2), spcsig(msc_in), spcdir(mdc_in, 6)
    integer(c_int32_t), intent(in) :: idcmin_in(msc_in), idcmax_in(msc_in), iscmin_in(mdc_in), iscmax_in(mdc_in)
    integer(c_int32_t), value :: iddlow_in, iddtop_in, isslow_in, isstop_in
    real(c_float), intent(out) :: amat_out(mdc_in, msc_in, 5), rhs_out(mdc_in, msc_in)
    logical :: anybin_l(mdc_in, msc_in), anyblk_l(mdc_in, msc_in)
    real :: obredf(mdc_in, msc_in, 2), leakcf(mdc_in, msc_in)
    real :: trac0(mdc_in, msc_in, 3), trac1(mdc_in, msc_in, 3)
    integer :: id, is

    call ensure_common_init(3.14159274, 9.81, 0.05, kspher_in, 6366197.5, 0.0)
    nverts = nv
    MCGRD = nv
    MDC = mdc_in
    MSC = msc_in
    NSTATC = nstatc_in
    ITERMX = itermx_in
    IREFR = irefr_in
    ITFRE = itfre_in
    DYNDEP = (dyndep_in /= 0)
    ICUR = icur_in
    FULCIR = (fulcir_in /= 0)
    DDIR = ddir_in
    RDTIM = rdtim_in
    PNUMS(1:36) = pnums_in(1:36)
    vs(1:3) = vs_in(1:3)
    KCGRD(1:3) = vs_in(1:3)
    COSLAT(1:3) = coslat_in(1:3)
    obredf = 1.0
    anyblk_l = .false.
    do is = 1, msc_in
      do id = 1, mdc_in
        anybin_l(id, is) = (anybin_in(id, is) /= 0)
      end do
    end do
    call SwanTranspAc(amat_out, rhs_out, leakcf, ac2_in, ac1_in, cgo_in, cax_in, cay_in, cad_in, cas_in, &
                      anybin_l, rdx_in, rdy_in, spcsig, spcdir, obredf, idcmin_in, idcmax_in, &
                      iscmin_in, iscmax_in, iddlow_in, iddtop_in, isslow_in, isstop_in, anyblk_l, &
                      trac0, trac1)
  end subroutine swan_ref_transp_ac

  ! Call verbatim SwanConvStopc on currently loaded gridobject (active flag set from active_in).
  subroutine swan_ref_conv_stopc(nv, mdc_in, msc_in, pi_in, frintf_in, ddir_in, pnums_in, &
                                 active_in, spcsig, ac2_in, &
                                 hscurr, hsprev, hsdifc, tmcurr, tmprev, tmdifc, delhs, deltm, accur_out) &
                                 bind(C, name='swan_ref_conv_stopc')
    integer(c_int32_t), value :: nv, mdc_in, msc_in
    real(c_float), value :: pi_in, frintf_in, ddir_in
    real(c_float), intent(in) :: pnums_in(36)
    integer(c_int32_t), intent(in) :: active_in(nv)
    real(c_float), intent(in) :: spcsig(msc_in), ac2_in(mdc_in, msc_in, nv)
    real(c_float), intent(inout) :: hscurr(nv), hsprev(nv), hsdifc(nv), tmcurr(nv), tmprev(nv), tmdifc(nv)
    real(c_float), intent(out) :: delhs(nv), deltm(nv), accur_out
    integer :: xytst(1), iv

    call ensure_common_init(pi_in, 9.81, 0.05, 0, 6366197.5, 0.0)
    nverts = nv
    MCGRD = nv
    MDC = mdc_in
    MSC = msc_in
    FRINTF = frintf_in
    DDIR = ddir_in
    PNUMS(1:36) = pnums_in(1:36)
    NPTST = 0
    xytst(1) = 1
    do iv = 1, nv
      gridobject%vert_grid(iv)%active = (active_in(iv) /= 0)
    end do
    call SwanConvStopc(accur_out, hscurr, hsprev, hsdifc, tmcurr, tmprev, tmdifc, delhs, deltm, xytst, spcsig, ac2_in)
  end subroutine swan_ref_conv_stopc

  ! Call verbatim SwanConvAccur on currently loaded gridobject.
  subroutine swan_ref_conv_accur(nv, mdc_in, msc_in, pi_in, frintf_in, ddir_in, pnums_in, &
                                 active_in, spcsig, ac2_in, &
                                 hscurr, tmcurr, delhs, deltm, accur_out) &
                                 bind(C, name='swan_ref_conv_accur')
    integer(c_int32_t), value :: nv, mdc_in, msc_in
    real(c_float), value :: pi_in, frintf_in, ddir_in
    real(c_float), intent(in) :: pnums_in(36)
    integer(c_int32_t), intent(in) :: active_in(nv)
    real(c_float), intent(in) :: spcsig(msc_in), ac2_in(mdc_in, msc_in, nv)
    real(c_float), intent(inout) :: hscurr(nv), tmcurr(nv)
    real(c_float), intent(out) :: delhs(nv), deltm(nv), accur_out
    integer :: xytst(1), iv

    call ensure_common_init(pi_in, 9.81, 0.05, 0, 6366197.5, 0.0)
    nverts = nv
    MCGRD = nv
    MDC = mdc_in
    MSC = msc_in
    FRINTF = frintf_in
    DDIR = ddir_in
    PNUMS(1:36) = pnums_in(1:36)
    NPTST = 0
    xytst(1) = 1
    do iv = 1, nv
      gridobject%vert_grid(iv)%active = (active_in(iv) /= 0)
    end do
    call SwanConvAccur(accur_out, hscurr, tmcurr, delhs, deltm, xytst, spcsig, ac2_in)
  end subroutine swan_ref_conv_accur

end module swg_unstruct_ref_driver
