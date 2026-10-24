module hvsr_precision
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer,  parameter :: dp    = kind(1.0d0)
  complex(dp), parameter :: CZERO = (0.0_dp, 0.0_dp)
  complex(dp), parameter :: CONE  = (1.0_dp, 0.0_dp)
  complex(dp), parameter :: CI    = (0.0_dp, 1.0_dp)
  real(dp),    parameter :: PI    = 4.0_dp * atan(1.0_dp)
contains
  pure real(dp) function body_midpoint_fraction(ik, nk) result(x)
    integer, intent(in) :: ik, nk
    x = (real(ik,dp) - 0.5_dp) / real(nk,dp)
  end function body_midpoint_fraction

  subroutine validate_body_parameters(nk, damp_psv, damp_sh)
    integer, intent(in) :: nk
    real(dp), intent(in) :: damp_psv, damp_sh
    if (nk < 10) error stop 'Body quadrature requires N >= 10.'
    if (.not. ieee_is_finite(damp_psv) .or. .not. ieee_is_finite(damp_sh)) &
      error stop 'Body damping must be finite.'
    if (damp_psv <= 0.0_dp .or. damp_sh <= 0.0_dp) &
      error stop 'Body damping must be positive; test the elastic limit by convergence.'
  end subroutine validate_body_parameters
end module hvsr_precision

module hvsr_types
  use hvsr_precision
  implicit none
  integer, parameter :: MAX_SCAN_POINTS = 20000

  type :: hvsr_model
    integer :: search_budget_r = 0, search_budget_l = 0
    integer  :: nly = 0, nf = 0, n_modecutoff = 0, n_modecutoff_love = 0, n_bw_k = 500
    integer :: xi_mode = 0 ! 0 classic, 1 shadow, 2 impedance (experimental)
    real(dp) :: ff1 = 0.0_dp, ff4 = 0.0_dp
    real(dp) :: tolmin = 1.0e-7_dp, tolmax = 1.0e-5_dp
    real(dp) :: smin_min = 1.0e-6_dp, smin_max = 1.0e-4_dp
    real(dp) :: dc1min = 0.0_dp, dc1max = 0.0_dp
    real(dp) :: dc2min = 0.0_dp, dc2max = 0.0_dp
    real(dp), allocatable :: z(:)       ! 0:nly  layer depths
    real(dp), allocatable :: rho(:)     ! 1:nly
    real(dp), allocatable :: vs(:)      ! 1:nly  elastic (real)
    real(dp), allocatable :: vp(:)      ! 1:nly  elastic (real)
    real(dp), allocatable :: mu(:)      ! 1:nly  = rho*vs^2
    real(dp), allocatable :: qs(:)      ! 1:nly  S-wave Q
    real(dp), allocatable :: qp(:)      ! 1:nly  P-wave Q
    complex(dp), allocatable :: vs_c(:) ! 1:nly  complex velocity (set per freq)
    complex(dp), allocatable :: vp_c(:) ! 1:nly  complex velocity (set per freq)

    ! Body-wave cache.  For a fixed damping ratio, kh/omega is a function of
    ! normalized k only.  The interface scattering blocks therefore do not
    ! depend on frequency; only the one-way propagation factors do.
    logical :: bw_cache_ready = .false.
    integer :: bw_cache_nk = 0
    real(dp) :: bw_cache_damp_psv = -1.0_dp
    real(dp) :: bw_cache_damp_sh  = -1.0_dp
    complex(dp), allocatable :: bw_kn(:)
    complex(dp), allocatable :: bw_cpn(:,:), bw_csn(:,:), bw_sh_csn(:,:)
    complex(dp), allocatable :: bw_rdu(:,:,:,:), bw_rud(:,:,:,:)
    complex(dp), allocatable :: bw_tdd(:,:,:,:), bw_tuu(:,:,:,:)
    real(dp), allocatable :: bw_min_det(:)
    complex(dp), allocatable :: bw_sh_rdul(:,:), bw_sh_ruul(:,:)
    complex(dp), allocatable :: bw_sh_tddl(:,:), bw_sh_tuul(:,:)
  end type hvsr_model

  ! Progress messages from the OpenMP work queues serialize all workers on a
  ! CRITICAL section and are not part of the numerical output.  Keep them
  ! available for interactive debugging, but leave them off for production
  ! runs and benchmarks.
  logical :: verbose_progress = .false.
  ! Optional first-stage frequency continuation experiment.  The existing
  ! global scan remains authoritative; previous-frequency roots only add local
  ! rescans and are unioned with the full result set.
  logical :: frequency_root_seed = .false.
  logical :: frequency_root_blocks = .false.
  logical :: frequency_root_fast = .false.
  integer :: frequency_root_block_size = 8
  ! Per-worker overflow evidence survives root sorting/deduplication.
  logical :: root_capacity_exhausted = .false.
  !$OMP THREADPRIVATE(root_capacity_exhausted)

  type :: hgrt_workspace
    complex(dp) :: kn = CZERO
    ! Rebuilt at every grtc_psv call, for this (model, c, w) only.
    ! Each OpenMP worker owns its workspace; no cross-point cache lookup.
    complex(dp), allocatable :: point_e(:,:,:), point_phase(:,:)
    complex(dp), allocatable :: cpn(:), csn(:)            ! 1:nly
    complex(dp), allocatable :: rdu(:,:,:), rud(:,:,:)    ! 2,2,nly
    complex(dp), allocatable :: tdd(:,:,:), tuu(:,:,:)    ! 2,2,nly
    complex(dp), allocatable :: grdu(:,:,:)               ! 2,2,nly  (grdu(:,:,nly)=0)
    complex(dp), allocatable :: grud(:,:,:)               ! 2,2,0:nly-1
    complex(dp), allocatable :: gtdd(:,:,:), gtuu(:,:,:)  ! 2,2,nly
  end type hgrt_workspace

  type :: hlove_workspace
    ! Rebuilt by grtc_sh for this exact point; body-wave k routines do not use it.
    complex(dp), allocatable :: point_phase(:)
    complex(dp), allocatable :: csnl(:)   ! 1:nly
    complex(dp), allocatable :: rdul(:), ruul(:), tddl(:), tuul(:)   ! 1:nly-1
    complex(dp), allocatable :: grdul(:)  ! 1:nly
    complex(dp), allocatable :: grudl(:)  ! 0:nly-1
    complex(dp), allocatable :: gtddl(:), gtuul(:)  ! 1:nly-1
  end type hlove_workspace

  type :: hsearch_state
    integer :: jj = 0, no_lvl = 0, nnnn = 0, nccc = 0
    real(dp), allocatable :: v(:), ccc(:), cray(:)
    integer,  allocatable :: indent(:)
  end type hsearch_state
end module hvsr_types

module grtm_scalar_reuse_state
  use hvsr_precision
  use iso_fortran_env, only:int64
  implicit none
  integer,parameter::reuse_capacity=128
  integer(int64),save::reuse_keys(reuse_capacity)=0,reuse_omega=0
  complex(dp),allocatable,save::reuse_values(:,:)
  logical,allocatable,save::reuse_valid(:,:)
  logical,save::reuse_active=.false.,reuse_enabled=.false.,reuse_diagnostic=.false.
  integer,save::reuse_nly=0,reuse_used=0,reuse_next=1
  integer(int64),save::reuse_requests=0,reuse_hits=0,reuse_misses=0,reuse_fills=0,reuse_extra_values=0
  integer(int64),save::reuse_grtc_count=0
  !$omp threadprivate(reuse_keys,reuse_omega,reuse_values,reuse_valid,reuse_active,reuse_enabled, &
  !$omp& reuse_diagnostic,reuse_nly,reuse_used,reuse_next,reuse_requests,reuse_hits,reuse_misses, &
  !$omp& reuse_fills,reuse_extra_values,reuse_grtc_count)
contains
  subroutine scalar_reuse_begin(nly,omega)
    integer,intent(in)::nly
    real(dp),intent(in)::omega
    character(len=16)::option
    integer::n,stat
    if(reuse_active)error stop 'Nested scalar reuse task'
    reuse_active=.false.
    n=max(1,nly-1)
    if(allocated(reuse_values))then
      if(size(reuse_values,1)/=n)deallocate(reuse_values,reuse_valid)
    end if
    if(.not.allocated(reuse_values))then
      allocate(reuse_values(n,reuse_capacity),reuse_valid(n,reuse_capacity),stat=stat)
      if(stat/=0)error stop 'Scalar reuse allocation failed'
    end if
    reuse_valid=.false.;reuse_keys=0;reuse_used=0;reuse_next=1
    reuse_nly=nly;reuse_omega=transfer(omega,0_int64)
    reuse_requests=0;reuse_hits=0;reuse_misses=0;reuse_fills=0;reuse_extra_values=0;reuse_grtc_count=0
    option='';call get_environment_variable('GRTM_SCALAR_REUSE',option)
    reuse_enabled=trim(option)/='off'
    option='';call get_environment_variable('GRTM_SCALAR_REUSE_DIAGNOSTIC',option)
    reuse_diagnostic=trim(option)=='1'
    reuse_active=.true.
  end subroutine
  subroutine scalar_reuse_end(frequency)
    real(dp),intent(in)::frequency
    if(.not.reuse_active)error stop 'Scalar reuse task imbalance'
    if(reuse_diagnostic)then
      !$omp critical(grtm_scalar_reuse_log)
      write(*,*)'GRTM_SCALAR_REUSE R frequency,enabled,requests,hits,misses,fills,extra_values,grtc_diagnostic:', &
        frequency,reuse_enabled,reuse_requests,reuse_hits,reuse_misses,reuse_fills,reuse_extra_values,reuse_grtc_count
      !$omp end critical(grtm_scalar_reuse_log)
    end if
    reuse_active=.false.;reuse_enabled=.false.
  end subroutine
end module grtm_scalar_reuse_state


module hvsr_io
  use hvsr_precision
  use hvsr_types
  implicit none
contains
  subroutine build_frequency_grid(fmin, fmax, nf, spacing, freqs)
    real(dp), intent(in) :: fmin, fmax
    integer,  intent(in) :: nf
    character(len=*), intent(in) :: spacing
    real(dp), intent(out) :: freqs(nf)
    real(dp), allocatable :: a(:)
    real(dp) :: logf1, logf4
    integer :: i

    if (nf <= 0) return
    if (nf == 1) then
      freqs(1) = fmin
      return
    end if

    if (trim(spacing) == 'linear') then
      do i = 1, nf
        freqs(i) = fmin + real(i-1,dp) * (fmax-fmin) / real(nf-1,dp)
      end do
    else
      if (fmin <= 0.0_dp .or. fmax <= 0.0_dp) then
        write(*,'(A)') 'Error: log frequency spacing requires fmin>0 and fmax>0'
        stop 1
      end if
      allocate(a(nf))
      logf1 = log10(fmin)
      logf4 = log10(fmax)
      do i = 1, nf
        a(i) = logf1 + real(i-1,dp) * (logf4-logf1) / real(nf-1,dp)
      end do
      freqs = 10.0_dp ** a
      deallocate(a)
    end if
  end subroutine build_frequency_grid
  subroutine read_hvsr_model(path, model)
    character(len=*), intent(in) :: path
    type(hvsr_model), intent(out) :: model
    integer :: uid, i, j, ntok
    character(len=512) :: line

    uid = 12
    open(unit=uid, file=trim(path), status='old', action='read')
    read(uid,'(A)') line          ! "File name: ..."
    read(uid,'(A)') line          ! "(1). Calculation parameters:"
    read(uid,*) model%ff1
    read(uid,*) model%ff4
    read(uid,*) model%nf
    read(uid,'(A)') line          ! "(2). Parameters..."
    read(uid,'(A)') line          ! "(2-1). threshold..."
    read(uid,*) model%tolmin
    read(uid,*) model%tolmax
    read(uid,*) model%smin_min
    read(uid,*) model%smin_max
    read(uid,'(A)') line          ! "(2-2). initial searching steps:"
    read(uid,*) model%dc1min
    read(uid,*) model%dc1max
    read(uid,*) model%dc2min
    read(uid,*) model%dc2max
    read(uid,'(A)') line          ! "(3). nmodecutoff"
    read(uid,'(A)') line          ! nmodecutoff value(s): "10" or "10 12"
    call count_tokens(line, ntok)
    if (ntok >= 2) then
      read(line,*) model%n_modecutoff, model%n_modecutoff_love
    else
      read(line,*) model%n_modecutoff
      model%n_modecutoff_love = model%n_modecutoff
    end if
    read(uid,'(A)') line          ! outname (ignored)
    read(uid,'(A)') line          ! "file name: media.dat" header
    read(uid,'(A)') line          ! "total number of layers..." header
    read(uid,*) model%nly

    allocate(model%z(0:model%nly), model%rho(model%nly))
    allocate(model%vs(model%nly),  model%vp(model%nly), model%mu(model%nly))
    allocate(model%qs(model%nly),  model%qp(model%nly))
    allocate(model%vs_c(model%nly), model%vp_c(model%nly))

    model%qs = 500.0_dp
    model%qp = 500.0_dp
    model%z  = 0.0_dp

    read(uid,'(A)') line  ! "layer info" header

    ! Peek at first layer line to detect column count
    read(uid,'(A)') line
    call count_tokens(line, ntok)
    if (ntok >= 7) then
      read(line,*) j, model%z(0), model%rho(1), model%vs(1), model%vp(1), &
                      model%qp(1), model%qs(1)
    else
      read(line,*) j, model%z(0), model%rho(1), model%vs(1), model%vp(1)
    end if
    do i = 2, model%nly
      if (ntok >= 7) then
        read(uid,*) j, model%z(j-1), model%rho(j), model%vs(j), model%vp(j), &
                       model%qp(j), model%qs(j)
      else
        read(uid,*) j, model%z(j-1), model%rho(j), model%vs(j), model%vp(j)
      end if
    end do
    close(uid)

    model%z(model%nly) = model%z(model%nly-1)
    do i = 1, model%nly
      model%mu(i) = model%rho(i) * model%vs(i) * model%vs(i)
    end do
  end subroutine read_hvsr_model

  subroutine count_tokens(line, n)
    character(len=*), intent(in) :: line
    integer, intent(out) :: n
    integer :: i, in_token
    n = 0; in_token = 0
    do i = 1, len_trim(line)
      if (line(i:i) /= ' ' .and. line(i:i) /= char(9)) then
        if (in_token == 0) then
          n = n + 1
          in_token = 1
        end if
      else
        in_token = 0
      end if
    end do
  end subroutine count_tokens

  subroutine write_hvsr_output(path, freqs, hvsr_sw, hvsr_bw, hvsr_total, img11_pihalf, img33, &
                               im_g1_r_pihalf, im_g2_l_pihalf, im_g3_r, imhpsv, imhsh, imvv)
    character(len=*), intent(in) :: path
    real(dp), intent(in) :: freqs(:), hvsr_sw(:), hvsr_bw(:), hvsr_total(:)
    real(dp), intent(in) :: img11_pihalf(:), img33(:)
    real(dp), intent(in) :: im_g1_r_pihalf(:), im_g2_l_pihalf(:), im_g3_r(:)
    real(dp), intent(in) :: imhpsv(:), imhsh(:), imvv(:)
    integer :: uid, i
    character(len=512) :: output_row
    open(newunit=uid, file=trim(path), status='replace', action='write')
    write(uid,'(A)') '# f[Hz]  HVSR_SW  HVSR_BW  HVSR_total  ImG11_pihalf  ImG33  ImG1R_pihalf  ImG2L_pihalf  ImG3R  ImHPSV  ImHSH  ImVV'
    do i = 1, size(freqs)
      write(output_row,'(F12.4,2X,F10.6,2X,F10.6,2X,F10.6,8(2X,ES16.8))') &
        freqs(i), hvsr_sw(i), hvsr_bw(i), hvsr_total(i), img11_pihalf(i), img33(i), &
        im_g1_r_pihalf(i), im_g2_l_pihalf(i), im_g3_r(i), imhpsv(i), imhsh(i), imvv(i)
      if(index(output_row,'*')>0)then
        write(output_row,'(F12.4,11(2X,ES24.16E3))') &
          freqs(i),hvsr_sw(i),hvsr_bw(i),hvsr_total(i),img11_pihalf(i),img33(i), &
          im_g1_r_pihalf(i),im_g2_l_pihalf(i),im_g3_r(i),imhpsv(i),imhsh(i),imvv(i)
      end if
      write(uid,'(A)')trim(output_row)
    end do
    close(uid)
  end subroutine write_hvsr_output

  subroutine set_elastic_complex_velocities(model)
    type(hvsr_model), intent(inout) :: model
    integer :: j
    model%bw_cache_ready = .false.
    do j = 1, model%nly
      model%vs_c(j) = cmplx(model%vs(j), 0.0_dp, dp)
      model%vp_c(j) = cmplx(model%vp(j), 0.0_dp, dp)
    end do
  end subroutine set_elastic_complex_velocities

  subroutine apply_q_correction(model, omega)
    type(hvsr_model), intent(inout) :: model
    real(dp),         intent(in)    :: omega
    complex(dp) :: cs, cp
    integer :: j
    real(dp) :: omega_ref
    model%bw_cache_ready = .false.
    omega_ref = 2.0_dp * PI
    do j = 1, model%nly
      cs = cmplx(1.0_dp + log(omega/omega_ref) / (PI * model%qs(j)), &
                 1.0_dp / (2.0_dp * model%qs(j)), dp)
      cp = cmplx(1.0_dp + log(omega/omega_ref) / (PI * model%qp(j)), &
                 1.0_dp / (2.0_dp * model%qp(j)), dp)
      model%vs_c(j) = model%vs(j) * cs
      model%vp_c(j) = model%vp(j) * cp
    end do
  end subroutine apply_q_correction

  subroutine write_dispersion_curves(path, freqs, velocities, valid)
    character(len=*), intent(in) :: path
    real(dp), intent(in) :: freqs(:), velocities(:,:)
    logical, intent(in) :: valid(:,:)
    integer :: u, i, j
    open(newunit=u, file=trim(path), status='replace', action='write')
    write(u, '(A)') '# freq_hz  phase_vel_km_s  mode'
    do i = 1, size(freqs)
      do j = 1, size(velocities, 2)
        if (valid(i,j)) write(u, '(F12.6,1X,F12.6,1X,I6)') freqs(i), velocities(i,j), j
      end do
    end do
    close(u)
  end subroutine write_dispersion_curves

  subroutine write_surface_mode_components(path, freqs, rv, rvalid, rh, rvert, rratio_real, rratio_imag, &
                                           lv, lvalid, lh)
    ! Per-mode surface-wave Green-function contributions.  Keeping phase
    ! velocity and weight together makes cross-code modal-set matching
    ! independent of either program's mode labels.
    character(len=*), intent(in) :: path
    real(dp), intent(in) :: freqs(:), rv(:,:), rh(:,:), rvert(:,:), rratio_real(:,:), rratio_imag(:,:)
    real(dp), intent(in) :: lv(:,:), lh(:,:)
    logical, intent(in) :: rvalid(:,:), lvalid(:,:)
    integer :: u, i, j
    open(newunit=u, file=trim(path), status='replace', action='write')
    write(u, '(A)') '# wave mode freq_hz phase_vel_km_s ImG11_pihalf ImG33 ReUxUz ImUxUz'
    do i = 1, size(freqs)
      do j = 1, size(rv, 2)
        if (rvalid(i,j)) write(u, '(A1,1X,I6,1X,F12.6,5(1X,ES16.8))') &
          'R', j, freqs(i), rv(i,j), rh(i,j), rvert(i,j), rratio_real(i,j), rratio_imag(i,j)
      end do
      do j = 1, size(lv, 2)
        if (lvalid(i,j)) write(u, '(A1,1X,I6,1X,F12.6,5(1X,ES16.8))') &
          'L', j, freqs(i), lv(i,j), lh(i,j), 0.0_dp, 0.0_dp, 0.0_dp
      end do
    end do
    close(u)
  end subroutine write_surface_mode_components
end module hvsr_io

module hvsr_math
  use hvsr_precision
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
contains
  pure function det2(a) result(d)
    complex(dp), intent(in) :: a(2,2)
    complex(dp) :: d
    d = a(1,1) * a(2,2) - a(1,2) * a(2,1)
  end function det2

  subroutine mtxmtp_2(a, b, c)
    complex(dp), intent(in) :: a(2,2), b(2,2)
    complex(dp), intent(out) :: c(2,2)
    c = matmul(a, b)
  end subroutine mtxmtp_2

  subroutine mtxmtp_3(a, b, c)
    complex(dp), intent(in) :: a(3,3), b(3,3)
    complex(dp), intent(out) :: c(3,3)
    c = matmul(a, b)
  end subroutine mtxmtp_3

  subroutine mtxmtp_4(a, b, c)
    complex(dp), intent(in) :: a(4,4), b(4,4)
    complex(dp), intent(out) :: c(4,4)
    c = matmul(a, b)
  end subroutine mtxmtp_4

  subroutine mtxinv_2(a)
    complex(dp), intent(inout) :: a(2,2)
    complex(dp) :: d, t(2,2)
    real(dp), parameter :: eps = 1.0e-8_dp
    t = a
    d = det2(t)
    if (abs(d) < eps) d = cmplx(eps, 0.0_dp, kind=dp)
    a(1,1) =  t(2,2) / d
    a(2,2) =  t(1,1) / d
    a(1,2) = -t(1,2) / d
    a(2,1) = -t(2,1) / d
  end subroutine mtxinv_2

  subroutine mtxinv_3(a)
    complex(dp), intent(inout) :: a(3,3)
    complex(dp) :: temp(3,3), d
    real(dp), parameter :: eps = 1.0e-8_dp

    temp(1,1)=a(2,2)*a(3,3)-a(2,3)*a(3,2)
    temp(2,1)=a(2,3)*a(3,1)-a(2,1)*a(3,3)
    temp(3,1)=a(2,1)*a(3,2)-a(2,2)*a(3,1)

    d=a(1,1)*temp(1,1)+a(1,2)*temp(2,1)+a(1,3)*temp(3,1)
    if (abs(d) < eps) d = cmplx(eps, 0.0_dp, kind=dp)

    temp(1,2)=a(1,3)*a(3,2)-a(1,2)*a(3,3)
    temp(1,3)=a(1,2)*a(2,3)-a(1,3)*a(2,2)
    temp(2,2)=a(1,1)*a(3,3)-a(1,3)*a(3,1)
    temp(2,3)=a(1,3)*a(2,1)-a(1,1)*a(2,3)
    temp(3,2)=a(1,2)*a(3,1)-a(1,1)*a(3,2)
    temp(3,3)=a(1,1)*a(2,2)-a(1,2)*a(2,1)

    a = temp / d
  end subroutine mtxinv_3

  subroutine mtxinv_4(a0, raw_det)
    complex(dp), intent(inout) :: a0(4,4)
    complex(dp), intent(out), optional :: raw_det
    complex(dp) :: a(4,4), y(4,4), d
    complex(dp) :: a12a23, a12a24, a13a24, a11a23, a11a24, a11a22
    complex(dp) :: a33a44, a32a44, a32a43, a31a44, a31a43, a31a42
    real(dp), parameter :: eps = 1.0e-8_dp

    a = a0
    a12a23 = a(1,2)*a(2,3)-a(1,3)*a(2,2)
    a12a24 = a(1,2)*a(2,4)-a(1,4)*a(2,2)
    a13a24 = a(1,3)*a(2,4)-a(1,4)*a(2,3)
    a11a23 = a(1,1)*a(2,3)-a(1,3)*a(2,1)
    a11a24 = a(1,1)*a(2,4)-a(1,4)*a(2,1)
    a11a22 = a(1,1)*a(2,2)-a(1,2)*a(2,1)
    a33a44 = a(3,3)*a(4,4)-a(3,4)*a(4,3)
    a32a44 = a(3,2)*a(4,4)-a(3,4)*a(4,2)
    a32a43 = a(3,2)*a(4,3)-a(3,3)*a(4,2)
    a31a44 = a(3,1)*a(4,4)-a(3,4)*a(4,1)
    a31a43 = a(3,1)*a(4,3)-a(3,3)*a(4,1)
    a31a42 = a(3,1)*a(4,2)-a(3,2)*a(4,1)

    y(1,1) = a(2,2)*a33a44-a(2,3)*a32a44+a(2,4)*a32a43
    y(2,1) =-a(2,1)*a33a44+a(2,3)*a31a44-a(2,4)*a31a43
    y(3,1) = a(2,1)*a32a44-a(2,2)*a31a44+a(2,4)*a31a42
    y(4,1) =-a(2,1)*a32a43+a(2,2)*a31a43-a(2,3)*a31a42

    y(1,2) =-a(1,2)*a33a44+a(1,3)*a32a44-a(1,4)*a32a43
    y(2,2) = a(1,1)*a33a44-a(1,3)*a31a44+a(1,4)*a31a43
    y(3,2) =-a(1,1)*a32a44+a(1,2)*a31a44-a(1,4)*a31a42
    y(4,2) = a(1,1)*a32a43-a(1,2)*a31a43+a(1,3)*a31a42

    y(1,3) = a(4,4)*a12a23-a(4,3)*a12a24+a(4,2)*a13a24
    y(2,3) =-a(4,4)*a11a23+a(4,3)*a11a24-a(4,1)*a13a24
    y(3,3) = a(4,4)*a11a22-a(4,2)*a11a24+a(4,1)*a12a24
    y(4,3) =-a(4,3)*a11a22+a(4,2)*a11a23-a(4,1)*a12a23

    y(1,4) =-a(3,4)*a12a23+a(3,3)*a12a24-a(3,2)*a13a24
    y(2,4) = a(3,4)*a11a23-a(3,3)*a11a24+a(3,1)*a13a24
    y(3,4) =-a(3,4)*a11a22+a(3,2)*a11a24-a(3,1)*a12a24
    y(4,4) = a(3,3)*a11a22-a(3,2)*a11a23+a(3,1)*a12a23

    d = a(1,1)*y(1,1)+a(1,2)*y(2,1)+a(1,3)*y(3,1)+a(1,4)*y(4,1)
    if (present(raw_det)) raw_det = d
    if (abs(d) < eps) d = cmplx(eps, 0.0_dp, kind=dp)
    a0 = y / d
  end subroutine mtxinv_4

  subroutine sort_real(a, n)
    real(dp), intent(inout) :: a(:)
    integer, intent(in) :: n
    integer :: i, j, k, width, left, middle, right
    real(dp) :: tmp
    real(dp), allocatable :: work(:)
    if (n <= 1) return

    ! Preserve the legacy ordering even for NaNs (which act as swap barriers).
    if (.not. all(ieee_is_finite(a(1:n)))) then
      do j = 2, n
        do i = n, j, -1
          if (a(i) < a(i-1)) then
            tmp = a(i)
            a(i) = a(i-1)
            a(i-1) = tmp
          end if
        end do
      end do
      return
    end if

    ! Small root lists need no allocation; strict comparison preserves ties,
    ! including the order of positive and negative zero.
    if (n <= 32) then
      do i = 2, n
        tmp = a(i)
        j = i - 1
        do while (j >= 1)
          if (.not. (tmp < a(j))) exit
          a(j+1) = a(j)
          j = j - 1
        end do
        a(j+1) = tmp
      end do
      return
    end if

    ! Candidate grids can contain thousands of points. Stable merge sorting
    ! avoids the quadratic full passes of the previous adjacent-swap sort.
    allocate(work(n))
    width = 1
    do while (width < n)
      do left = 1, n-width, 2*width
        middle = left + width - 1
        right = min(left + 2*width - 1, n)
        if (a(middle) <= a(middle+1)) cycle
        i = left
        j = middle + 1
        do k = left, right
          if (i > middle) then
            work(k) = a(j)
            j = j + 1
          else if (j > right) then
            work(k) = a(i)
            i = i + 1
          else if (a(j) < a(i)) then
            work(k) = a(j)
            j = j + 1
          else
            work(k) = a(i)
            i = i + 1
          end if
        end do
        a(left:right) = work(left:right)
      end do
      width = 2*width
    end do
  end subroutine sort_real

  elemental logical function finite_real(x) result(ok)
    real(dp), intent(in) :: x
    ok = ieee_is_finite(x)
  end function finite_real
end module hvsr_math

module hvsr_kernel
  use hvsr_precision
  use hvsr_types
  use hvsr_math
  implicit none
contains
  subroutine alloc_hgrt(model, ws)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(out) :: ws
    allocate(ws%cpn(model%nly), ws%csn(model%nly))
    allocate(ws%point_e(4,4,model%nly), ws%point_phase(2,model%nly))
    allocate(ws%rdu(2,2,model%nly), ws%rud(2,2,model%nly), ws%tdd(2,2,model%nly), ws%tuu(2,2,model%nly))
    allocate(ws%grdu(2,2,model%nly), ws%gtdd(2,2,model%nly), ws%gtuu(2,2,model%nly))
    allocate(ws%grud(2,2,0:model%nly-1))
    ws%cpn = CZERO
    ws%csn = CZERO
    ws%rdu = CZERO
    ws%rud = CZERO
    ws%tdd = CZERO
    ws%tuu = CZERO
    ws%grdu = CZERO
    ws%grud = CZERO
    ws%gtdd = CZERO
    ws%gtuu = CZERO
  end subroutine alloc_hgrt

  subroutine alloc_hlove(model, wsl)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(out) :: wsl
    allocate(wsl%csnl(model%nly), wsl%point_phase(model%nly))
    allocate(wsl%rdul(model%nly-1), wsl%ruul(model%nly-1))
    allocate(wsl%tddl(model%nly-1), wsl%tuul(model%nly-1))
    allocate(wsl%grdul(model%nly))
    allocate(wsl%grudl(0:model%nly-1))
    allocate(wsl%gtddl(model%nly-1), wsl%gtuul(model%nly-1))
    wsl%csnl  = CZERO
    wsl%rdul  = CZERO;  wsl%ruul  = CZERO
    wsl%tddl  = CZERO;  wsl%tuul  = CZERO
    wsl%grdul = CZERO;  wsl%grudl = CZERO
    wsl%gtddl = CZERO;  wsl%gtuul = CZERO
  end subroutine alloc_hlove

  subroutine mtxe(model, ws, kn, n, w, e)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(in) :: ws
    complex(dp), intent(in) :: kn, w
    integer, intent(in) :: n
    complex(dp), intent(out) :: e(4,4)
    complex(dp) :: ap, ass, am, cp, cs0, c

    ap = cmplx(model%vp(n), 0.0_dp, kind=dp)
    ass = cmplx(model%vs(n), 0.0_dp, kind=dp)
    am = cmplx(model%mu(n), 0.0_dp, kind=dp)
    cp = ws%cpn(n)
    cs0 = ws%csn(n)
    c = kn * kn + cs0 * cs0

    e(1,1) = ap * kn
    e(1,2) = ass * cs0
    e(1,3) = e(1,1)
    e(1,4) = e(1,2)
    e(2,1) = ap * cp
    e(2,2) = ass * kn
    e(2,3) = -e(2,1)
    e(2,4) = -e(2,2)
    e(3,1) = -2.0_dp * w * ap * am * kn * cp
    e(3,2) = -w * ass * am * c
    e(3,3) = -e(3,1)
    e(3,4) = -e(3,2)
    e(4,1) = -w * ap * am * c
    e(4,2) = -2.0_dp * w * ass * am * kn * cs0
    e(4,3) = e(4,1)
    e(4,4) = e(4,2)
  end subroutine mtxe

  subroutine compute_vertical_slowness(model, ws, kn)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    complex(dp), intent(in) :: kn
    integer :: lay
    complex(dp) :: kp, ks
    real(dp), parameter :: epsi = 0.0_dp

    ws%kn = kn
    do lay = 1, model%nly
      kp = cmplx(1.0_dp / model%vp(lay), 0.0_dp, kind=dp)
      ws%cpn(lay) = sqrt(kn * kn - kp * kp + CI * epsi)
      if (real(ws%cpn(lay), kind=dp) < 0.0_dp) ws%cpn(lay) = -ws%cpn(lay)
      if (model%vs(lay) == 0.0_dp) then
        ws%csn(lay) = CZERO
      else
        ks = cmplx(1.0_dp / model%vs(lay), 0.0_dp, kind=dp)
        ws%csn(lay) = sqrt(kn * kn - ks * ks + CI * epsi)
        if (real(ws%csn(lay), kind=dp) < 0.0_dp) ws%csn(lay) = -ws%csn(lay)
      end if
    end do
  end subroutine compute_vertical_slowness

  subroutine getrt_fluid(model, ws, lay, w)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp), intent(in) :: w
    real(dp) :: hd, hu
    complex(dp) :: exd, exu, cu, cd

    hd = model%z(lay) - model%z(lay-1)
    exd = exp(-w * ws%cpn(lay) * hd)
    hu = model%z(lay+1) - model%z(lay)
    if (lay == model%nly - 1) then
      exu = CZERO
    else
      exu = exp(-w * ws%cpn(lay+1) * hu)
    end if
    cu = model%rho(lay) * w / ws%cpn(lay)
    cd = model%rho(lay+1) * w / ws%cpn(lay+1)
    ws%rdu(1,1,lay) = (cu - cd) / (cu + cd) * exd
    ws%rud(1,1,lay) = (cd - cu) / (cu + cd) * exu
    ws%tuu(1,1,lay) = 2.0_dp * cd / (cu + cd) * exu
    ws%tdd(1,1,lay) = 2.0_dp * cu / (cu + cd) * exd
  end subroutine getrt_fluid

  subroutine getrt_interface(model, ws, lay, w)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp), intent(in) :: w
    real(dp) :: hu, hd
    complex(dp) :: exd, exu(2), eu(2,2), ed(4,4), a3(3,3), b3(3,3), a3b3(3,3)
    integer :: i, j

    hd = model%z(lay) - model%z(lay-1)
    exd = exp(-w * ws%cpn(lay) * hd)
    hu = model%z(lay+1) - model%z(lay)
    exu(1) = exp(-w * ws%cpn(lay+1) * hu)
    exu(2) = exp(-w * ws%csn(lay+1) * hu)

    eu(1,1) = CONE
    eu(1,2) = CONE
    eu(2,1) = model%rho(lay) * w / ws%cpn(lay)
    eu(2,2) = -eu(2,1)

    call mtxe(model, ws, ws%kn, lay+1, w, ed)

    do i = 1, 3
      do j = 1, 2
        a3(i,j) = ed(i+1,j)
      end do
    end do
    a3(1,3) = -eu(1,2)
    a3(2,3) = CZERO
    a3(3,3) = -eu(2,2)

    do i = 1, 3
      do j = 2, 3
        b3(i,j) = -ed(i+1,j+1)
      end do
    end do
    b3(1,1) = eu(1,1)
    b3(2,1) = CZERO
    b3(3,1) = eu(2,1)

    call mtxinv_3(a3)
    call mtxmtp_3(a3, b3, a3b3)

    ws%rdu(1,1,lay) = a3b3(3,1) * exd
    do i = 1, 2
      do j = 1, 2
        ws%rud(i,j,lay) = a3b3(i,j+1) * exu(j)
      end do
    end do
    do i = 1, 2
      ws%tuu(1,i,lay) = a3b3(3,i+1) * exu(i)
      ws%tdd(i,1,lay) = a3b3(i,1) * exd
    end do
  end subroutine getrt_interface

  subroutine getrt_solid(model, ws, lay, w)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp), intent(in) :: w
    real(dp) :: hu, hd
    complex(dp) :: exd(2), exu(2), eu(4,4), ed(4,4)

    hu = model%z(lay) - model%z(lay-1)
    exd(1) = exp(-w * ws%cpn(lay) * hu)
    exd(2) = exp(-w * ws%csn(lay) * hu)
    hd = model%z(lay+1) - model%z(lay)
    if (lay == model%nly - 1) then
      exu = CZERO
    else
      exu(1) = exp(-w * ws%cpn(lay+1) * hd)
      exu(2) = exp(-w * ws%csn(lay+1) * hd)
    end if

    call mtxe(model, ws, ws%kn, lay, w, eu)
    call mtxe(model, ws, ws%kn, lay+1, w, ed)

    call getrt_solid_prepared(eu, ed, exd, exu, ws%tdd(:,:,lay), ws%rud(:,:,lay), ws%rdu(:,:,lay), ws%tuu(:,:,lay))
  end subroutine getrt_solid

  subroutine getrt_solid_prepared(eu, ed, exd, exu, tdd, rud, rdu, tuu)
    complex(dp), intent(in) :: eu(4,4), ed(4,4), exd(2), exu(2)
    complex(dp), intent(out) :: tdd(2,2), rud(2,2), rdu(2,2), tuu(2,2)
    complex(dp) :: a4(4,4), b4(4,4), a4b4(4,4)
    integer :: i, j

    do j = 1, 2
      do i = 1, 2
        a4(i,j)     = ed(i,j)
        a4(i+2,j)   = ed(i+2,j)
        a4(i,j+2)   = -eu(i,j+2)
        a4(i+2,j+2) = -eu(i+2,j+2)
        b4(i,j)     = eu(i,j)
        b4(i+2,j)   = eu(i+2,j)
        b4(i,j+2)   = -ed(i,j+2)
        b4(i+2,j+2) = -ed(i+2,j+2)
      end do
    end do

    call mtxinv_4(a4)
    call mtxmtp_4(a4, b4, a4b4)

    do j = 1, 2
      do i = 1, 2
        tdd(i,j) = a4b4(i,j) * exd(j)
        rud(i,j) = a4b4(i,j+2) * exu(j)
        rdu(i,j) = a4b4(i+2,j) * exd(j)
        tuu(i,j) = a4b4(i+2,j+2) * exu(j)
      end do
    end do
  end subroutine getrt_solid_prepared

  subroutine grtd_solid(ws, lay)
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp) :: a22(2,2), b22(2,2)
    integer :: i, j

    do j = 1, 2
      do i = 1, 2
        a22(i,j) = ws%tuu(i,1,lay) * ws%grdu(1,j,lay+1) + ws%tuu(i,2,lay) * ws%grdu(2,j,lay+1)
        b22(i,j) = -ws%rud(i,1,lay) * ws%grdu(1,j,lay+1) - ws%rud(i,2,lay) * ws%grdu(2,j,lay+1)
      end do
      b22(j,j) = CONE + b22(j,j)
    end do

    call mtxinv_2(b22)
    do j = 1, 2
      do i = 1, 2
        ws%gtdd(i,j,lay) = b22(i,1) * ws%tdd(1,j,lay) + b22(i,2) * ws%tdd(2,j,lay)
      end do
    end do
    do j = 1, 2
      do i = 1, 2
        ws%grdu(i,j,lay) = ws%rdu(i,j,lay) + a22(i,1) * ws%gtdd(1,j,lay) + a22(i,2) * ws%gtdd(2,j,lay)
      end do
    end do
  end subroutine grtd_solid

  subroutine grtd_interface(ws, lay)
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp) :: b22(2,2), a12(2)
    integer :: i, j

    do j = 1, 2
      do i = 1, 2
        b22(i,j) = -ws%rud(i,1,lay) * ws%grdu(1,j,lay+1) - ws%rud(i,2,lay) * ws%grdu(2,j,lay+1)
      end do
      b22(j,j) = CONE + b22(j,j)
    end do
    do i = 1, 2
      a12(i) = ws%tuu(1,1,lay) * ws%grdu(1,i,lay+1) + ws%tuu(1,2,lay) * ws%grdu(2,i,lay+1)
    end do
    call mtxinv_2(b22)
    do i = 1, 2
      ws%gtdd(i,1,lay) = b22(i,1) * ws%tdd(1,1,lay) + b22(i,2) * ws%tdd(2,1,lay)
    end do
    ws%grdu(1,1,lay) = ws%rdu(1,1,lay) + a12(1) * ws%gtdd(1,1,lay) + a12(2) * ws%gtdd(2,1,lay)
  end subroutine grtd_interface

  subroutine grtd_fluid(ws, lay)
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp) :: a, b
    b = CONE - ws%rud(1,1,lay) * ws%grdu(1,1,lay+1)
    a = ws%tuu(1,1,lay) * ws%grdu(1,1,lay+1)
    ws%gtdd(1,1,lay) = ws%tdd(1,1,lay) / b
    ws%grdu(1,1,lay) = ws%rdu(1,1,lay) + a * ws%gtdd(1,1,lay)
  end subroutine grtd_fluid

  subroutine grtu_fluid(ws, lay)
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp) :: a, b
    a = CONE - ws%rdu(1,1,lay) * ws%grud(1,1,lay-1)
    b = ws%tdd(1,1,lay) * ws%grud(1,1,lay-1)
    ws%gtuu(1,1,lay) = ws%tuu(1,1,lay) / a
    ws%grud(1,1,lay) = ws%rud(1,1,lay) + b * ws%gtuu(1,1,lay)
  end subroutine grtu_fluid

  subroutine grtu_interface(ws, lay)
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp) :: b, a21(2)
    integer :: i, j
    b = CONE - ws%rdu(1,1,lay) * ws%grud(1,1,lay-1)
    do i = 1, 2
      a21(i) = ws%tdd(i,1,lay) * ws%grud(1,1,lay-1)
    end do
    do i = 1, 2
      ws%gtuu(1,i,lay) = ws%tuu(1,i,lay) / b
    end do
    do i = 1, 2
      do j = 1, 2
        ws%grud(i,j,lay) = ws%rud(i,j,lay) + a21(i) * ws%gtuu(1,j,lay)
      end do
    end do
  end subroutine grtu_interface

  subroutine grtu_solid(ws, lay)
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: lay
    complex(dp) :: b22(2,2), a22(2,2)
    integer :: i, j

    do j = 1, 2
      do i = 1, 2
        b22(i,j) = -ws%rdu(i,1,lay) * ws%grud(1,j,lay-1) - ws%rdu(i,2,lay) * ws%grud(2,j,lay-1)
        a22(i,j) =  ws%tdd(i,1,lay) * ws%grud(1,j,lay-1) + ws%tdd(i,2,lay) * ws%grud(2,j,lay-1)
      end do
      b22(j,j) = CONE + b22(j,j)
    end do

    call mtxinv_2(b22)
    do j = 1, 2
      do i = 1, 2
        ws%gtuu(i,j,lay) = b22(i,1) * ws%tuu(1,j,lay) + b22(i,2) * ws%tuu(2,j,lay)
      end do
    end do
    do j = 1, 2
      do i = 1, 2
        ws%grud(i,j,lay) = ws%rud(i,j,lay) + a22(i,1) * ws%gtuu(1,j,lay) + a22(i,2) * ws%gtuu(2,j,lay)
      end do
    end do
  end subroutine grtu_solid

  subroutine prepare_psv_point(model, ws, w)
    ! Adjacent interfaces use the same layer matrix and one-way phase.
    ! Keep the original operation order in each expression for exact reuse.
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    complex(dp), intent(in) :: w
    complex(dp) :: e(4,4)
    real(dp) :: h
    integer :: lay

    do lay = 1, model%nly
      call mtxe(model, ws, ws%kn, lay, w, e)
      ws%point_e(:,:,lay) = e
      h = model%z(lay) - model%z(lay-1)
      ws%point_phase(1,lay) = exp(-w * ws%cpn(lay) * h)
      ws%point_phase(2,lay) = exp(-w * ws%csn(lay) * h)
    end do
  end subroutine prepare_psv_point

  subroutine grtc_psv(model, ws, c, w)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    real(dp), intent(in) :: c
    complex(dp), intent(in) :: w
    complex(dp) :: e(4,4), sube21(2,2), sube22(2,2), psub(2,2), exu(2)
    integer :: lay, i, j

    call compute_vertical_slowness(model, ws, cmplx(1.0_dp / c, 0.0_dp, kind=dp))
    call prepare_psv_point(model, ws, w)
    ws%rdu = CZERO
    ws%rud = CZERO
    ws%tdd = CZERO
    ws%tuu = CZERO
    ws%grdu = CZERO
    ws%grud = CZERO
    ws%gtdd = CZERO
    ws%gtuu = CZERO

    do lay = 1, model%nly - 1
      if (model%vs(lay) /= 0.0_dp) then
        exu = ws%point_phase(:,lay+1)
        if (lay == model%nly - 1) exu = CZERO
        call getrt_solid_prepared(ws%point_e(:,:,lay), ws%point_e(:,:,lay+1), ws%point_phase(:,lay), exu, &
                                 ws%tdd(:,:,lay), ws%rud(:,:,lay), ws%rdu(:,:,lay), ws%tuu(:,:,lay))
      else if (model%vs(lay+1) /= 0.0_dp) then
        call getrt_interface(model, ws, lay, w)
      else
        call getrt_fluid(model, ws, lay, w)
      end if
    end do

    ws%grdu(:,:,model%nly) = CZERO
    do lay = model%nly - 1, 1, -1
      if (model%vs(lay) /= 0.0_dp) then
        call grtd_solid(ws, lay)
      else if (model%vs(lay+1) /= 0.0_dp) then
        call grtd_interface(ws, lay)
      else
        call grtd_fluid(ws, lay)
      end if
      ! Diagnostic: catch NaN in grdu
      if (.not. (finite_real(real(ws%grdu(1,1,lay),dp)) .and. finite_real(aimag(ws%grdu(1,1,lay))))) then
        write(*,'(A,I3,A,F8.4)') 'NaN in grdu at lay=',lay,' c=',real(ws%kn,dp)**(-1)
      end if
    end do

    if (model%vs(1) /= 0.0_dp) then
      e = ws%point_e(:,:,1)
      sube21(1,1)=e(3,1); sube21(1,2)=e(3,2)
      sube21(2,1)=e(4,1); sube21(2,2)=e(4,2)
      sube22(1,1)=e(3,3); sube22(1,2)=e(3,4)
      sube22(2,1)=e(4,3); sube22(2,2)=e(4,4)
      call mtxinv_2(sube21)
      call mtxmtp_2(sube21, sube22, psub)
      if (model%z(0) == 0.0_dp) then
        exu = ws%point_phase(:,1)
      else
        ! Preserve the existing absolute-depth free-surface convention.
        exu(1) = exp(-w * ws%cpn(1) * model%z(1))
        exu(2) = exp(-w * ws%csn(1) * model%z(1))
      end if
      ws%grud(1,1,0) = -psub(1,1) * exu(1)
      ws%grud(1,2,0) = -psub(1,2) * exu(2)
      ws%grud(2,1,0) = -psub(2,1) * exu(1)
      ws%grud(2,2,0) = -psub(2,2) * exu(2)
    else
      ws%grud(1,1,0) = exp(-w * ws%cpn(1) * (model%z(1) - model%z(0)))
      ws%grud(1,2,0) = CZERO
      ws%grud(2,1,0) = CZERO
      ws%grud(2,2,0) = CZERO
    end if

    do lay = 1, model%nly - 2
      if (model%vs(lay) /= 0.0_dp) then
        call grtu_solid(ws, lay)
      else if (model%vs(lay+1) /= 0.0_dp) then
        call grtu_interface(ws, lay)
      else
        call grtu_fluid(ws, lay)
      end if
    end do
  end subroutine grtc_psv

  subroutine mtxe_c(kn, vp_c, vs_c, mu, cpn, csn, w, e)
    complex(dp), intent(in)  :: kn, vp_c, vs_c, cpn, csn, w
    real(dp),    intent(in)  :: mu
    complex(dp), intent(out) :: e(4,4)
    complex(dp) :: c
    c = kn*kn + csn*csn
    e(1,1) = vp_c*kn;             e(1,2) = vs_c*csn
    e(1,3) = e(1,1);              e(1,4) = e(1,2)
    e(2,1) = vp_c*cpn;            e(2,2) = vs_c*kn
    e(2,3) = -e(2,1);             e(2,4) = -e(2,2)
    e(3,1) = -2.0_dp*w*vp_c*mu*kn*cpn
    e(3,2) = -w*vs_c*mu*c
    e(3,3) = -e(3,1);             e(3,4) = -e(3,2)
    e(4,1) = -w*vp_c*mu*c
    e(4,2) = -2.0_dp*w*vs_c*mu*kn*csn
    e(4,3) = e(4,1);              e(4,4) = e(4,2)
  end subroutine mtxe_c

  subroutine getrt_solid_c(model, ws, lay, w)
    type(hvsr_model),     intent(in)    :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer,              intent(in)    :: lay
    complex(dp),          intent(in)    :: w
    real(dp)    :: hu, hd
    complex(dp) :: exd(2), exu(2), eu(4,4), ed(4,4), a4(4,4), b4(4,4), a4b4(4,4)
    integer :: i, j

    hu  = model%z(lay)   - model%z(lay-1)
    hd  = model%z(lay+1) - model%z(lay)
    exd(1) = exp(-w*ws%cpn(lay)*hu);  exd(2) = exp(-w*ws%csn(lay)*hu)
    if (lay == model%nly-1) then
      exu = CZERO
    else
      exu(1) = exp(-w*ws%cpn(lay+1)*hd); exu(2) = exp(-w*ws%csn(lay+1)*hd)
    end if

    call mtxe_c(ws%kn, model%vp_c(lay),   model%vs_c(lay),   model%mu(lay),   &
                ws%cpn(lay),   ws%csn(lay),   w, eu)
    call mtxe_c(ws%kn, model%vp_c(lay+1), model%vs_c(lay+1), model%mu(lay+1), &
                ws%cpn(lay+1), ws%csn(lay+1), w, ed)

    do j = 1,2; do i = 1,2
      a4(i,j)     = ed(i,j);    a4(i+2,j)   = ed(i+2,j)
      a4(i,j+2)   = -eu(i,j+2); a4(i+2,j+2) = -eu(i+2,j+2)
      b4(i,j)     = eu(i,j);    b4(i+2,j)   = eu(i+2,j)
      b4(i,j+2)   = -ed(i,j+2); b4(i+2,j+2) = -ed(i+2,j+2)
    end do; end do

    call mtxinv_4(a4)
    call mtxmtp_4(a4, b4, a4b4)
    do j=1,2; do i=1,2
      ws%tdd(i,j,lay) = a4b4(i,j)   * exd(j)
      ws%rud(i,j,lay) = a4b4(i,j+2) * exu(j)
      ws%rdu(i,j,lay) = a4b4(i+2,j) * exd(j)
      ws%tuu(i,j,lay) = a4b4(i+2,j+2) * exu(j)
    end do; end do
  end subroutine getrt_solid_c

  subroutine free_surface_grud0(model, ws, w)
    type(hvsr_model),     intent(in)    :: model
    type(hgrt_workspace), intent(inout) :: ws
    complex(dp),          intent(in)    :: w
    complex(dp) :: e(4,4), sube21(2,2), sube22(2,2), psub(2,2), exu(2)
    call mtxe(model, ws, ws%kn, 1, w, e)
    sube21(1,1)=e(3,1); sube21(1,2)=e(3,2)
    sube21(2,1)=e(4,1); sube21(2,2)=e(4,2)
    sube22(1,1)=e(3,3); sube22(1,2)=e(3,4)
    sube22(2,1)=e(4,3); sube22(2,2)=e(4,4)
    call mtxinv_2(sube21)
    call mtxmtp_2(sube21, sube22, psub)
    exu(1) = exp(-w*ws%cpn(1)*model%z(1))
    exu(2) = exp(-w*ws%csn(1)*model%z(1))
    ws%grud(1,1,0) = -psub(1,1)*exu(1); ws%grud(1,2,0) = -psub(1,2)*exu(2)
    ws%grud(2,1,0) = -psub(2,1)*exu(1); ws%grud(2,2,0) = -psub(2,2)*exu(2)
  end subroutine free_surface_grud0

  subroutine free_surface_grud0_c(model, ws, w)
    type(hvsr_model),     intent(in)    :: model
    type(hgrt_workspace), intent(inout) :: ws
    complex(dp),          intent(in)    :: w
    complex(dp) :: e(4,4), sube21(2,2), sube22(2,2), psub(2,2), exu(2)
    call mtxe_c(ws%kn, model%vp_c(1), model%vs_c(1), model%mu(1), &
                ws%cpn(1), ws%csn(1), w, e)
    sube21(1,1)=e(3,1); sube21(1,2)=e(3,2)
    sube21(2,1)=e(4,1); sube21(2,2)=e(4,2)
    sube22(1,1)=e(3,3); sube22(1,2)=e(3,4)
    sube22(2,1)=e(4,3); sube22(2,2)=e(4,4)
    call mtxinv_2(sube21)
    call mtxmtp_2(sube21, sube22, psub)
    exu(1) = exp(-w*ws%cpn(1)*model%z(1))
    exu(2) = exp(-w*ws%csn(1)*model%z(1))
    ws%grud(1,1,0) = -psub(1,1)*exu(1); ws%grud(1,2,0) = -psub(1,2)*exu(2)
    ws%grud(2,1,0) = -psub(2,1)*exu(1); ws%grud(2,2,0) = -psub(2,2)*exu(2)
  end subroutine free_surface_grud0_c

  subroutine grtc_psv_k(model, ws, kh, w)
    type(hvsr_model),     intent(in)    :: model
    type(hgrt_workspace), intent(inout) :: ws
    complex(dp),          intent(in)    :: kh
    complex(dp),          intent(in)    :: w
    complex(dp) :: kn, ks, kp
    integer :: lay
    real(dp), parameter :: epsi = 1.0e-10_dp

    kn = kh / w
    ws%kn = kn

    do lay = 1, model%nly
      kp = 1.0_dp / model%vp_c(lay)
      ks = 1.0_dp / model%vs_c(lay)
      ws%cpn(lay) = sqrt(kn*kn - kp*kp + CI*epsi)
      if (real(ws%cpn(lay),dp) < 0.0_dp) ws%cpn(lay) = -ws%cpn(lay)
      ws%csn(lay) = sqrt(kn*kn - ks*ks + CI*epsi)
      if (real(ws%csn(lay),dp) < 0.0_dp) ws%csn(lay) = -ws%csn(lay)
    end do

    ws%rdu = CZERO; ws%rud = CZERO; ws%tdd = CZERO; ws%tuu = CZERO
    ws%grdu = CZERO; ws%grud = CZERO; ws%gtdd = CZERO; ws%gtuu = CZERO

    do lay = 1, model%nly - 1
      call getrt_solid_c(model, ws, lay, w)
    end do

    ws%grdu(:,:,model%nly) = CZERO
    do lay = model%nly - 1, 1, -1
      call grtd_solid(ws, lay)
    end do

    call free_surface_grud0_c(model, ws, w)

    do lay = 1, model%nly - 2
      call grtu_solid(ws, lay)
    end do
  end subroutine grtc_psv_k

  subroutine grtc_sh(model, wsl, c, w)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    real(dp), intent(in) :: c
    complex(dp), intent(in) :: w
    real(dp), parameter :: epsi = 0.0_dp
    complex(dp) :: kn, ks, Zj, Zjp1, denom, exd, exu, tem1, tem2
    real(dp) :: hd, hu
    integer :: j

    kn = cmplx(1.0_dp / c, 0.0_dp, kind=dp)

    do j = 1, model%nly
      if (model%vs(j) == 0.0_dp) then
        wsl%csnl(j) = CZERO
      else
        ks = cmplx(1.0_dp / model%vs(j), 0.0_dp, kind=dp)
        wsl%csnl(j) = sqrt(kn*kn - ks*ks + CI*epsi)
        if (real(wsl%csnl(j), kind=dp) < 0.0_dp) wsl%csnl(j) = -wsl%csnl(j)
      end if
    end do

    ! Each layer phase is used in both directions and interface closures.
    ! Keep the original complex expression and its evaluation order.
    do j = 1, model%nly
      hd = model%z(j) - model%z(j-1)
      wsl%point_phase(j) = exp(-w * wsl%csnl(j) * cmplx(hd, 0.0_dp, kind=dp))
    end do

    do j = 1, model%nly - 1
      Zj   = cmplx(model%mu(j),   0.0_dp, kind=dp) * wsl%csnl(j)
      Zjp1 = cmplx(model%mu(j+1), 0.0_dp, kind=dp) * wsl%csnl(j+1)
      denom = Zj + Zjp1
      if (abs(denom) < 1.0e-30_dp) denom = cmplx(1.0e-30_dp, 0.0_dp, kind=dp)
      wsl%rdul(j) = (Zj - Zjp1) / denom
      wsl%ruul(j) = -wsl%rdul(j)
      wsl%tddl(j) = 2.0_dp * Zj   / denom
      wsl%tuul(j) = 2.0_dp * Zjp1 / denom
    end do

    wsl%grdul(model%nly) = CZERO
    do j = model%nly - 1, 1, -1
      hd  = model%z(j+1) - model%z(j)
      exd = wsl%point_phase(j+1)
      tem1 = wsl%ruul(j) * exd
      tem2 = wsl%grdul(j+1) * exd
      wsl%gtddl(j) = wsl%tddl(j) / (CONE - tem1 * tem2)
      wsl%grdul(j) = wsl%rdul(j) + wsl%tuul(j) * exd * tem2 * wsl%gtddl(j)
    end do

    wsl%grudl(0) = CONE
    do j = 1, model%nly - 1
      hu  = model%z(j) - model%z(j-1)
      exu = wsl%point_phase(j)
      tem1 = wsl%grudl(j-1) * exu
      tem2 = wsl%rdul(j) * exu
      wsl%gtuul(j) = wsl%tuul(j) / (CONE - tem1 * tem2)
      wsl%grudl(j) = wsl%ruul(j) + wsl%tddl(j) * exu * tem1 * wsl%gtuul(j)
    end do
  end subroutine grtc_sh

  subroutine grtc_sh_k(model, wsl, kh, omega)
    type(hvsr_model),     intent(in)    :: model
    type(hlove_workspace),intent(inout) :: wsl
    complex(dp),          intent(in)    :: kh
    complex(dp),          intent(in)    :: omega
    complex(dp) :: kn, ks, Zj, Zjp1, denom, exd, exu, tem1, tem2
    real(dp) :: hd, hu
    integer :: j
    real(dp), parameter :: epsi = 1.0e-10_dp

    kn = kh / omega

    do j = 1, model%nly
      if (model%vs(j) == 0.0_dp) then
        wsl%csnl(j) = CZERO
      else
        ks = 1.0_dp / model%vs_c(j)
        wsl%csnl(j) = sqrt(kn*kn - ks*ks + CI*epsi)
        if (real(wsl%csnl(j),dp) < 0.0_dp) wsl%csnl(j) = -wsl%csnl(j)
      end if
    end do

    do j = 1, model%nly-1
      Zj   = model%mu(j)   * wsl%csnl(j)
      Zjp1 = model%mu(j+1) * wsl%csnl(j+1)
      denom = Zj + Zjp1
      if (abs(denom) < 1.0e-30_dp) denom = cmplx(1.0e-30_dp,0.0_dp,dp)
      wsl%rdul(j) = (Zj - Zjp1) / denom
      wsl%ruul(j) = -wsl%rdul(j)
      wsl%tddl(j) = 2.0_dp * Zj   / denom
      wsl%tuul(j) = 2.0_dp * Zjp1 / denom
    end do

    wsl%grdul(model%nly) = CZERO
    do j = model%nly-1, 1, -1
      hd  = model%z(j+1) - model%z(j)
      exd = exp(-omega * wsl%csnl(j+1) * hd)
      tem1 = wsl%ruul(j) * exd
      tem2 = wsl%grdul(j+1) * exd
      wsl%gtddl(j) = wsl%tddl(j) / (CONE - tem1*tem2)
      wsl%grdul(j) = wsl%rdul(j) + wsl%tuul(j)*exd*tem2*wsl%gtddl(j)
    end do

    wsl%grudl(0) = CONE
    do j = 1, model%nly-1
      hu  = model%z(j) - model%z(j-1)
      exu = exp(-omega * wsl%csnl(j) * hu)
      tem1 = wsl%grudl(j-1) * exu
      tem2 = wsl%rdul(j) * exu
      wsl%gtuul(j) = wsl%tuul(j) / (CONE - tem1*tem2)
      wsl%grudl(j) = wsl%ruul(j) + wsl%tddl(j)*exu*tem1*wsl%gtuul(j)
    end do
  end subroutine grtc_sh_k

  subroutine prepare_bodywave_cache(model, n_k, damp_psv, damp_sh)
    ! For k = omega*x/Vs_hs and fixed damping, kh/omega depends only on x.
    ! Cache vertical slownesses and unpropagated interface blocks once per run.
    type(hvsr_model), intent(inout) :: model
    integer, intent(in) :: n_k
    real(dp), intent(in) :: damp_psv, damp_sh
    integer :: nk1, ik, lay, i, j
    real(dp) :: x, cmin
    complex(dp) :: wpsv, wsh, kn, kn_sh, kp, ks, z1, z2, denom
    complex(dp) :: eu(4,4), ed(4,4), a4(4,4), b4(4,4), a4b4(4,4)
    complex(dp) :: raw_det
    real(dp), parameter :: epsi = 1.0e-10_dp

    ! Rebuild explicitly, even if damping and grid size are unchanged: callers
    ! may have edited layer properties since the last build. No lazy writes
    ! are permitted once frequency workers are running.
    model%bw_cache_ready = .false.
    call validate_body_parameters(n_k, damp_psv, damp_sh)
    if (model%nly < 1) error stop 'Body quadrature requires a halfspace.'
    if (any(model%vs <= 0.0_dp)) return
    cmin = model%vs(model%nly)
    if (cmin <= 0.0_dp) return
    if (allocated(model%bw_kn)) deallocate(model%bw_kn)
    if (allocated(model%bw_cpn)) deallocate(model%bw_cpn)
    if (allocated(model%bw_csn)) deallocate(model%bw_csn)
    if (allocated(model%bw_sh_csn)) deallocate(model%bw_sh_csn)
    if (allocated(model%bw_rdu)) deallocate(model%bw_rdu)
    if (allocated(model%bw_rud)) deallocate(model%bw_rud)
    if (allocated(model%bw_tdd)) deallocate(model%bw_tdd)
    if (allocated(model%bw_tuu)) deallocate(model%bw_tuu)
    if (allocated(model%bw_min_det)) deallocate(model%bw_min_det)
    if (allocated(model%bw_sh_rdul)) deallocate(model%bw_sh_rdul)
    if (allocated(model%bw_sh_ruul)) deallocate(model%bw_sh_ruul)
    if (allocated(model%bw_sh_tddl)) deallocate(model%bw_sh_tddl)
    if (allocated(model%bw_sh_tuul)) deallocate(model%bw_sh_tuul)

    nk1 = n_k
    allocate(model%bw_kn(nk1), model%bw_cpn(model%nly,nk1), model%bw_csn(model%nly,nk1), &
             model%bw_sh_csn(model%nly,nk1))
    allocate(model%bw_rdu(2,2,model%nly,nk1), model%bw_rud(2,2,model%nly,nk1), &
             model%bw_tdd(2,2,model%nly,nk1), model%bw_tuu(2,2,model%nly,nk1), &
             model%bw_min_det(nk1))
    allocate(model%bw_sh_rdul(model%nly-1,nk1), model%bw_sh_ruul(model%nly-1,nk1), &
             model%bw_sh_tddl(model%nly-1,nk1), model%bw_sh_tuul(model%nly-1,nk1))

    wpsv = cmplx(1.0_dp, -damp_psv, dp)
    wsh = cmplx(1.0_dp, -damp_sh, dp)
    model%bw_min_det = huge(1.0_dp)
    do ik = 1, nk1
      x = body_midpoint_fraction(ik, n_k)
      kn = cmplx(x/cmin, 0.0_dp, dp) / wpsv
      model%bw_kn(ik) = kn
      do lay = 1, model%nly
        kp = 1.0_dp / model%vp_c(lay)
        ks = 1.0_dp / model%vs_c(lay)
        model%bw_cpn(lay,ik) = sqrt(kn*kn - kp*kp + CI*epsi)
        model%bw_csn(lay,ik) = sqrt(kn*kn - ks*ks + CI*epsi)
        if (real(model%bw_cpn(lay,ik),dp) < 0.0_dp) model%bw_cpn(lay,ik) = -model%bw_cpn(lay,ik)
        if (real(model%bw_csn(lay,ik),dp) < 0.0_dp) model%bw_csn(lay,ik) = -model%bw_csn(lay,ik)
      end do
      do lay = 1, model%nly-1
        call mtxe_c(kn, model%vp_c(lay), model%vs_c(lay), model%mu(lay), &
                    model%bw_cpn(lay,ik), model%bw_csn(lay,ik), wpsv, eu)
        call mtxe_c(kn, model%vp_c(lay+1), model%vs_c(lay+1), model%mu(lay+1), &
                    model%bw_cpn(lay+1,ik), model%bw_csn(lay+1,ik), wpsv, ed)
        do j = 1, 2
          do i = 1, 2
            a4(i,j) = ed(i,j);       a4(i+2,j) = ed(i+2,j)
            a4(i,j+2) = -eu(i,j+2); a4(i+2,j+2) = -eu(i+2,j+2)
            b4(i,j) = eu(i,j);       b4(i+2,j) = eu(i+2,j)
            b4(i,j+2) = -ed(i,j+2); b4(i+2,j+2) = -ed(i+2,j+2)
          end do
        end do
        call mtxinv_4(a4, raw_det)
        model%bw_min_det(ik) = min(model%bw_min_det(ik), abs(raw_det))
        call mtxmtp_4(a4, b4, a4b4)
        do j = 1, 2
          do i = 1, 2
            model%bw_tdd(i,j,lay,ik) = a4b4(i,j)
            model%bw_rud(i,j,lay,ik) = a4b4(i,j+2)
            model%bw_rdu(i,j,lay,ik) = a4b4(i+2,j)
            model%bw_tuu(i,j,lay,ik) = a4b4(i+2,j+2)
          end do
        end do
      end do
      kn_sh = cmplx(x/cmin, 0.0_dp, dp) / wsh
      do lay = 1, model%nly
        ks = 1.0_dp / model%vs_c(lay)
        model%bw_sh_csn(lay,ik) = sqrt(kn_sh*kn_sh - ks*ks + CI*epsi)
        if (real(model%bw_sh_csn(lay,ik),dp) < 0.0_dp) model%bw_sh_csn(lay,ik) = -model%bw_sh_csn(lay,ik)
      end do
      do lay = 1, model%nly-1
        z1 = model%mu(lay) * model%bw_sh_csn(lay,ik)
        z2 = model%mu(lay+1) * model%bw_sh_csn(lay+1,ik)
        denom = z1 + z2
        if (abs(denom) < 1.0e-30_dp) denom = cmplx(1.0e-30_dp, 0.0_dp, dp)
        model%bw_sh_rdul(lay,ik) = (z1-z2) / denom
        model%bw_sh_ruul(lay,ik) = -model%bw_sh_rdul(lay,ik)
        model%bw_sh_tddl(lay,ik) = 2.0_dp * z1 / denom
        model%bw_sh_tuul(lay,ik) = 2.0_dp * z2 / denom
      end do
    end do
    model%bw_cache_nk = n_k
    model%bw_cache_damp_psv = damp_psv
    model%bw_cache_damp_sh = damp_sh
    model%bw_cache_ready = .true.
  end subroutine prepare_bodywave_cache

  subroutine grtc_psv_k_cached(model, ws, ik, w)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: ik
    complex(dp), intent(in) :: w
    integer :: lay, i, j
    real(dp) :: h
    complex(dp) :: exd(2), exu(2)

    ws%kn = model%bw_kn(ik)
    ws%cpn = model%bw_cpn(:,ik)
    ws%csn = model%bw_csn(:,ik)
    ws%grdu(:,:,model%nly) = CZERO
    exu = CZERO
    ! Surface compliance only consumes the reflection from below. The
    ! free-surface/upward recursion and gtuu/grud arrays are not needed here.
    ! Walk upward, reusing the adjacent layer's two propagation factors.
    do lay = model%nly-1, 1, -1
      h = model%z(lay) - model%z(lay-1)
      exd(1) = exp(-w * ws%cpn(lay) * h)
      exd(2) = exp(-w * ws%csn(lay) * h)
      do j = 1, 2
        do i = 1, 2
          ws%tdd(i,j,lay) = model%bw_tdd(i,j,lay,ik) * exd(j)
          ws%rdu(i,j,lay) = model%bw_rdu(i,j,lay,ik) * exd(j)
          ws%rud(i,j,lay) = model%bw_rud(i,j,lay,ik) * exu(j)
          ws%tuu(i,j,lay) = model%bw_tuu(i,j,lay,ik) * exu(j)
        end do
      end do
      call grtd_solid(ws, lay)
      exu = exd
    end do
  end subroutine grtc_psv_k_cached

  subroutine grtc_sh_k_cached(model, wsl, ik, omega)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    integer, intent(in) :: ik
    complex(dp), intent(in) :: omega
    integer :: j
    real(dp) :: hd
    complex(dp) :: exd, tem1, tem2

    wsl%csnl = model%bw_sh_csn(:,ik)
    wsl%rdul = model%bw_sh_rdul(:,ik); wsl%ruul = model%bw_sh_ruul(:,ik)
    wsl%tddl = model%bw_sh_tddl(:,ik); wsl%tuul = model%bw_sh_tuul(:,ik)
    wsl%grdul(model%nly) = CZERO
    do j = model%nly-1, 1, -1
      hd = model%z(j+1) - model%z(j)
      exd = exp(-omega * wsl%csnl(j+1) * hd)
      tem1 = wsl%ruul(j) * exd
      tem2 = wsl%grdul(j+1) * exd
      wsl%gtddl(j) = wsl%tddl(j) / (CONE - tem1*tem2)
      wsl%grdul(j) = wsl%rdul(j) + wsl%tuul(j)*exd*tem2*wsl%gtddl(j)
    end do
    ! The upward SH recursion is likewise unused by the surface basis.
  end subroutine grtc_sh_k_cached

  subroutine garcia_body_basis(model, ws, wsl, kh, omega_psv, omega_sh, ypsv, ysh, cache_ik)
    type(hvsr_model),      intent(in)    :: model
    type(hgrt_workspace),  intent(inout) :: ws
    type(hlove_workspace), intent(inout) :: wsl
    complex(dp),           intent(in)    :: kh
    complex(dp),           intent(in)    :: omega_psv, omega_sh
    complex(dp),           intent(out)   :: ypsv(4,2), ysh(2)
    integer, intent(in), optional :: cache_ik
    complex(dp) :: e(4,4), exd(2), r_sh, z_sh
    integer :: j
    logical :: cached_psv

    cached_psv = .false.
    if (present(cache_ik) .and. model%bw_cache_ready) then
      ! mtxinv_4 clamps |det| below 1e-8. Two traction rows scale with
      ! frequency, so det(actual) = omega_real**2 * det(cached). Near that
      ! clamp, retain the original arithmetic instead of changing the model.
      cached_psv = model%bw_min_det(cache_ik) > 1.0e-7_dp
      if (real(omega_psv,dp) > 0.0_dp) then
        cached_psv = cached_psv .and. &
          model%bw_min_det(cache_ik) > 1.0e-7_dp / max(real(omega_psv,dp)**2, tiny(1.0_dp))
      else
        cached_psv = .false.
      end if
    end if
    if (cached_psv) then
      call grtc_psv_k_cached(model, ws, cache_ik, omega_psv)
    else
      call grtc_psv_k(model, ws, kh, omega_psv)
    end if
    exd(1) = exp(-omega_psv * ws%cpn(1) * (model%z(1) - model%z(0)))
    exd(2) = exp(-omega_psv * ws%csn(1) * (model%z(1) - model%z(0)))
    call mtxe_c(ws%kn, model%vp_c(1), model%vs_c(1), model%mu(1), &
                ws%cpn(1), ws%csn(1), omega_psv, e)

    ypsv = CZERO
    do j = 1, 2
      ypsv(:,j) = e(:,j) + e(:,3) * exd(1) * ws%grdu(1,j,1) &
                         + e(:,4) * exd(2) * ws%grdu(2,j,1)
    end do

    if (present(cache_ik) .and. model%bw_cache_ready) then
      call grtc_sh_k_cached(model, wsl, cache_ik, omega_sh)
    else
      call grtc_sh_k(model, wsl, kh, omega_sh)
    end if
    r_sh = exp(-2.0_dp * omega_sh * wsl%csnl(1) * (model%z(1) - model%z(0))) * wsl%grdul(1)
    z_sh = model%mu(1) * omega_sh * wsl%csnl(1)
    ysh(1) = CONE + r_sh
    ysh(2) = z_sh * (r_sh - CONE)
  end subroutine garcia_body_basis

  subroutine secfun_r(model, ws, c, omega, dsp_f, ok)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    real(dp), intent(in) :: c, omega
    complex(dp), intent(out) :: dsp_f
    logical, intent(out) :: ok
    complex(dp) :: w, eu(4,4), e21(2,2), e22(2,2), exd(2), temp1(2,2), temp2(2,2), temp3(2,2), a(2,2)

    ok = .false.
    dsp_f = CZERO
    if (c <= 0.0_dp) return
    w = cmplx(omega, 0.0_dp, kind=dp)
    call grtc_psv(model, ws, c, w)
    exd = ws%point_phase(:,1)

    eu = ws%point_e(:,:,1)
    e21(1,1)=eu(3,1); e21(1,2)=eu(3,2)
    e21(2,1)=eu(4,1); e21(2,2)=eu(4,2)
    e22(1,1)=eu(3,3); e22(1,2)=eu(3,4)
    e22(2,1)=eu(4,3); e22(2,2)=eu(4,4)

    temp1 = CZERO
    temp1(1,1) = exd(1)
    temp1(2,2) = exd(2)
    call mtxmtp_2(e22, temp1, temp2)
    call mtxmtp_2(temp2, ws%grdu(:,:,1), temp3)
    a = e21 + temp3
    dsp_f = det2(a)
    ok = finite_real(real(dsp_f,dp)) .and. finite_real(aimag(dsp_f))
  end subroutine secfun_r

  subroutine secfun_nr(model, ws, n, c, omega, dsp_f, ok)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: n
    real(dp), intent(in) :: c, omega
    complex(dp), intent(out) :: dsp_f
    logical, intent(out) :: ok
    complex(dp) :: w, gud(2,2), gdu(2,2), butr(2,2)

    if (n == 0) then
      call secfun_r(model, ws, c, omega, dsp_f, ok)
      return
    end if

    ok = .false.
    dsp_f = CZERO
    if (c <= 0.0_dp .or. n < 1 .or. n >= model%nly) return

    w = cmplx(omega, 0.0_dp, kind=dp)
    call grtc_psv(model, ws, c, w)

    if (model%vs(n) /= 0.0_dp) then
      gud = ws%grud(:,:,n-1)
      gdu = ws%grdu(:,:,n)
      call mtxmtp_2(gud, gdu, butr)
      butr = -butr
      butr(1,1) = CONE + butr(1,1)
      butr(2,2) = CONE + butr(2,2)
      dsp_f = det2(butr)
    else
      dsp_f = CONE - ws%grud(1,1,n-1) * ws%grdu(1,1,n)
    end if
    ok = finite_real(real(dsp_f,dp)) .and. finite_real(aimag(dsp_f))
  end subroutine secfun_nr

  subroutine secfun_nr_ws(model, ws, n, dsp_f, ok)
    ! Like secfun_nr but skips grtc_psv; workspace must already be populated for this c.
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: n
    complex(dp), intent(out) :: dsp_f
    logical, intent(out) :: ok
    complex(dp) :: gud(2,2), gdu(2,2), butr(2,2)

    ok = .false.
    dsp_f = CZERO
    if (n < 1 .or. n >= model%nly) return

    if (model%vs(n) /= 0.0_dp) then
      gud = ws%grud(:,:,n-1)
      gdu = ws%grdu(:,:,n)
      call mtxmtp_2(gud, gdu, butr)
      butr = -butr
      butr(1,1) = CONE + butr(1,1)
      butr(2,2) = CONE + butr(2,2)
      dsp_f = det2(butr)
    else
      dsp_f = CONE - ws%grud(1,1,n-1) * ws%grdu(1,1,n)
    end if
    ok = finite_real(real(dsp_f,dp)) .and. finite_real(aimag(dsp_f))
  end subroutine secfun_nr_ws

  subroutine secfun_l(model, wsl, c, omega, dsp_f, ok)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    real(dp), intent(in) :: c, omega
    complex(dp), intent(out) :: dsp_f
    logical, intent(out) :: ok
    complex(dp) :: w, exd
    real(dp) :: hu

    ok = .false.
    dsp_f = CZERO
    if (c <= 0.0_dp) return
    w = cmplx(omega, 0.0_dp, kind=dp)
    call grtc_sh(model, wsl, c, w)
    hu  = model%z(1) - model%z(0)
    exd = wsl%point_phase(1)
    dsp_f = exd * exd * wsl%grdul(1) - CONE
    ok = finite_real(real(dsp_f, kind=dp)) .and. finite_real(aimag(dsp_f))
  end subroutine secfun_l

  subroutine secfun_nl(model, wsl, n, c, omega, dsp_f, ok)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    integer, intent(in) :: n
    real(dp), intent(in) :: c, omega
    complex(dp), intent(out) :: dsp_f
    logical, intent(out) :: ok
    complex(dp) :: w, exu
    real(dp) :: hn

    if (n == 0) then
      call secfun_l(model, wsl, c, omega, dsp_f, ok)
      return
    end if
    ok = .false.
    dsp_f = CZERO
    if (c <= 0.0_dp .or. n < 1 .or. n >= model%nly) return
    w = cmplx(omega, 0.0_dp, kind=dp)
    call grtc_sh(model, wsl, c, w)
    hn = model%z(n) - model%z(n-1)
    exu = wsl%point_phase(n)
    dsp_f = CONE - wsl%grudl(n-1) * exu * exu * wsl%grdul(n)
    ok = finite_real(real(dsp_f, kind=dp)) .and. finite_real(aimag(dsp_f))
  end subroutine secfun_nl

  subroutine secfun_nl_ws(model, wsl, n, omega, dsp_f, ok)
    ! Like secfun_nl but skips grtc_sh; workspace must already be populated for this c.
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    integer, intent(in) :: n
    real(dp), intent(in) :: omega
    complex(dp), intent(out) :: dsp_f
    logical, intent(out) :: ok
    complex(dp) :: w, exu
    real(dp) :: hn

    ok = .false.
    dsp_f = CZERO
    if (n < 1 .or. n >= model%nly) return

    w = cmplx(omega, 0.0_dp, kind=dp)
    hn = model%z(n) - model%z(n-1)
    exu = wsl%point_phase(n)
    dsp_f = CONE - wsl%grudl(n-1) * exu * exu * wsl%grdul(n)
    ok = finite_real(real(dsp_f, kind=dp)) .and. finite_real(aimag(dsp_f))
  end subroutine secfun_nl_ws

end module hvsr_kernel

module hvsr_green
  use hvsr_precision; use hvsr_types; use hvsr_math; use hvsr_kernel
  implicit none
contains


  subroutine rayleigh_green(model, ws, omega, c_n, c_prev, c_next, f_prev, f_next, &
                             im_gh, im_gv, ratio_real, ratio_imag, validation_only, accepted, boundary_residual)
    type(hvsr_model),     intent(in)    :: model
    type(hgrt_workspace), intent(inout) :: ws
    real(dp),             intent(in)    :: omega, c_n
    real(dp),             intent(in)    :: c_prev, c_next, f_prev, f_next
    real(dp),             intent(out)   :: im_gh, im_gv, ratio_real, ratio_imag

    logical, intent(in), optional :: validation_only
    logical, intent(out), optional :: accepted
    real(dp), intent(out), optional :: boundary_residual
    complex(dp) :: w, e(4,4), exd(2), a22(2,2), e21(2,2), e22(2,2)
    complex(dp) :: Ad(2), Bu(2), u_H, u_V, scale
    complex(dp) :: Ad_lay(2,model%nly), Au_bot(2,model%nly)
    complex(dp) :: coeff_h(2), coeff_v(2), coeff_dh(2), coeff_dv(2), qv(2), denom
    complex(dp) :: qp_j, qs_j, qa4(4), ha4(4), va4(4), dha4(4), dva4(4)
    complex(dp) :: K_mn_val, decay_sum, decay_diff
    complex(dp) :: B12_svd
    real(dp)    :: H_j, I1, I2, II1, ID2, ab2
    real(dp)    :: slow, k_wavenumber, U_n, AR, chi
    real(dp)    :: B11_svd, B22_svd, half_diag_svd, lam_min_svd
    integer     :: j, m, n, mm, nn, anchor
    real(dp) :: score,best,amp,tscale(4),bscale(4),prevscale(4),gscale(2),gerr(2)
    complex(dp) :: mat(2,2),vec(2),top(4),bottom(4),prevbottom(4)

    real(dp) :: last_residual,last_closure,last_global_residual
    real(dp), parameter :: recovery_scale=1._dp
    integer :: last_anchor
    if(present(accepted))accepted=.false.
    if(present(boundary_residual))boundary_residual=huge(1._dp)
    im_gh = 0.0_dp; im_gv = 0.0_dp; ratio_real = 0.0_dp; ratio_imag = 0.0_dp
    if(model%nly==1)then
      if(present(accepted))accepted=.true.
      if(present(boundary_residual))boundary_residual=0._dp
      if(present(validation_only))then
        if(validation_only)return
      end if
      call rayleigh_green_halfspace(model,ws,omega,c_n,c_prev,c_next,f_prev,f_next,im_gh,im_gv,ratio_real,ratio_imag)
      return
    end if
    w = cmplx(omega, 0.0_dp, dp)

    ! ── 1. GRT state at mode root ──────────────────────────────────
    call grtc_psv(model, ws, c_n, w)

    ! Choose an internal fixed-size GRTM closure; no full-layer matrix.
    best=huge(1._dp);anchor=1;Ad=CZERO
    do j=1,model%nly-1
      mat=-matmul(ws%grud(:,:,j-1),ws%grdu(:,:,j))
      mat(1,1)=mat(1,1)+CONE;mat(2,2)=mat(2,2)+CONE
      if(sum(abs(mat(1,:))**2)>=sum(abs(mat(2,:))**2))then
        vec=[-mat(1,2),mat(1,1)]
      else
        vec=[-mat(2,2),mat(2,1)]
      end if
      amp=maxval(abs(vec));if(amp<=tiny(amp))cycle
      vec=vec/amp
      score=maxval(abs(matmul(mat,vec)))/max(1._dp,maxval(abs(mat)))
      if(score<best)then
        best=score;anchor=j;Ad=vec
      end if
    end do
    Ad_lay=CZERO;Au_bot=CZERO
    Ad_lay(:,anchor)=Ad
    Au_bot(:,anchor)=matmul(ws%grdu(:,:,anchor),Ad)
    do j=anchor,model%nly-1
      Ad_lay(:,j+1)=matmul(ws%gtdd(:,:,j),Ad_lay(:,j))
      Au_bot(:,j+1)=matmul(ws%grdu(:,:,j+1),Ad_lay(:,j+1))
    end do
    do j=anchor-1,1,-1
      Au_bot(:,j)=matmul(ws%gtuu(:,:,j),Au_bot(:,j+1))
      Ad_lay(:,j)=matmul(ws%grud(:,:,j-1),Au_bot(:,j))
    end do
    amp=max(maxval(abs(Ad_lay)),maxval(abs(Au_bot)))
    if(.not.finite_real(amp).or.amp<=tiny(amp))error stop 'Invalid Rayleigh recovery amplitude' 
    Ad_lay=Ad_lay/amp*recovery_scale;Au_bot=Au_bot/amp*recovery_scale
    last_anchor=anchor;last_closure=best;last_residual=0._dp
    gscale=tiny(amp);gerr=0._dp
    do j=1,model%nly
      e=ws%point_e(:,:,j) ! Exact matrix prepared by grtc_psv above.
      exd=[exp(-w*ws%cpn(j)*(model%z(j)-model%z(j-1))), &
           exp(-w*ws%csn(j)*(model%z(j)-model%z(j-1)))]
      top=matmul(e(:,1:2),Ad_lay(:,j))+matmul(e(:,3:4),Au_bot(:,j)*exd)
      tscale=matmul(abs(e(:,1:2)),abs(Ad_lay(:,j)))+matmul(abs(e(:,3:4)),abs(Au_bot(:,j)*exd))
      if(j==1)then
        u_H=top(1);u_V=top(2)
        gerr(2)=maxval(abs(top(3:4)))
        last_residual=maxval(abs(top(3:4)))/max(tiny(amp),maxval(tscale(3:4)))
      else
        do m=1,3,2
          gerr((m+1)/2)=max(gerr((m+1)/2),maxval(abs(top(m:m+1)-prevbottom(m:m+1))))
          last_residual=max(last_residual,maxval(abs(top(m:m+1)-prevbottom(m:m+1)))/ &
            max(tiny(amp),maxval(tscale(m:m+1)),maxval(prevscale(m:m+1))))
        end do
      end if
      bottom=matmul(e(:,1:2),Ad_lay(:,j)*exd)+matmul(e(:,3:4),Au_bot(:,j))
      bscale=matmul(abs(e(:,1:2)),abs(Ad_lay(:,j)*exd))+matmul(abs(e(:,3:4)),abs(Au_bot(:,j)))
      prevscale=bscale
      gscale(1)=max(gscale(1),maxval(tscale(1:2)),maxval(bscale(1:2)))
      gscale(2)=max(gscale(2),maxval(tscale(3:4)),maxval(bscale(3:4)))
      prevbottom=bottom
    end do
    last_global_residual=maxval(gerr/gscale)
    if(present(boundary_residual))boundary_residual=last_global_residual
    if(.not.finite_real(last_global_residual).or.last_global_residual>1e-6_dp)then
      if(present(accepted))return
      !$OMP CRITICAL(grtm_mode_failure)
      write(*,*) 'GRTM_MODE_FAILURE rayleigh_green',omega/(2*PI),c_n,last_anchor
      write(*,*) 'closure/local/global/u/t',last_closure,last_residual,last_global_residual,gerr/gscale
      write(*,*) 'absolute_u_t / envelope_u_t',gerr,gscale
      !$OMP END CRITICAL(grtm_mode_failure)
      error stop 'GRTM mode fails displacement/traction boundary residual'
    end if
    if(present(accepted))accepted=.true.
    if(present(validation_only))then
      if(validation_only)return
    end if
    if(abs(u_V)>tiny(amp))then
      ratio_real=real(u_H/u_V,dp);ratio_imag=aimag(u_H/u_V)
    end if
    ! ── 6. Energy integral ─────────────────────────────────────────
    I1 = 0.0_dp; I2 = 0.0_dp; II1 = 0.0_dp; ID2 = 0.0_dp
    do j = 1, model%nly
      H_j = model%z(j) - model%z(j-1)
      e=ws%point_e(:,:,j)
      ab2 = (model%vp(j) / model%vs(j))**2

      if (j == model%nly) then
        qv(1) = ws%cpn(j); qv(2) = ws%csn(j)
        coeff_h(1) = e(1,1) * Ad_lay(1,j)
        coeff_h(2) = e(1,2) * Ad_lay(2,j)
        coeff_v(1) = e(2,1) * Ad_lay(1,j)
        coeff_v(2) = e(2,2) * Ad_lay(2,j)
        coeff_dh(1) = e(1,1) * (-w*qv(1)) * Ad_lay(1,j)
        coeff_dh(2) = e(1,2) * (-w*qv(2)) * Ad_lay(2,j)
        coeff_dv(1) = e(2,1) * (-w*qv(1)) * Ad_lay(1,j)
        coeff_dv(2) = e(2,2) * (-w*qv(2)) * Ad_lay(2,j)
        do m = 1, 2
          do n = 1, 2
            denom = omega * (qv(m) + conjg(qv(n)))
            if (abs(denom) > 1.0e-30_dp) then
              I1  = I1  + model%rho(j) * real(coeff_h(m)  * conjg(coeff_h(n))  / denom, dp)
              I2  = I2  + model%rho(j) * real(coeff_v(m)  * conjg(coeff_v(n))  / denom, dp)
              II1 = II1 + model%mu(j)  * real((ab2*coeff_h(m)*conjg(coeff_h(n)) + &
                                               coeff_v(m)*conjg(coeff_v(n))) / denom, dp)
              ID2 = ID2 + model%mu(j)  * real((coeff_dh(m)*conjg(coeff_dh(n)) + &
                                               ab2*coeff_dv(m)*conjg(coeff_dv(n))) / denom, dp)
            end if
          end do
        end do
        cycle
      end if

      ! Analytical layer integrals — exact, no quadrature
      ! Basis functions (col 1-2: downgoing, col 3-4: upgoing):
      !   ψ₁(z)=exp(-qp*z), ψ₂(z)=exp(-qs*z)
      !   ψ₃(z)=exp(-qp*(H-z)), ψ₄(z)=exp(-qs*(H-z))
      qp_j = w * ws%cpn(j);  qs_j = w * ws%csn(j)
      qa4(1) = qp_j;  qa4(2) = qs_j;  qa4(3) = qp_j;  qa4(4) = qs_j

      ha4(1) = e(1,1)*Ad_lay(1,j);  ha4(2) = e(1,2)*Ad_lay(2,j)
      ha4(3) = e(1,3)*Au_bot(1,j);  ha4(4) = e(1,4)*Au_bot(2,j)
      va4(1) = e(2,1)*Ad_lay(1,j);  va4(2) = e(2,2)*Ad_lay(2,j)
      va4(3) = e(2,3)*Au_bot(1,j);  va4(4) = e(2,4)*Au_bot(2,j)
      ! d/dz: downgoing → -q, upgoing → +q
      dha4(1) = -qp_j*ha4(1);  dha4(2) = -qs_j*ha4(2)
      dha4(3) =  qp_j*ha4(3);  dha4(4) =  qs_j*ha4(4)
      dva4(1) = -qp_j*va4(1);  dva4(2) = -qs_j*va4(2)
      dva4(3) =  qp_j*va4(3);  dva4(4) =  qs_j*va4(4)

      do mm = 1, 4
        do nn = 1, 4
          ! K_mn = ∫₀ᴴ ψ_m(z) conj(ψ_n(z)) dz
          if (mm <= 2 .and. nn <= 2) then
            ! DD: both downgoing
            decay_sum = qa4(mm) + conjg(qa4(nn))
            if (abs(decay_sum * H_j) < 1.0e-10_dp) then
              K_mn_val = cmplx(H_j, 0.0_dp, dp)
            else
              K_mn_val = (1.0_dp - exp(-decay_sum * H_j)) / decay_sum
            end if
          else if (mm >= 3 .and. nn >= 3) then
            ! UU: both upgoing (substitute t=H-z → same kernel)
            decay_sum = qa4(mm-2) + conjg(qa4(nn-2))
            if (abs(decay_sum * H_j) < 1.0e-10_dp) then
              K_mn_val = cmplx(H_j, 0.0_dp, dp)
            else
              K_mn_val = (1.0_dp - exp(-decay_sum * H_j)) / decay_sum
            end if
          else if (mm <= 2 .and. nn >= 3) then
            ! DU: downgoing ψ_m, upgoing ψ_n
            decay_diff = qa4(mm) - conjg(qa4(nn-2))
            if (abs(decay_diff * H_j) < 1.0e-10_dp) then
              K_mn_val = exp(-conjg(qa4(nn-2)) * H_j) * H_j
            else
              if (abs(real(decay_diff * H_j, dp)) > 50.0_dp) then
                K_mn_val = (exp(-conjg(qa4(nn-2)) * H_j) - exp(-qa4(mm) * H_j)) / decay_diff
              else
              K_mn_val = exp(-conjg(qa4(nn-2)) * H_j) * &
                         (1.0_dp - exp(-decay_diff * H_j)) / decay_diff
              end if
            end if
          else
            ! UD: upgoing ψ_m, downgoing ψ_n = conj(K_nm^DU)
            decay_diff = qa4(nn) - conjg(qa4(mm-2))
            if (abs(decay_diff * H_j) < 1.0e-10_dp) then
              K_mn_val = conjg(exp(-conjg(qa4(mm-2)) * H_j) * H_j)
            else
              if (abs(real(decay_diff * H_j, dp)) > 50.0_dp) then
                K_mn_val = conjg((exp(-conjg(qa4(mm-2)) * H_j) - exp(-qa4(nn) * H_j)) / decay_diff)
              else
              K_mn_val = conjg(exp(-conjg(qa4(mm-2)) * H_j) * &
                               (1.0_dp - exp(-decay_diff * H_j)) / decay_diff)
              end if
            end if
          end if

          I1  = I1  + model%rho(j) * real(ha4(mm)*conjg(ha4(nn))*K_mn_val, dp)
          I2  = I2  + model%rho(j) * real(va4(mm)*conjg(va4(nn))*K_mn_val, dp)
          II1 = II1 + model%mu(j)  * real((ab2*ha4(mm)*conjg(ha4(nn)) + &
                                           va4(mm)*conjg(va4(nn))) * K_mn_val, dp)
          ID2 = ID2 + model%mu(j)  * real((dha4(mm)*conjg(dha4(nn)) + &
                                           ab2*dva4(mm)*conjg(dva4(nn))) * K_mn_val, dp)
        end do
      end do
    end do

    if (.not.finite_real(I1+I2).or.I1+I2<1e-30_dp)error stop 'Invalid Rayleigh energy'

    slow = 1.0_dp / c_n
    k_wavenumber = slow * omega
    if (.not.finite_real(k_wavenumber).or.abs(k_wavenumber)<1e-30_dp)error stop 'Invalid modal wavenumber'
    U_n = 0.5_dp * slow * (c_n*c_n*(I1+I2) - ID2/(k_wavenumber*k_wavenumber) + II1) / (I1+I2)
    if (.not.finite_real(U_n).or.U_n<=1e-30_dp)error stop 'Invalid Rayleigh energy velocity'
    AR = slow / (2.0_dp * U_n * (I1 + I2))

    im_gv = -0.5_dp * AR * abs(u_V)**2
    im_gh = -0.5_dp * AR * abs(u_H)**2
    if(.not.finite_real(im_gh).or..not.finite_real(im_gv))error stop 'Nonfinite Rayleigh weight'
  end subroutine rayleigh_green

  subroutine love_green(model, wsl, omega, c_m, c_prev, c_next, f_prev, f_next, im_gh, validation_only, accepted, boundary_residual)
    type(hvsr_model),      intent(in)    :: model
    type(hlove_workspace), intent(inout) :: wsl
    real(dp),              intent(in)    :: omega, c_m
    real(dp),              intent(in)    :: c_prev, c_next, f_prev, f_next
    real(dp),              intent(out)   :: im_gh

    logical, intent(in), optional :: validation_only
    logical, intent(out), optional :: accepted
    real(dp), intent(out), optional :: boundary_residual
    complex(dp) :: w, exd, Bd(model%nly), Bu_bot(model%nly)
    real(dp)    :: U_m, I_total, I_mu_total, H_j
    real(dp)    :: I_mu_layer(model%nly)
    complex(dp) :: qL, K_L, K_du_L, d_sum, d_diff
    integer     :: j, anchor
    real(dp) :: best,score,amp,uscale,tscale,prevus,prevts,gscale(2),gerr(2)
    complex(dp) :: surf,topu,topt,botu,bott,prevu,prevt

    real(dp) :: last_residual,last_closure,last_global_residual
    real(dp), parameter :: recovery_scale=1._dp
    integer :: last_anchor
    if(present(accepted))accepted=.false.
    if(present(boundary_residual))boundary_residual=huge(1._dp)
    im_gh = 0.0_dp
    w = cmplx(omega, 0.0_dp, dp)
    call grtc_sh(model, wsl, c_m, w)

    ! ── 1. Group velocity ──────────────────────────────────────────
    ! Group velocity is evaluated below from this mode's energy integrals,
    ! avoiding cross-frequency branch tracking.

    ! ── 2. Layer amplitudes (SH) ──────────────────────────────────
    ! At z=0: v=1 → Bd(1)=0.5 (free surface: B_u = B_d at z=0).
    ! Bd(j+1) = gtddl(j) * Bd_at_bottom(j), where Bd_at_bottom(j) = Bd(j)*exp(-w*csnl(j)*H_j).
    ! The propagation factor is critical for evanescent layers: omitting it overestimates
    ! |Bd(j+1)| by exp(+real(csnl(j))*omega*H_j), inflating I_total and halving |GH_L|.
    best=huge(1._dp);anchor=1
    do j=1,model%nly-1
      exd=exp(-w*wsl%csnl(j)*(model%z(j)-model%z(j-1)))
      score=abs(CONE-wsl%grudl(j-1)*exd**2*wsl%grdul(j))
      if(score<best)then
        best=score;anchor=j
      end if
    end do
    Bd=CZERO;Bu_bot=CZERO;Bd(anchor)=CONE
    do j=anchor,model%nly-1
      exd=exp(-w*wsl%csnl(j)*(model%z(j)-model%z(j-1)))
      Bu_bot(j)=wsl%grdul(j)*Bd(j)*exd
      Bd(j+1)=wsl%gtddl(j)*Bd(j)*exd
    end do
    do j=anchor-1,1,-1
      exd=exp(-w*wsl%csnl(j+1)*(model%z(j+1)-model%z(j)))
      Bu_bot(j)=wsl%gtuul(j)*Bu_bot(j+1)*exd
      exd=exp(-w*wsl%csnl(j)*(model%z(j)-model%z(j-1)))
      Bd(j)=wsl%grudl(j-1)*Bu_bot(j)*exd
    end do
    amp=max(maxval(abs(Bd)),maxval(abs(Bu_bot)))
    if(.not.finite_real(amp).or.amp<=tiny(amp))error stop 'Invalid Love recovery amplitude' 
    Bd=Bd/amp*recovery_scale;Bu_bot=Bu_bot/amp*recovery_scale
    last_anchor=anchor;last_closure=best;last_residual=0._dp
    gscale=tiny(amp);gerr=0._dp
    do j=1,model%nly
      exd=exp(-w*wsl%csnl(j)*(model%z(j)-model%z(j-1)))
      qL=w*wsl%csnl(j)*model%mu(j)
      topu=Bd(j)+Bu_bot(j)*exd;topt=qL*(-Bd(j)+Bu_bot(j)*exd)
      uscale=abs(Bd(j))+abs(Bu_bot(j)*exd);tscale=abs(qL)*uscale
      if(j==1)then
        surf=topu
        gerr(2)=abs(topt)
        last_residual=abs(topt)/max(tiny(amp),abs(qL)*(abs(Bd(j))+abs(Bu_bot(j)*exd)))
      else
        gerr(1)=max(gerr(1),abs(topu-prevu));gerr(2)=max(gerr(2),abs(topt-prevt))
        last_residual=max(last_residual,abs(topu-prevu)/max(tiny(amp),uscale,prevus))
        last_residual=max(last_residual,abs(topt-prevt)/max(tiny(amp),tscale,prevts))
      end if
      prevu=Bd(j)*exd+Bu_bot(j);prevt=qL*(-Bd(j)*exd+Bu_bot(j))
      prevus=abs(Bd(j)*exd)+abs(Bu_bot(j));prevts=abs(qL)*prevus
      gscale(1)=max(gscale(1),uscale,prevus);gscale(2)=max(gscale(2),tscale,prevts)
    end do
    last_global_residual=maxval(gerr/gscale)
    if(present(boundary_residual))boundary_residual=last_global_residual
    if(.not.finite_real(last_global_residual).or.last_global_residual>1e-6_dp)then
      if(present(accepted))return
      !$OMP CRITICAL(grtm_mode_failure)
      write(*,*) 'GRTM_MODE_FAILURE love_green',omega/(2*PI),c_m,last_anchor
      write(*,*) 'closure/local/global/u/t',last_closure,last_residual,last_global_residual,gerr/gscale
      write(*,*) 'absolute_u_t / envelope_u_t',gerr,gscale
      !$OMP END CRITICAL(grtm_mode_failure)
      error stop 'GRTM mode fails displacement/traction boundary residual'
    end if
    if(present(accepted))accepted=.true.
    if(present(validation_only))then
      if(validation_only)return
    end if
    ! ── 3. Energy integral ─────────────────────────────────────────
    do j=1,model%nly
    end do
    I_total = 0.0_dp;  I_mu_total = 0.0_dp; I_mu_layer = 0.0_dp
    do j = 1, model%nly
      H_j = model%z(j) - model%z(j-1)

      if (j == model%nly) then
        if (real(wsl%csnl(j),dp) > 0.0_dp) then
          I_total    = I_total    + model%rho(j) * abs(Bd(j))**2 &
                                    / (2.0_dp * real(wsl%csnl(j),dp) * omega)
          I_mu_total = I_mu_total + model%mu(j)  * abs(Bd(j))**2 &
                                    / (2.0_dp * real(wsl%csnl(j),dp) * omega)
          I_mu_layer(j) = model%mu(j) * abs(Bd(j))**2 / (2.0_dp * real(wsl%csnl(j),dp) * omega)
        end if
        cycle
      end if

      ! Analytical Love integrals: v(z) = Bd*exp(-qL*z) + Bu_bot*exp(-qL*(H-z))
      qL = w * wsl%csnl(j)
      ! DD/UU: ∫ exp(-(qL+qL*)t) dt over [0,H]
      d_sum = qL + conjg(qL)
      if (abs(d_sum * H_j) < 1.0e-10_dp) then
        K_L = cmplx(H_j, 0.0_dp, dp)
      else
        K_L = (1.0_dp - exp(-d_sum * H_j)) / d_sum
      end if
      ! DU: ∫ exp(-qL*z)*conj(exp(-qL*(H-z))) dz = exp(-qL'*H)*(1-exp(-(qL-qL')*H))/(qL-qL')
      d_diff = qL - conjg(qL)
      if (abs(d_diff * H_j) < 1.0e-10_dp) then
        K_du_L = exp(-conjg(qL) * H_j) * H_j
      else
        K_du_L = exp(-conjg(qL) * H_j) * (1.0_dp - exp(-d_diff * H_j)) / d_diff
      end if
      ! ∫|v|² dz = |Bd|²*K_L + |Bu|²*K_L + 2*Re(Bd*conj(Bu)*K_du)
      I_total    = I_total    + model%rho(j) * real( &
                    Bd(j)*conjg(Bd(j))*K_L + Bu_bot(j)*conjg(Bu_bot(j))*K_L + &
                    2.0_dp*Bd(j)*conjg(Bu_bot(j))*K_du_L, dp)
      I_mu_total = I_mu_total + model%mu(j)  * real( &
                    Bd(j)*conjg(Bd(j))*K_L + Bu_bot(j)*conjg(Bu_bot(j))*K_L + &
                    2.0_dp*Bd(j)*conjg(Bu_bot(j))*K_du_L, dp)
      I_mu_layer(j) = I_mu_layer(j) + model%mu(j) * real( &
                    Bd(j)*conjg(Bd(j))*K_L + Bu_bot(j)*conjg(Bu_bot(j))*K_L + &
                    2.0_dp*Bd(j)*conjg(Bu_bot(j))*K_du_L, dp)
    end do

    if (.not.finite_real(I_total+I_mu_total).or.I_total<1e-30_dp.or.I_mu_total<1e-30_dp)error stop 'Invalid Love energy'

    ! Love-wave variational identity used by HV-DFA:
    ! U = (1/c) * integral(mu*|u|^2) / integral(rho*|u|^2).
    ! This is equivalent to Im(G_H^L) = -1/(4*I_mu_total).
    U_m = (I_mu_total / I_total) / c_m
    if (.not.finite_real(U_m).or.U_m<=1e-12_dp)error stop 'Invalid Love energy velocity'
    im_gh = -abs(surf)**2 / (4.0_dp * I_mu_total)
    if(.not.finite_real(im_gh))error stop 'Nonfinite Love weight'
  end subroutine love_green

  subroutine gauss_legendre_rule(n, x, w)
    integer,  intent(in)  :: n
    real(dp), intent(out) :: x(n), w(n)
    integer :: i, j, m
    real(dp) :: z, z1, p1, p2, p3, pp
    real(dp), parameter :: eps = 1.0e-14_dp

    m = (n + 1) / 2
    do i = 1, m
      z = cos(PI * (real(i, dp) - 0.25_dp) / (real(n, dp) + 0.5_dp))
      do
        p1 = 1.0_dp
        p2 = 0.0_dp
        do j = 1, n
          p3 = p2
          p2 = p1
          p1 = ((2.0_dp*real(j, dp) - 1.0_dp)*z*p2 - (real(j, dp) - 1.0_dp)*p3) / real(j, dp)
        end do
        pp = real(n, dp) * (z*p1 - p2) / (z*z - 1.0_dp)
        z1 = z
        z = z1 - p1 / pp
        if (abs(z - z1) <= eps) exit
      end do
      x(i) = -z
      x(n + 1 - i) = z
      w(i) = 2.0_dp / ((1.0_dp - z*z) * pp*pp)
      w(n + 1 - i) = w(i)
    end do
  end subroutine gauss_legendre_rule

  subroutine bodywave_green(model, ws, omega, im_gh_bw, im_gv_bw, &
                            gh_psv_int, gh_sh_int, gv_psv_int, wsl_bw, damp_psv, damp_sh)
    type(hvsr_model),      intent(in)    :: model
    type(hgrt_workspace),  intent(inout) :: ws
    real(dp),              intent(in)    :: omega
    real(dp),              intent(out)   :: im_gh_bw, im_gv_bw, gh_psv_int, gh_sh_int, gv_psv_int
    type(hlove_workspace), intent(inout) :: wsl_bw
    real(dp),              intent(in)    :: damp_psv, damp_sh

    ! Composite midpoint rule on [0, omega/Vs_halfspace]: exactly N_K
    ! interior nodes k=(j-1/2)*dk, each representing one interval of width dk.
    ! Cache and direct paths share the same normalized node function.
    ! Root bug: original code cycled past PSV accumulation when ysh(2)→0 (near
    ! SW mode cutoff at k→kmax), silently skipping valid PSV contributions.
    ! Fix: separate if-blocks so each polarisation accumulates independently.
    complex(dp) :: kh_c, omega_psv, omega_sh, ypsv(4,2), ysh(2)
    complex(dp) :: det_y, r1, r2, l1
    real(dp)    :: k_r, kmax, c_min, G_V_PSV, G_H_PSV, G_SH, sumV, sumPSV, sumSH
    real(dp)    :: dk
    integer     :: ik, N_K
    logical :: use_cache

    im_gh_bw = 0.0_dp; im_gv_bw = 0.0_dp
    gh_psv_int = 0.0_dp; gh_sh_int = 0.0_dp; gv_psv_int = 0.0_dp

    N_K = model%n_bw_k
    call validate_body_parameters(N_K, damp_psv, damp_sh)
    if (.not. ieee_is_finite(omega)) error stop 'Body frequency must be finite.'
    if (omega <= 0.0_dp) error stop 'Body frequency must be positive.'
    if (model%nly < 1) error stop 'Body quadrature requires a halfspace.' 
    c_min = real(model%vs(model%nly), dp)
    if (c_min <= 0.0_dp) return
    kmax = omega / c_min
    dk   = kmax / real(N_K, dp)
    omega_psv = cmplx(omega, -omega*damp_psv, dp)
    omega_sh  = cmplx(omega, -omega*damp_sh, dp)

    use_cache = model%bw_cache_ready .and. model%bw_cache_nk == N_K .and. &
                model%bw_cache_damp_psv == damp_psv .and. model%bw_cache_damp_sh == damp_sh

    sumV = 0.0_dp; sumPSV = 0.0_dp; sumSH = 0.0_dp

    do ik = 1, N_K
      k_r = body_midpoint_fraction(ik, N_K) * kmax

      kh_c = cmplx(k_r, 0.0_dp, dp)
      if (use_cache) then
        call garcia_body_basis(model, ws, wsl_bw, kh_c, omega_psv, omega_sh, ypsv, ysh, ik)
      else
        call garcia_body_basis(model, ws, wsl_bw, kh_c, omega_psv, omega_sh, ypsv, ysh)
      end if

      det_y = ypsv(3,1)*ypsv(4,2) - ypsv(4,1)*ypsv(3,2)
      if (abs(det_y) >= 1.0e-30_dp) then
        r2 = (ypsv(2,2)*ypsv(3,1) - ypsv(2,1)*ypsv(3,2)) / det_y
        r1 = (ypsv(1,1)*ypsv(4,2) - ypsv(1,2)*ypsv(4,1)) / det_y
        G_V_PSV = real(CI * kh_c * r2, dp)
        G_H_PSV = real(CI * kh_c * r1, dp)
        sumV   = sumV   + G_V_PSV
        if (.not. ieee_is_finite(G_V_PSV) .or. .not. ieee_is_finite(G_H_PSV)) &
          error stop 'Nonfinite PSV body integrand; no node was discarded.'
        sumPSV = sumPSV + G_H_PSV
      else
        write(*,*) 'Invalid PSV body denominator at node, N, k: ', ik, N_K, k_r
        error stop 'PSV body node cannot be evaluated; no zero substitution permitted.'
      end if

      if (abs(ysh(2)) >= 1.0e-30_dp) then
        l1   = ysh(1) / ysh(2)
        G_SH = real(CI * kh_c * l1, dp)
        if (.not. ieee_is_finite(G_SH)) error stop 'Nonfinite SH body integrand.'
        sumSH = sumSH + G_SH
      else
        write(*,*) 'Invalid SH body denominator at node, N, k: ', ik, N_K, k_r
        error stop 'SH body node cannot be evaluated; no zero substitution permitted.'
      end if
    end do

    gv_psv_int = 0.5_dp / PI * sumV * dk
    gh_psv_int = 0.5_dp / PI * 0.5_dp * sumPSV * dk
    gh_sh_int  = 0.5_dp / PI * 0.5_dp * sumSH  * dk
    im_gv_bw = gv_psv_int
    im_gh_bw = gh_psv_int + gh_sh_int
  end subroutine bodywave_green

  subroutine rayleigh_green_halfspace(model, ws, omega, c_n, c_prev, c_next, f_prev, f_next, &
                             im_gh, im_gv, ratio_real, ratio_imag)
    type(hvsr_model),     intent(in)    :: model
    type(hgrt_workspace), intent(inout) :: ws
    real(dp),             intent(in)    :: omega, c_n
    real(dp),             intent(in)    :: c_prev, c_next, f_prev, f_next
    real(dp),             intent(out)   :: im_gh, im_gv, ratio_real, ratio_imag

    complex(dp) :: w, e(4,4), exd(2), a22(2,2), e21(2,2), e22(2,2)
    complex(dp) :: Ad(2), Bu(2), u_H, u_V, scale
    complex(dp) :: Ad_lay(2,model%nly), Au_bot(2,model%nly)
    complex(dp) :: coeff_h(2), coeff_v(2), coeff_dh(2), coeff_dv(2), qv(2), denom
    complex(dp) :: qp_j, qs_j, qa4(4), ha4(4), va4(4), dha4(4), dva4(4)
    complex(dp) :: K_mn_val, decay_sum, decay_diff
    complex(dp) :: B12_svd
    real(dp)    :: H_j, I1, I2, II1, ID2, ab2
    real(dp)    :: slow, k_wavenumber, U_n, AR, chi
    real(dp)    :: B11_svd, B22_svd, half_diag_svd, lam_min_svd
    integer     :: j, m, n, mm, nn

    im_gh = 0.0_dp; im_gv = 0.0_dp; ratio_real = 0.0_dp; ratio_imag = 0.0_dp
    w = cmplx(omega, 0.0_dp, dp)

    ! ── 1. GRT state at mode root ──────────────────────────────────
    call grtc_psv(model, ws, c_n, w)

    H_j    = model%z(1) - model%z(0)
    exd(1) = exp(-w*ws%cpn(1)*H_j)
    exd(2) = exp(-w*ws%csn(1)*H_j)
    call mtxe(model, ws, ws%kn, 1, w, e)

    e21(1,1)=e(3,1); e21(1,2)=e(3,2); e21(2,1)=e(4,1); e21(2,2)=e(4,2)
    e22(1,1)=e(3,3); e22(1,2)=e(3,4); e22(2,1)=e(4,3); e22(2,2)=e(4,4)

    ! a = E21 + E22·diag(exd)·grdu(1)
    a22 = e21 + matmul(e22, matmul(reshape([exd(1),CZERO,CZERO,exd(2)],[2,2]), ws%grdu(:,:,1)))

    ! ── 2. Null vector of a22 via 2×2 SVD (stable near mode cutoff) ──
    ! Null vector = right singular vector of a22 for smallest singular value
    ! = eigenvector of B = a22†·a22 for smallest eigenvalue
    ! B = a22† · a22  (positive semi-definite, real diagonal)
    B11_svd = real(conjg(a22(1,1))*a22(1,1) + conjg(a22(2,1))*a22(2,1), dp)
    B22_svd = real(conjg(a22(1,2))*a22(1,2) + conjg(a22(2,2))*a22(2,2), dp)
    B12_svd = conjg(a22(1,1))*a22(1,2) + conjg(a22(2,1))*a22(2,2)
    half_diag_svd = (B11_svd - B22_svd) * 0.5_dp
    lam_min_svd   = (B11_svd + B22_svd) * 0.5_dp - &
                    sqrt(half_diag_svd**2 + real(B12_svd*conjg(B12_svd), dp))
    ! Eigenvector of B for λ_min: v = [B12, λ_min - B11]  (from row-1 equation)
    if (abs(B12_svd) > 1.0e-30_dp) then
      if (B11_svd >= B22_svd) then
        Ad(1) = B12_svd
        Ad(2) = cmplx(lam_min_svd - B11_svd, 0.0_dp, dp)
      else
        Ad(1) = cmplx(lam_min_svd - B22_svd, 0.0_dp, dp)
        Ad(2) = conjg(B12_svd)
      end if
    else if (B11_svd <= B22_svd) then
      Ad(1) = CONE;  Ad(2) = CZERO
    else
      Ad(1) = CZERO; Ad(2) = CONE
    end if

    ! Upgoing amplitude at z=0: Bu = diag(exd)·grdu(1)·Ad
    Bu(1) = exd(1)*(ws%grdu(1,1,1)*Ad(1) + ws%grdu(1,2,1)*Ad(2))
    Bu(2) = exd(2)*(ws%grdu(2,1,1)*Ad(1) + ws%grdu(2,2,1)*Ad(2))

    ! ── 3. Displacement at z=0 ─────────────────────────────────────
    u_H = e(1,1)*Ad(1)+e(1,2)*Ad(2)+e(1,3)*Bu(1)+e(1,4)*Bu(2)
    u_V = e(2,1)*Ad(1)+e(2,2)*Ad(2)+e(2,3)*Bu(1)+e(2,4)*Bu(2)
    if (abs(u_V)<1e-30_dp)error stop 'Invalid halfspace normalization'
    ! Normalize: |u_V| = 1
    scale = 1.0_dp / u_V
    Ad = Ad * scale;  Bu = Bu * scale
    u_H = u_H * scale;  u_V = CONE
    ratio_real = real(u_H,dp); ratio_imag = aimag(u_H)
    chi = aimag(conjg(u_H / CI))
    ! ── 4. Group velocity ──────────────────────────────────────────
    ! ── 5. Layer amplitudes ────────────────────────────────────────
    Ad_lay(:,1) = Ad
    do j = 1, model%nly-1
      Ad_lay(1,j+1) = ws%gtdd(1,1,j)*Ad_lay(1,j) + ws%gtdd(1,2,j)*Ad_lay(2,j)
      Ad_lay(2,j+1) = ws%gtdd(2,1,j)*Ad_lay(1,j) + ws%gtdd(2,2,j)*Ad_lay(2,j)
    end do

    do j = 1, model%nly-1
      Au_bot(1,j) = ws%grdu(1,1,j)*Ad_lay(1,j) + ws%grdu(1,2,j)*Ad_lay(2,j)
      Au_bot(2,j) = ws%grdu(2,1,j)*Ad_lay(1,j) + ws%grdu(2,2,j)*Ad_lay(2,j)
    end do
    Au_bot(:,model%nly) = CZERO

    ! ── 6. Energy integral ─────────────────────────────────────────
    I1 = 0.0_dp; I2 = 0.0_dp; II1 = 0.0_dp; ID2 = 0.0_dp
    do j = 1, model%nly
      H_j = model%z(j) - model%z(j-1)
      call mtxe(model, ws, ws%kn, j, w, e)
      ab2 = (model%vp(j) / model%vs(j))**2

      if (j == model%nly) then
        qv(1) = ws%cpn(j); qv(2) = ws%csn(j)
        coeff_h(1) = e(1,1) * Ad_lay(1,j)
        coeff_h(2) = e(1,2) * Ad_lay(2,j)
        coeff_v(1) = e(2,1) * Ad_lay(1,j)
        coeff_v(2) = e(2,2) * Ad_lay(2,j)
        coeff_dh(1) = e(1,1) * (-w*qv(1)) * Ad_lay(1,j)
        coeff_dh(2) = e(1,2) * (-w*qv(2)) * Ad_lay(2,j)
        coeff_dv(1) = e(2,1) * (-w*qv(1)) * Ad_lay(1,j)
        coeff_dv(2) = e(2,2) * (-w*qv(2)) * Ad_lay(2,j)
        do m = 1, 2
          do n = 1, 2
            denom = omega * (qv(m) + conjg(qv(n)))
            if (abs(denom) > 1.0e-30_dp) then
              I1  = I1  + model%rho(j) * real(coeff_h(m)  * conjg(coeff_h(n))  / denom, dp)
              I2  = I2  + model%rho(j) * real(coeff_v(m)  * conjg(coeff_v(n))  / denom, dp)
              II1 = II1 + model%mu(j)  * real((ab2*coeff_h(m)*conjg(coeff_h(n)) + &
                                               coeff_v(m)*conjg(coeff_v(n))) / denom, dp)
              ID2 = ID2 + model%mu(j)  * real((coeff_dh(m)*conjg(coeff_dh(n)) + &
                                               ab2*coeff_dv(m)*conjg(coeff_dv(n))) / denom, dp)
            end if
          end do
        end do
        cycle
      end if

      ! Analytical layer integrals — exact, no quadrature
      ! Basis functions (col 1-2: downgoing, col 3-4: upgoing):
      !   ψ₁(z)=exp(-qp*z), ψ₂(z)=exp(-qs*z)
      !   ψ₃(z)=exp(-qp*(H-z)), ψ₄(z)=exp(-qs*(H-z))
      qp_j = w * ws%cpn(j);  qs_j = w * ws%csn(j)
      qa4(1) = qp_j;  qa4(2) = qs_j;  qa4(3) = qp_j;  qa4(4) = qs_j

      ha4(1) = e(1,1)*Ad_lay(1,j);  ha4(2) = e(1,2)*Ad_lay(2,j)
      ha4(3) = e(1,3)*Au_bot(1,j);  ha4(4) = e(1,4)*Au_bot(2,j)
      va4(1) = e(2,1)*Ad_lay(1,j);  va4(2) = e(2,2)*Ad_lay(2,j)
      va4(3) = e(2,3)*Au_bot(1,j);  va4(4) = e(2,4)*Au_bot(2,j)
      ! d/dz: downgoing → -q, upgoing → +q
      dha4(1) = -qp_j*ha4(1);  dha4(2) = -qs_j*ha4(2)
      dha4(3) =  qp_j*ha4(3);  dha4(4) =  qs_j*ha4(4)
      dva4(1) = -qp_j*va4(1);  dva4(2) = -qs_j*va4(2)
      dva4(3) =  qp_j*va4(3);  dva4(4) =  qs_j*va4(4)

      do mm = 1, 4
        do nn = 1, 4
          ! K_mn = ∫₀ᴴ ψ_m(z) conj(ψ_n(z)) dz
          if (mm <= 2 .and. nn <= 2) then
            ! DD: both downgoing
            decay_sum = qa4(mm) + conjg(qa4(nn))
            if (abs(decay_sum * H_j) < 1.0e-10_dp) then
              K_mn_val = cmplx(H_j, 0.0_dp, dp)
            else
              K_mn_val = (1.0_dp - exp(-decay_sum * H_j)) / decay_sum
            end if
          else if (mm >= 3 .and. nn >= 3) then
            ! UU: both upgoing (substitute t=H-z → same kernel)
            decay_sum = qa4(mm-2) + conjg(qa4(nn-2))
            if (abs(decay_sum * H_j) < 1.0e-10_dp) then
              K_mn_val = cmplx(H_j, 0.0_dp, dp)
            else
              K_mn_val = (1.0_dp - exp(-decay_sum * H_j)) / decay_sum
            end if
          else if (mm <= 2 .and. nn >= 3) then
            ! DU: downgoing ψ_m, upgoing ψ_n
            decay_diff = qa4(mm) - conjg(qa4(nn-2))
            if (abs(decay_diff * H_j) < 1.0e-10_dp) then
              K_mn_val = exp(-conjg(qa4(nn-2)) * H_j) * H_j
            else
              if (abs(real(decay_diff * H_j, dp)) > 50.0_dp) then
                K_mn_val = (exp(-conjg(qa4(nn-2)) * H_j) - exp(-qa4(mm) * H_j)) / decay_diff
              else
              K_mn_val = exp(-conjg(qa4(nn-2)) * H_j) * &
                         (1.0_dp - exp(-decay_diff * H_j)) / decay_diff
              end if
            end if
          else
            ! UD: upgoing ψ_m, downgoing ψ_n = conj(K_nm^DU)
            decay_diff = qa4(nn) - conjg(qa4(mm-2))
            if (abs(decay_diff * H_j) < 1.0e-10_dp) then
              K_mn_val = conjg(exp(-conjg(qa4(mm-2)) * H_j) * H_j)
            else
              if (abs(real(decay_diff * H_j, dp)) > 50.0_dp) then
                K_mn_val = conjg((exp(-conjg(qa4(mm-2)) * H_j) - exp(-qa4(nn) * H_j)) / decay_diff)
              else
              K_mn_val = conjg(exp(-conjg(qa4(mm-2)) * H_j) * &
                               (1.0_dp - exp(-decay_diff * H_j)) / decay_diff)
              end if
            end if
          end if

          I1  = I1  + model%rho(j) * real(ha4(mm)*conjg(ha4(nn))*K_mn_val, dp)
          I2  = I2  + model%rho(j) * real(va4(mm)*conjg(va4(nn))*K_mn_val, dp)
          II1 = II1 + model%mu(j)  * real((ab2*ha4(mm)*conjg(ha4(nn)) + &
                                           va4(mm)*conjg(va4(nn))) * K_mn_val, dp)
          ID2 = ID2 + model%mu(j)  * real((dha4(mm)*conjg(dha4(nn)) + &
                                           ab2*dva4(mm)*conjg(dva4(nn))) * K_mn_val, dp)
        end do
      end do
    end do

    if (.not.finite_real(I1+I2).or.I1+I2<1e-30_dp)error stop 'Invalid halfspace energy'

    slow = 1.0_dp / c_n
    k_wavenumber = slow * omega
    if (.not.finite_real(k_wavenumber).or.abs(k_wavenumber)<1e-30_dp)error stop 'Invalid modal wavenumber'
    U_n = 0.5_dp * slow * (c_n*c_n*(I1+I2) - ID2/(k_wavenumber*k_wavenumber) + II1) / (I1+I2)
    if (.not.finite_real(U_n).or.U_n<=1e-30_dp)error stop 'Invalid Rayleigh energy velocity'
    AR = slow / (2.0_dp * U_n * (I1 + I2))

    im_gv = -0.5_dp * AR
    im_gh = -0.5_dp * AR * chi * chi
  end subroutine rayleigh_green_halfspace
end module hvsr_green

module hvsr_search
  use grtm_scalar_reuse_state
  use hvsr_green, only: rayleigh_green,love_green
  use hvsr_precision
  use hvsr_types
  use hvsr_math
  use hvsr_kernel
  implicit none
  real(dp), parameter :: LOVE_SURFACE_POLE_LIMIT = 1.0e2_dp
contains
  subroutine xi_impedance_ws(model, ws, n, omega, f, ok, rcond)
    ! Xi's interface impedance evaluated at the same top plane as secfun_nr_ws.
    ! This is a read-only side channel: grtc_psv must have populated ws already.
    ! The stress scale is fixed for this layer and frequency, never candidate c.
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(in) :: ws
    integer, intent(in) :: n
    real(dp), intent(in) :: omega
    complex(dp), intent(out) :: f
    logical, intent(out) :: ok
    real(dp), intent(out) :: rcond
    complex(dp) :: e11(2,2), e12(2,2), e21(2,2), e22(2,2)
    complex(dp) :: dgrdu(2,2), e12d(2,2), e22d(2,2)
    complex(dp) :: ad(2,2), bd(2,2), au(2,2), bu(2,2), zd(2,2), zu(2,2), dz(2,2)
    real(dp) :: zref, rcd, rcu
    logical :: safe
    integer :: lay, j

    f = CZERO
    ok = .false.
    rcond = 0.0_dp
    if (model%nly < 1 .or. n < 0 .or. n >= model%nly) return
    if (.not. finite_real(omega)) return
    if (omega <= 0.0_dp) return
    if (.not. allocated(model%vs) .or. .not. allocated(model%mu)) return
    ! Fluid coupling needs a separate reduced state. Use the original function.
    if (any(model%vs <= 0.0_dp)) return
    if (.not. allocated(ws%point_e) .or. .not. allocated(ws%point_phase)) return
    if (.not. allocated(ws%grdu) .or. .not. allocated(ws%grud)) return
    lay = max(1, n)
    if (.not. finite_real(model%vs(lay)) .or. .not. finite_real(model%mu(lay))) return
    zref = omega * (model%mu(lay) / model%vs(lay))
    if (.not. finite_real(zref)) return
    if (zref <= tiny(1.0_dp)) return
    if (.not. all(xi_finite_complex(ws%point_e(:,:,lay)))) return
    if (.not. all(xi_finite_complex(ws%point_phase(:,lay)))) return
    if (.not. all(xi_finite_complex(ws%grdu(:,:,lay)))) return
    ! Subnormal propagation can erase a displacement basis column. Do not turn
    ! that lost information into a zero of the impedance determinant.
    if (any(abs(ws%point_phase(:,lay)) < 1.0e4_dp * tiny(1.0_dp))) return

    e11 = ws%point_e(1:2,1:2,lay)
    e12 = ws%point_e(1:2,3:4,lay)
    e21 = ws%point_e(3:4,1:2,lay) / zref
    e22 = ws%point_e(3:4,3:4,lay) / zref
    dgrdu = ws%grdu(:,:,lay)
    do j = 1, 2
      dgrdu(j,:) = ws%point_phase(j,lay) * dgrdu(j,:)
    end do
    ad = e11 + matmul(e12, dgrdu)
    bd = e21 + matmul(e22, dgrdu)
    call xi_right_solve_2(ad, bd, zd, safe, rcd)
    rcond = rcd
    if (.not. safe) return
    if (n == 0) then
      dz = zd
    else
      if (.not. all(xi_finite_complex(ws%grud(:,:,lay-1)))) return
      e12d = e12
      e22d = e22
      do j = 1, 2
        e12d(:,j) = e12d(:,j) * ws%point_phase(j,lay)
        e22d(:,j) = e22d(:,j) * ws%point_phase(j,lay)
      end do
      ! Both terms use wave amplitudes at the same plane. In particular there
      ! is no D inverse, which would magnify small propagation factors.
      au = matmul(e11, ws%grud(:,:,lay-1)) + e12d
      bu = matmul(e21, ws%grud(:,:,lay-1)) + e22d
      call xi_right_solve_2(au, bu, zu, safe, rcu)
      rcond = min(rcd, rcu)
      if (.not. safe) return
      dz = zu - zd
    end if
    if (.not. all(xi_finite_complex(dz))) return
    f = dz(1,1)*dz(2,2) - dz(1,2)*dz(2,1)
    ok = xi_finite_complex(f)
    if (.not. ok) f = CZERO
  end subroutine xi_impedance_ws

  subroutine xi_right_solve_2(a, b, z, ok, rcond)
    ! Solve Z*A=B without a determinant floor or mtxinv_2. Simultaneously
    ! scaling matching columns of A and B leaves B*A^{-1} unchanged. The
    ! condition estimate applies to this amplitude-balanced displacement basis.
    complex(dp), intent(in) :: a(2,2), b(2,2)
    complex(dp), intent(out) :: z(2,2)
    logical, intent(out) :: ok
    real(dp), intent(out) :: rcond
    real(dp), parameter :: XI_RCOND_MIN = 1.0e-12_dp
    complex(dp) :: ac(2,2), bc(2,2), adj(2,2), determinant
    real(dp) :: column_scale, a_scale, a_norm, adj_norm, detabs
    integer :: j

    z = CZERO
    ok = .false.
    rcond = 0.0_dp
    if (.not. all(xi_finite_complex(a)) .or. .not. all(xi_finite_complex(b))) return
    ac = a
    bc = b
    do j = 1, 2
      column_scale = max(maxval(abs(ac(:,j))), maxval(abs(bc(:,j))))
      if (.not. finite_real(column_scale)) return
      if (column_scale <= tiny(1.0_dp)) return
      ac(:,j) = ac(:,j) / column_scale
      bc(:,j) = bc(:,j) / column_scale
    end do
    ! A second common scale bounds A's determinant calculation even if stress
    ! dominates both amplitude columns. The same scale is applied to B.
    a_scale = maxval(abs(ac))
    if (.not. finite_real(a_scale)) return
    if (a_scale <= tiny(1.0_dp)) return
    ac = ac / a_scale
    bc = bc / a_scale
    if (.not. all(xi_finite_complex(bc))) return
    adj(1,1) = ac(2,2)
    adj(1,2) = -ac(1,2)
    adj(2,1) = -ac(2,1)
    adj(2,2) = ac(1,1)
    determinant = ac(1,1)*ac(2,2) - ac(1,2)*ac(2,1)
    detabs = abs(determinant)
    a_norm = maxval(sum(abs(ac), dim=1))
    adj_norm = maxval(sum(abs(adj), dim=1))
    if (.not. finite_real(detabs)) return
    if (a_norm <= 0.0_dp .or. adj_norm <= 0.0_dp) return
    rcond = detabs / (a_norm * adj_norm)
    if (.not. finite_real(rcond)) then
      rcond = 0.0_dp
      return
    end if
    if (rcond <= XI_RCOND_MIN) return
    z = matmul(bc, adj) / determinant
    ok = all(xi_finite_complex(z))
    if (.not. ok) z = CZERO
  end subroutine xi_right_solve_2

  elemental logical function xi_finite_complex(value)
    complex(dp), intent(in) :: value
    xi_finite_complex = finite_real(real(value,dp)) .and. finite_real(aimag(value))
  end function xi_finite_complex


  subroutine xi_point_q(model, ws, n, c, omega, q, safe, classic_value)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: n
    real(dp), intent(in) :: c, omega
    real(dp), intent(out) :: q
    logical, intent(out) :: safe
    complex(dp), intent(out), optional :: classic_value
    complex(dp) :: dsp
    real(dp) :: rcond
    q = 0.0_dp
    safe = .false.
    if (present(classic_value)) classic_value = CZERO
    if (.not. finite_real(c) .or. .not. finite_real(omega)) return
    if (c <= 0.0_dp .or. omega <= 0.0_dp .or. n < 0 .or. n >= model%nly) return
    call secfun_r(model, ws, c, omega, dsp, safe)
    if (.not. safe) return
    if (present(classic_value)) then
      if (n /= 0) call secfun_nr_ws(model, ws, n, dsp, safe)
      classic_value = dsp
      if (.not. safe) return
    end if
    call xi_impedance_ws(model, ws, n, omega, dsp, safe, rcond)
    if (.not. safe) return
    q = abs(dsp)
    safe = finite_real(q)
  end subroutine xi_point_q

  subroutine xi_grid_values(model, ws, omega, indent, nly_m1, q, safe)
    ! Read the current PSV point before any root refinement overwrites ws.
    ! Workspace and rolling windows are local to each OpenMP worker.
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(in) :: ws
    real(dp), intent(in) :: omega
    integer, intent(in) :: indent(:), nly_m1
    real(dp), intent(out) :: q(0:)
    logical, intent(out) :: safe(0:)
    integer :: j, n
    complex(dp) :: f
    real(dp) :: rcond
    q = 0.0_dp
    safe = .false.
    call xi_impedance_ws(model, ws, 0, omega, f, safe(0), rcond)
    if (safe(0)) q(0) = abs(f)
    safe(0) = safe(0) .and. finite_real(q(0))
    do j = 1, nly_m1
      n = indent(j)
      call xi_impedance_ws(model, ws, n, omega, f, safe(j), rcond)
      if (safe(j)) q(j) = abs(f)
      safe(j) = safe(j) .and. finite_real(q(j))
    end do
  end subroutine xi_grid_values

  subroutine refine_rayleigh_window(model, ws, n, omega, cvals, classic, xq, xsafe, tol, smin, &
                                    croot1, croot2, indx1, indx2)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: n
    real(dp), intent(in) :: omega, cvals(3), classic(3), xq(3), tol, smin
    logical, intent(in) :: xsafe(3)
    real(dp), intent(out) :: croot1, croot2
    integer, intent(out) :: indx1, indx2
    logical :: use_xi, failed, valid

    indx1 = 0; indx2 = 0
    croot1 = 0.0_dp; croot2 = 0.0_dp
    if (.not. all(classic < 1.0e29_dp)) return
    ! Until the Xi-only candidate set is independently validated, retain every
    ! classic local-minimum window. Xi refinement is diagnostic at this stage.
    if (.not. (classic(2) < classic(1) .and. classic(2) < classic(3))) return
    use_xi = model%xi_mode == 2 .and. all(xsafe)
    use_xi = use_xi .and. xq(2) < xq(1) .and. xq(2) < xq(3)
    if (use_xi) then
      ! Xi's normalized determinant can be extremely steep at trapped modes.
      ! Use it to locate the minimum to the original velocity tolerance; only
      ! the original classic residual decides whether the actual point is a root.
      call rootfinder_xi_abs(model, ws, n, omega, cvals, xq, tol, &
                             croot1, croot2, indx1, indx2, failed)
      if (.not. failed) failed = indx1 == 0 .and. indx2 == 0
      if (.not. failed .and. indx1 == 1) then
        call validate_xi_root(model, ws, n, croot1, omega, smin, valid)
        failed = .not. valid
      end if
      if (.not. failed .and. indx2 == 1) then
        call validate_xi_root(model, ws, n, croot2, omega, smin, valid)
        failed = .not. valid
      end if
    end if
    ! Compatibility stage: Xi candidates never provide the final root coordinate.
    ! Always restart the original classic refiner from its original triplet so
    ! modal Green weights retain the same root coordinate and branch selection.
    ! This stage validates the impedance side path; it is not a speed optimization.
    indx1 = 0; indx2 = 0
    croot1 = 0.0_dp; croot2 = 0.0_dp
    if (n == 0) then
      call rootfinder_surface_abs(model, ws, omega, cvals, classic, tol, smin, &
                                  croot1, croot2, indx1, indx2)
    else
      call rootfinder_n(model, ws, n, omega, cvals, classic, tol, smin, croot1, croot2, indx1, indx2)
    end if
  end subroutine refine_rayleigh_window

  subroutine validate_xi_root(model, ws, n, c, omega, smin, valid)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: n
    real(dp), intent(in) :: c, omega, smin
    logical, intent(out) :: valid
    complex(dp) :: dsp
    logical :: ok
    real(dp) :: q
    call xi_point_q(model, ws, n, c, omega, q, ok, classic_value=dsp)
    valid = .false.
    if (.not. ok) return
    valid = ok .and. abs(dsp) < smin
  end subroutine validate_xi_root

  subroutine rootfinder_xi_abs(model, ws, n, omega, ctem, temp, tol, ctem1, ctem2, indx1, indx2, failed)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: n
    real(dp), intent(in) :: omega, ctem(3), temp(3), tol
    real(dp), intent(out) :: ctem1, ctem2
    integer, intent(out) :: indx1, indx2
    real(dp) :: c1, c2, c3, a1, a2, a3, dc, c01, c02, f1, f2
    real(dp) :: cc10, cc20, cc30, a10, a20, a30, dcc, c001, c002, f10, f20
    real(dp) :: q
    real(dp) :: previous_width
    integer :: iterations
    logical :: ok
    logical, intent(out) :: failed

    failed = .false.
    indx1 = 0; indx2 = 0
    ctem1 = 0.0_dp; ctem2 = 0.0_dp
    if (.not. finite_real(tol)) then
      failed = .true.; return
    end if
    if (tol <= 0.0_dp) then
      failed = .true.; return
    end if
    if (.not. all(finite_real(ctem)) .or. .not. all(finite_real(temp))) then
      failed = .true.; return
    end if
    if (ctem(1) >= ctem(2) .or. ctem(2) >= ctem(3) .or. any(temp < 0.0_dp)) then
      failed = .true.; return
    end if
    iterations = 0
    a1 = temp(1); a2 = temp(2); a3 = temp(3)
    c1 = ctem(1); c2 = ctem(2); c3 = ctem(3)
    dc = abs(c3 - c1)

    do
      if (dc < tol) exit
      iterations = iterations + 1
      if (iterations > 512) then; failed = .true.; return; end if
      previous_width = dc
      c01 = 0.5_dp * (c1 + c2)
      call xi_point_q(model, ws, n, c01, omega, q, ok)
      if (.not. ok) then; failed = .true.; return; end if
      f1 = q
      c02 = 0.5_dp * (c2 + c3)
      call xi_point_q(model, ws, n, c02, omega, q, ok)
      if (.not. ok) then; failed = .true.; return; end if
      f2 = q

      if (f1 < a2 .and. f2 >= a2) then
        c3 = 0.5_dp * (c2 + c3)
        c2 = 0.5_dp * (c1 + c2)
        a3 = f2
        a2 = f1
      else if (f1 >= a2 .and. f2 < a2) then
        c1 = 0.5_dp * (c2 + c1)
        c2 = 0.5_dp * (c3 + c2)
        a1 = f1
        a2 = f2
      else if (f1 >= a2 .and. f2 >= a2) then
        c1 = 0.5_dp * (c2 + c1)
        c3 = 0.5_dp * (c2 + c3)
        a1 = f1
        a3 = f2
      else
        cc10 = c1; a10 = a1
        cc20 = c01; a20 = f1
        cc30 = c2; a30 = a2
        dcc = abs(cc30 - cc10)
        do while (dcc >= tol)
          iterations = iterations + 1
          if (iterations > 512) then; failed = .true.; return; end if
          previous_width = dcc
          c001 = 0.5_dp * (cc10 + cc20)
          call xi_point_q(model, ws, n, c001, omega, q, ok)
          if (.not. ok) then; failed = .true.; return; end if
          f10 = q
          c002 = 0.5_dp * (cc20 + cc30)
          call xi_point_q(model, ws, n, c002, omega, q, ok)
          if (.not. ok) then; failed = .true.; return; end if
          f20 = q
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20
            cc20 = 0.5_dp * (cc10 + cc20)
            a30 = a20
            a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20
            cc20 = 0.5_dp * (cc30 + cc20)
            a10 = a20
            a20 = f20
          else
            cc10 = 0.5_dp * (cc20 + cc10)
            cc30 = 0.5_dp * (cc20 + cc30)
            a10 = f10
            a30 = f20
          end if
          dcc = abs(cc30 - cc10)
          if (dcc >= previous_width) then; failed = .true.; return; end if
        end do
        indx1 = 1
        ctem1 = 0.5_dp * (cc10 + cc30)

        cc10 = c2; a10 = a2
        cc20 = c02; a20 = f2
        cc30 = c3; a30 = a3
        dcc = abs(cc30 - cc10)
        do while (dcc >= tol)
          iterations = iterations + 1
          if (iterations > 512) then; failed = .true.; return; end if
          previous_width = dcc
          c001 = 0.5_dp * (cc10 + cc20)
          call xi_point_q(model, ws, n, c001, omega, q, ok)
          if (.not. ok) then; failed = .true.; return; end if
          f10 = q
          c002 = 0.5_dp * (cc20 + cc30)
          call xi_point_q(model, ws, n, c002, omega, q, ok)
          if (.not. ok) then; failed = .true.; return; end if
          f20 = q
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20
            cc20 = 0.5_dp * (cc10 + cc20)
            a30 = a20
            a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20
            cc20 = 0.5_dp * (cc30 + cc20)
            a10 = a20
            a20 = f20
          else
            cc10 = 0.5_dp * (cc20 + cc10)
            cc30 = 0.5_dp * (cc20 + cc30)
            a10 = f10
            a30 = f20
          end if
          dcc = abs(cc30 - cc10)
          if (dcc >= previous_width) then; failed = .true.; return; end if
        end do
        indx2 = 1
        ctem2 = 0.5_dp * (cc10 + cc30)
        return
      end if
      dc = abs(c3 - c1)
      if (dc >= previous_width) then; failed = .true.; return; end if
    end do

    indx1 = 1
    ctem1 = 0.5_dp * (c1 + c3)
  end subroutine rootfinder_xi_abs

  subroutine initialize_search_state(model, st)
    type(hvsr_model), intent(in) :: model
    type(hsearch_state), intent(out) :: st
    integer :: i, idx, j, lvl

    allocate(st%v(2 * model%nly))
    allocate(st%ccc(MAX_SCAN_POINTS))
    allocate(st%cray(model%nly))
    allocate(st%indent(model%nly))

    idx = 0
    do i = 1, model%nly
      if (model%vs(i) /= 0.0_dp) then
        idx = idx + 1
        st%v(idx) = model%vs(i)
      end if
      idx = idx + 1
      st%v(idx) = model%vp(i)
    end do
    call sort_real(st%v, idx)
    st%jj = 0
    do i = 1, idx
      if (abs(st%v(i) - model%vs(model%nly)) < 1.0e-10_dp) then
        st%jj = i
        exit
      end if
    end do
    if (st%jj == 0) st%jj = idx

    do i = 1, model%nly
      st%indent(i) = i
    end do
    lvl = 0
    st%no_lvl = 0
    do i = 2, model%nly - 1
      if (model%vp(i) < model%vp(i+1) .and. model%vp(i) < model%vp(i-1)) then
        lvl = i
        st%no_lvl = st%no_lvl + 1
        do j = lvl, 2, -1
          st%indent(j) = st%indent(j-1)
        end do
        st%indent(1) = lvl
      end if
    end do
  end subroutine initialize_search_state

  subroutine copy_search_state(src, dst)
    type(hsearch_state), intent(in)  :: src
    type(hsearch_state), intent(out) :: dst
    dst%jj     = src%jj
    dst%no_lvl = src%no_lvl
    dst%nnnn   = src%nnnn
    dst%nccc   = src%nccc
    allocate(dst%v(size(src%v)))
    dst%v = src%v
    allocate(dst%ccc(size(src%ccc)))
    dst%ccc = src%ccc
    allocate(dst%cray(size(src%cray)))
    dst%cray = src%cray
    allocate(dst%indent(size(src%indent)))
    dst%indent = src%indent
  end subroutine copy_search_state

  real(dp) function n_cf(model, c, omega) result(val)
    type(hvsr_model), intent(in) :: model
    real(dp), intent(in) :: c, omega
    complex(dp) :: yp, ys, sumc, h
    real(dp) :: f
    integer :: i
    f = omega / (2.0_dp * PI)
    sumc = CZERO
    do i = 1, model%nly - 1
      h = cmplx(model%z(i) - model%z(i-1), 0.0_dp, kind=dp)
      yp = sqrt(cmplx(c,0.0_dp,kind=dp)**2 / cmplx(model%vp(i),0.0_dp,kind=dp)**2 - CONE)
      if (model%vs(i) /= 0.0_dp) then
        ys = sqrt(cmplx(c,0.0_dp,kind=dp)**2 / cmplx(model%vs(i),0.0_dp,kind=dp)**2 - CONE)
      else
        ys = CZERO
      end if
      sumc = sumc + 2.0_dp * (yp + ys) * h / cmplx(c,0.0_dp,kind=dp)
    end do
    val = f * real(sumc, kind=dp)
  end function n_cf

  subroutine rayleigh_halfspace_root(vs, vp, cro)
    real(dp), intent(in) :: vs, vp
    real(dp), intent(out) :: cro
    real(dp) :: c, r, dr, p, ps, pp, sps, spp, p2, ps2, pp2
    integer :: iter
    c = 0.8_dp * vs
    do iter = 1, 80
      ps = 1.0_dp / vs
      pp = 1.0_dp / vp
      p = 1.0_dp / c
      p2 = p * p
      ps2 = ps * ps
      pp2 = pp * pp
      sps = sqrt(max(0.0_dp, p2 - ps2))
      spp = sqrt(max(0.0_dp, p2 - pp2))
      r = (ps2 - 2.0_dp * p2)**2 - 4.0_dp * p2 * sps * spp
      dr = p2 * (8.0_dp * p * (ps2 - 2.0_dp * p2) + 8.0_dp * p * sps * spp + 4.0_dp * p2 * p * (spp / max(sps,1.0e-12_dp) + sps / max(spp,1.0e-12_dp)))
      if (abs(dr) < 1.0e-14_dp) exit
      c = c - r / dr
      if (abs(r / dr) < 1.0e-7_dp) exit
    end do
    cro = c
  end subroutine rayleigh_halfspace_root

  subroutine c_interval(model, st, omega)
    type(hvsr_model), intent(in) :: model
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: omega
    real(dp) :: vvv(MAX_SCAN_POINTS), c0, c1, c2, dc, dN, c00, c01, hi, ni, temp, tol0, f, nrmax
    integer :: ij, index, nnc, intemp, i, j

    f = omega / (2.0_dp * PI)
    ij = 1
    do while (ij < st%jj .and. st%v(ij) <= model%vs(model%nly))
      ij = ij + 1
    end do
    nrmax = n_cf(model, model%vs(model%nly), omega)
    st%nnnn = nint(n_cf(model, model%vs(model%nly), omega) - n_cf(model, st%v(1), omega))
    index = 0

    if (f < 0.12_dp .or. st%nnnn < 3) then
      if(st%nnnn<0.or.st%nnnn+1>size(st%ccc)/1024)error stop 'Initial scan workspace exhausted'
      st%nccc = (st%nnnn + 1) * 2**10
      do i = 1, st%nccc
        st%ccc(i) = max(0.80_dp*st%v(1), st%v(1) - 0.1_dp) + real(i, dp) * (model%vs(model%nly) - max(0.80_dp*st%v(1), st%v(1) - 0.1_dp)) / real(st%nccc, dp)
      end do
      do i = 1, 1000
        c0 = model%vs(model%nly) - real(i, dp) * model%vs(model%nly) * 0.8_dp / 1000.0_dp
        st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
        st%ccc(st%nccc) = c0
      end do
      do i = 1, 100
        st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
        c0 = model%vs(model%nly) - real(i, dp) * 10.0_dp * model%tolmin
        st%ccc(st%nccc) = c0
      end do
      st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
      st%ccc(st%nccc) = model%vs(model%nly) - 3.0_dp * model%tolmin
      st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
      st%ccc(st%nccc) = model%vs(model%nly)
      call sort_real(st%ccc, st%nccc)
      return
    end if

    c1 = st%v(1)
    index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
    vvv(index) = c1
    c2 = model%vs(model%nly)
    c0 = c2
    nnc = st%nnnn

    do while (c0 > c1)
      if (nnc > 0) dc = (c2 - c1) / real(nnc, dp)
      c0 = c2 - dc
      do
        dN = n_cf(model, c2, omega) - n_cf(model, c0, omega)
        if (dN < 0.5_dp) then
          index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
          vvv(index) = c0
          nnc = nnc - 1
          c2 = c0
          exit
        else
          c0 = (c2 + c0) / 2.0_dp
        end if
      end do
    end do

    do i = 1, max(1, ij - 2)
      c01 = st%v(i)
      do j = 1, model%nly
        if (abs(model%vs(j) - c01) < 1.0e-12_dp .or. abs(model%vp(j) - c01) < 1.0e-12_dp) exit
      end do
      hi = model%z(j) - model%z(j-1)
      ni = 2.0_dp * f * hi / max(c01, 1.0e-12_dp)
      do j = 1, int(ni)
        c00 = c01 / sqrt(max(1.0e-12_dp, 1.0_dp - (real(j, dp) / max(ni, 1.0e-12_dp))**2))
        if (c00 <= model%vs(model%nly)) then
          index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
          vvv(index) = c00
        end if
      end do
    end do

    call sort_real(vvv, index)
    intemp = index
    do i = 1, intemp - 1
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      vvv(index) = (vvv(i) + vvv(i+1)) / 2.0_dp
    end do
    intemp = index
    do i = 1, intemp - 1
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      vvv(index) = (vvv(i) + vvv(i+1)) / 2.0_dp
    end do
    do i = 1, 1000
      c0 = model%vs(model%nly) - real(i, dp) * 0.1_dp / 1000.0_dp
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      vvv(index) = c0
    end do
    do i = 1, 10
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      c0 = model%vs(model%nly) - real(i, dp) * 10.0_dp * model%tolmin
      vvv(index) = c0
    end do
    index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
    vvv(index) = model%vs(model%nly) - 3.0_dp * model%tolmin
    index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
    vvv(index) = model%vs(model%nly)

    call sort_real(vvv, index)
    tol0 = 10.0_dp * model%tolmin
    st%nccc = 0
    do i = 1, index
      if (i > 1) then
        if ((vvv(i) - vvv(i-1)) < tol0) cycle
      end if
      st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
      st%ccc(st%nccc) = vvv(i)
    end do
  end subroutine c_interval

  subroutine merge_scan_points(cpts, npts, extra, nextra, velocity_tol)
    ! Merge an auxiliary candidate grid into the main scan grid.  The caller
    ! evaluates the resulting list once, so points that are already present in
    ! the adaptive grid must be removed before any propagation is performed.
    real(dp), intent(inout) :: cpts(:)
    integer, intent(inout) :: npts
    real(dp), intent(in) :: extra(:)
    integer, intent(in) :: nextra
    real(dp), intent(in) :: velocity_tol
    integer :: i, nmerged, ncopy
    real(dp) :: tol

    tol = max(velocity_tol, 10.0_dp * epsilon(1.0_dp))
    if(nextra>size(extra).or.npts>size(cpts))error stop 'Invalid scan merge capacity'
    ncopy = min(nextra, size(extra))
    do i = 1, ncopy
      if (.not. finite_real(extra(i))) cycle
      if (npts >= size(cpts))error stop 'Merged scan workspace exhausted'
      npts = npts + 1
      cpts(npts) = extra(i)
    end do

    if (npts <= 1) return
    call sort_real(cpts, npts)
    nmerged = 0
    do i = 1, npts
      if (.not. finite_real(cpts(i))) cycle
      ! Fortran does not require short-circuit evaluation of .or.; keep
      ! the first insertion separate to avoid reading cpts(0).
      if (nmerged > 0) then
        if (abs(cpts(i) - cpts(nmerged)) < tol) cycle
      end if
      nmerged = nmerged + 1
      cpts(nmerged) = cpts(i)
    end do
    npts = nmerged
  end subroutine merge_scan_points

  subroutine refine_surface_root(model, ws, omega, c1, c2, f1, f2, tol, smin, root, found)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    real(dp), intent(in) :: omega, c1, c2, f1, f2, tol, smin
    real(dp), intent(out) :: root
    logical, intent(out) :: found
    real(dp) :: a, b, fa, fb, c0, fc
    complex(dp) :: dsp
    logical :: ok
    integer :: last, iter

    a = c1; b = c2; fa = f1; fb = f2; last = 0
    do iter = 1, 60
      if (abs(b - a) <= tol) exit
      ! Illinois method: regula falsi with stagnation correction
      if (abs(fb - fa) > 1.0e-30_dp) then
        c0 = a - fa * (b - a) / (fb - fa)
        if (c0 <= a .or. c0 >= b) c0 = 0.5_dp * (a + b)
      else
        c0 = 0.5_dp * (a + b)
      end if
      call secfun_r(model, ws, c0, omega, dsp, ok)
      if (.not. ok) then; root = 0.0_dp; found = .false.; return; end if
      fc = real(dsp, kind=dp)
      if (fa * fc < 0.0_dp) then   ! root in [a, c0]; update b
        if (last == 2) fa = 0.5_dp * fa   ! b stuck twice: halve fa
        b = c0; fb = fc; last = 2
      else                          ! root in [c0, b]; update a
        if (last == 1) fb = 0.5_dp * fb   ! a stuck twice: halve fb
        a = c0; fa = fc; last = 1
      end if
    end do
    root = 0.5_dp * (a + b)
    call secfun_r(model, ws, root, omega, dsp, ok)
    ! Accept if |secfun| << bracket magnitude.  Poles diverge so |dsp| stays large
    ! after bisection; true roots (evanescent or propagating) have small |dsp|.
    found = ok .and. abs(dsp) < 0.1_dp * max(abs(f1), abs(f2)) + smin
    if (.not. found) root = 0.0_dp
  end subroutine refine_surface_root

  subroutine rootfinder_surface_abs(model, ws, omega, temc, tem, tol, smin, ctem1, ctem2, indx1, indx2)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    real(dp), intent(in) :: omega, temc(3), tem(3), tol, smin
    real(dp), intent(out) :: ctem1, ctem2
    integer, intent(out) :: indx1, indx2
    real(dp) :: c1, c2, c3, a1, a2, a3, dc, c01, c02, f1, f2
    real(dp) :: cc10, cc20, cc30, a10, a20, a30, dcc, c001, c002, f10, f20
    complex(dp) :: dsp
    logical :: ok, recovered_main, recovered_branch
    integer :: extra_main, extra_branch

    recovered_main=.false.;recovered_branch=.false.
    extra_main=0;extra_branch=0
    indx1 = 0; indx2 = 0
    ctem1 = 0.0_dp; ctem2 = 0.0_dp
    if(.not.all(ieee_is_finite([temc,tem,tol,smin])))return
    a1 = tem(1); a2 = tem(2); a3 = tem(3)
    c1 = temc(1); c2 = temc(2); c3 = temc(3)
    dc = abs(c3 - c1)

    do
      if(.not.finite_real(dc))return
      if (dc < tol) then
        if(a2<smin)exit
        ! Width convergence alone cannot reject an unresolved narrow minimum.
        ! Continue only inside the existing bracket and retain the same smin.
        if(.not.all(ieee_is_finite([c1,c2,c3,a1,a2,a3])))exit
        if(extra_main>=64)exit
        c01=.5_dp*(c1+c2);c02=.5_dp*(c2+c3)
        if(c01<=c1.or.c01>=c2.or.c02<=c2.or.c02>=c3)exit
        recovered_main=.true.;extra_main=extra_main+1
      end if
      c01 = 0.5_dp * (c1 + c2)
      call secfun_r(model, ws, c01, omega, dsp, ok)
      if (.not. ok) return
      f1 = abs(dsp)
      if(recovered_main.and..not.finite_real(f1))return
      c02 = 0.5_dp * (c2 + c3)
      call secfun_r(model, ws, c02, omega, dsp, ok)
      if (.not. ok) return
      f2 = abs(dsp)
      if(recovered_main.and..not.finite_real(f2))return

      if (f1 < a2 .and. f2 >= a2) then
        c3 = 0.5_dp * (c2 + c3)
        c2 = 0.5_dp * (c1 + c2)
        a3 = f2
        a2 = f1
      else if (f1 >= a2 .and. f2 < a2) then
        c1 = 0.5_dp * (c2 + c1)
        c2 = 0.5_dp * (c3 + c2)
        a1 = f1
        a2 = f2
      else if (f1 >= a2 .and. f2 >= a2) then
        c1 = 0.5_dp * (c2 + c1)
        c3 = 0.5_dp * (c2 + c3)
        a1 = f1
        a3 = f2
      else
        cc10 = c1; a10 = a1
        cc20 = c01; a20 = f1
        cc30 = c2; a30 = a2
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_r(model, ws, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_r(model, ws, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20
            cc20 = 0.5_dp * (cc10 + cc20)
            a30 = a20
            a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20
            cc20 = 0.5_dp * (cc30 + cc20)
            a10 = a20
            a20 = f20
          else
            cc10 = 0.5_dp * (cc20 + cc10)
            cc30 = 0.5_dp * (cc20 + cc30)
            a10 = f10
            a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx1 = 1
          ctem1 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem1=cc20
        end if

        cc10 = c2; a10 = a2
        cc20 = c02; a20 = f2
        cc30 = c3; a30 = a3
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_r(model, ws, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_r(model, ws, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20
            cc20 = 0.5_dp * (cc10 + cc20)
            a30 = a20
            a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20
            cc20 = 0.5_dp * (cc30 + cc20)
            a10 = a20
            a20 = f20
          else
            cc10 = 0.5_dp * (cc20 + cc10)
            cc30 = 0.5_dp * (cc20 + cc30)
            a10 = f10
            a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx2 = 1
          ctem2 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem2=cc20
        end if
        return
      end if
      dc = abs(c3 - c1)
    end do

    if (a2 < smin) then
      indx1 = 1
      ctem1 = 0.5_dp * (c1 + c3)
      if(recovered_main)ctem1=c2
    end if
  end subroutine rootfinder_surface_abs

  subroutine search_surface_root(model, ws, st, omega, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer :: i, indx1, indx2
    real(dp) :: ctrip(3), ftrip(3), croot, croot2
    complex(dp) :: dsp
    logical :: ok

    do i = 1, st%nccc - 2
      ctrip(1) = st%ccc(i)
      ctrip(2) = st%ccc(i+1)
      ctrip(3) = st%ccc(i+2)
      call secfun_r(model, ws, ctrip(1), omega, dsp, ok)
      if (.not. ok) cycle
      ftrip(1) = abs(dsp)
      call secfun_r(model, ws, ctrip(2), omega, dsp, ok)
      if (.not. ok) cycle
      ftrip(2) = abs(dsp)
      call secfun_r(model, ws, ctrip(3), omega, dsp, ok)
      if (.not. ok) cycle
      ftrip(3) = abs(dsp)
      if (ftrip(2) < ftrip(1) .and. ftrip(2) < ftrip(3)) then
        call rootfinder_surface_abs(model, ws, omega, ctrip, ftrip, tol, smin, croot, croot2, indx1, indx2)
        if (indx1 == 1) call append_root(tol, roots, nroots, croot)
        if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
      end if
    end do
  end subroutine search_surface_root

  subroutine secfun_nr_scalar_reuse(model,ws,n,c,omega,dsp_f,ok)
    ! Only rootfinder_n may use this scalar interface. A cache hit deliberately
    ! does not update ws; callers of the public secfun_nr keep its old contract.
    type(hvsr_model),intent(in)::model
    type(hgrt_workspace),intent(inout)::ws
    integer,intent(in)::n
    real(dp),intent(in)::c,omega
    complex(dp),intent(out)::dsp_f
    logical,intent(out)::ok
    integer(int64)::key
    integer::i,slot,j
    complex(dp)::value
    logical::valid_value,eligible

    if(.not.reuse_active)then
      call secfun_nr(model,ws,n,c,omega,dsp_f,ok)
      return
    end if
    reuse_requests=reuse_requests+1
    eligible=reuse_enabled.and.finite_real(c).and.finite_real(omega)
    eligible=eligible.and.c>0._dp.and.n>=1.and.n<model%nly
    eligible=eligible.and.model%nly==reuse_nly.and.transfer(omega,0_int64)==reuse_omega
    slot=0
    if(eligible)then
      key=transfer(c,0_int64)
      do i=1,reuse_used
        if(reuse_keys(i)==key)then
          slot=i
          if(reuse_valid(n,slot))then
            dsp_f=reuse_values(n,slot);ok=.true.
            reuse_hits=reuse_hits+1
            return
          end if
          exit
        end if
      end do
    end if
    reuse_misses=reuse_misses+1
    call secfun_nr(model,ws,n,c,omega,dsp_f,ok)
    if(.not.eligible.or..not.ok)return
    if(.not.finite_real(real(dsp_f,dp)).or..not.finite_real(aimag(dsp_f)))return
    if(slot==0)then
      slot=reuse_next
      reuse_next=mod(reuse_next,reuse_capacity)+1
      reuse_used=min(reuse_capacity,reuse_used+1)
    end if
    reuse_keys(slot)=key;reuse_valid(:,slot)=.false.
    reuse_values(n,slot)=dsp_f;reuse_valid(n,slot)=.true.
    reuse_fills=reuse_fills+1
    do j=1,model%nly-1
      if(j==n)cycle
      call secfun_nr_ws(model,ws,j,value,valid_value)
      reuse_extra_values=reuse_extra_values+1
      if(valid_value.and.finite_real(real(value,dp)).and.finite_real(aimag(value)))then
        reuse_values(j,slot)=value;reuse_valid(j,slot)=.true.
      end if
    end do
  end subroutine secfun_nr_scalar_reuse

  subroutine rootfinder_n(model, ws, n, omega, ctem, temp, tol, smin, ctem1, ctem2, indx1, indx2)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    integer, intent(in) :: n
    real(dp), intent(in) :: omega, ctem(3), temp(3), tol, smin
    real(dp), intent(out) :: ctem1, ctem2
    integer, intent(out) :: indx1, indx2
    real(dp) :: c1, c2, c3, a1, a2, a3, dc, c01, c02, f1, f2
    real(dp) :: cc10, cc20, cc30, a10, a20, a30, dcc, c001, c002, f10, f20
    complex(dp) :: dsp
    logical :: ok, recovered_main, recovered_branch
    integer :: extra_main, extra_branch

    recovered_main=.false.;recovered_branch=.false.
    extra_main=0;extra_branch=0
    indx1 = 0; indx2 = 0
    ctem1 = 0.0_dp; ctem2 = 0.0_dp
    if(.not.all(ieee_is_finite([ctem,temp,tol,smin])))return
    a1 = temp(1); a2 = temp(2); a3 = temp(3)
    c1 = ctem(1); c2 = ctem(2); c3 = ctem(3)
    dc = abs(c3 - c1)

    do
      if(.not.finite_real(dc))return
      if (dc < tol) then
        if(a2<smin)exit
        ! Width convergence alone cannot reject an unresolved narrow minimum.
        ! Continue only inside the existing bracket and retain the same smin.
        if(.not.all(ieee_is_finite([c1,c2,c3,a1,a2,a3])))exit
        if(extra_main>=64)exit
        c01=.5_dp*(c1+c2);c02=.5_dp*(c2+c3)
        if(c01<=c1.or.c01>=c2.or.c02<=c2.or.c02>=c3)exit
        recovered_main=.true.;extra_main=extra_main+1
      end if
      c01 = 0.5_dp * (c1 + c2)
      call secfun_nr_scalar_reuse(model, ws, n, c01, omega, dsp, ok)
      if (.not. ok) return
      f1 = abs(dsp)
      if(recovered_main.and..not.finite_real(f1))return
      c02 = 0.5_dp * (c2 + c3)
      call secfun_nr_scalar_reuse(model, ws, n, c02, omega, dsp, ok)
      if (.not. ok) return
      f2 = abs(dsp)
      if(recovered_main.and..not.finite_real(f2))return

      if (f1 < a2 .and. f2 >= a2) then
        c3 = 0.5_dp * (c2 + c3)
        c2 = 0.5_dp * (c1 + c2)
        a3 = f2
        a2 = f1
      else if (f1 >= a2 .and. f2 < a2) then
        c1 = 0.5_dp * (c2 + c1)
        c2 = 0.5_dp * (c3 + c2)
        a1 = f1
        a2 = f2
      else if (f1 >= a2 .and. f2 >= a2) then
        c1 = 0.5_dp * (c2 + c1)
        c3 = 0.5_dp * (c2 + c3)
        a1 = f1
        a3 = f2
      else
        cc10 = c1; a10 = a1
        cc20 = c01; a20 = f1
        cc30 = c2; a30 = a2
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_nr_scalar_reuse(model, ws, n, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_nr_scalar_reuse(model, ws, n, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20
            cc20 = 0.5_dp * (cc10 + cc20)
            a30 = a20
            a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20
            cc20 = 0.5_dp * (cc30 + cc20)
            a10 = a20
            a20 = f20
          else
            cc10 = 0.5_dp * (cc20 + cc10)
            cc30 = 0.5_dp * (cc20 + cc30)
            a10 = f10
            a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx1 = 1
          ctem1 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem1=cc20
        end if

        cc10 = c2; a10 = a2
        cc20 = c02; a20 = f2
        cc30 = c3; a30 = a3
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_nr_scalar_reuse(model, ws, n, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_nr_scalar_reuse(model, ws, n, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20
            cc20 = 0.5_dp * (cc10 + cc20)
            a30 = a20
            a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20
            cc20 = 0.5_dp * (cc30 + cc20)
            a10 = a20
            a20 = f20
          else
            cc10 = 0.5_dp * (cc20 + cc10)
            cc30 = 0.5_dp * (cc20 + cc30)
            a10 = f10
            a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx2 = 1
          ctem2 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem2=cc20
        end if
        return
      end if
      dc = abs(c3 - c1)
    end do

    if (a2 < smin) then
      indx1 = 1
      ctem1 = 0.5_dp * (c1 + c3)
      if(recovered_main)ctem1=c2
    end if
  end subroutine rootfinder_n

  subroutine search_interface_roots(model, ws, st, omega, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer :: i, j, n, sign, ntemp, indx1, indx2
    real(dp) :: c1, c2, c3, temp(3), ctemp(3), ctem1, ctem2
    complex(dp) :: dsp
    logical :: ok

    do i = 1, st%nccc - 2
      c1 = st%ccc(i)
      c2 = st%ccc(i+1)
      c3 = st%ccc(i+2)
      ntemp = 0
      do j = 1, model%nly - 1
        n = st%indent(j)
        if (model%vs(n) > c1) cycle
        ctemp(1) = c1
        call secfun_nr(model, ws, n, ctemp(1), omega, dsp, ok)
        if (.not. ok) cycle
        temp(1) = abs(dsp)
        ctemp(2) = c2
        call secfun_nr(model, ws, n, ctemp(2), omega, dsp, ok)
        if (.not. ok) cycle
        temp(2) = abs(dsp)
        ctemp(3) = c3
        call secfun_nr(model, ws, n, ctemp(3), omega, dsp, ok)
        if (.not. ok) cycle
        temp(3) = abs(dsp)

        sign = 0
        if (temp(2) < temp(1) .and. temp(2) < temp(3)) then
          call rootfinder_n(model, ws, n, omega, ctemp, temp, tol, smin, ctem1, ctem2, indx1, indx2)
          if (indx1 == 1) then
            call append_root(tol, roots, nroots, ctem1)
            sign = sign + 1
          end if
          if (indx2 == 1) then
            call append_root(tol, roots, nroots, ctem2)
            sign = sign + 1
          end if
        end if
        ntemp = ntemp + sign
        if (ntemp >= 3) exit
      end do
    end do
  end subroutine search_interface_roots

  subroutine add_critical_side_points(model,love,cpts,npts)
    ! An invalid/degenerate material-speed point cannot serve as the left or
    ! right member of a three-valid-point extremum window. Supply three interior
    ! points on each adjacent coarse-grid side (two local bisection levels).
    ! These are discovery samples, not roots or a completeness guarantee.
    type(hvsr_model),intent(in)::model
    logical,intent(in)::love
    real(dp),intent(inout)::cpts(:)
    integer,intent(inout)::npts
    real(dp)::critical(2*model%nly),v,x,edge,spacing
    integer::noriginal,ncritical,nkind,layer,kind,j,k,lo,hi,mid,idx,side,nout,i
    logical::duplicate,on_grid
    noriginal=npts
    if(noriginal<2)return
    ncritical=0;nkind=2
    if(love)nkind=1
    do layer=1,model%nly
      do kind=1,nkind
        v=model%vs(layer)
        if(kind==2)v=model%vp(layer)
        if(.not.finite_real(v))error stop 'Nonfinite critical scan speed'
        if(v<cpts(1).or.v>cpts(noriginal))cycle
        duplicate=.false.
        do j=1,ncritical
          if(abs(v-critical(j))<=32*epsilon(1._dp)*max(1._dp,abs(v)))duplicate=.true.
        end do
        if(duplicate)cycle
        ncritical=ncritical+1;critical(ncritical)=v
      end do
    end do
    do j=1,ncritical
      v=critical(j)
      ! First original coarse coordinate >= v; appended points do not change
      ! this immutable search domain until the final sort.
      lo=1;hi=noriginal
      do while(lo<hi)
        mid=lo+(hi-lo)/2
        if(cpts(mid)<v)then
          lo=mid+1
        else
          hi=mid
        end if
      end do
      idx=lo
      spacing=32*epsilon(1._dp)*max(1._dp,abs(v))
      on_grid=abs(cpts(idx)-v)<=spacing
      if(on_grid)v=cpts(idx)
      ! Do not introduce the critical point itself: its degenerate closure can
      ! destroy an existing sign bracket or replace a valid neighboring minimum.
      do side=1,2
        if(side==1)then
          if(idx<=1)cycle
          edge=cpts(idx-1)
        else
          if(on_grid)then
            if(idx>=noriginal)cycle
            edge=cpts(idx+1)
          else
            edge=cpts(idx)
          end if
        end if
        do k=1,3
          x=v+(edge-v)*real(k,dp)/4._dp
          if(.not.finite_real(x))error stop 'Nonfinite critical side scan point'
          if(x<=min(v,edge).or.x>=max(v,edge))cycle
          if(npts>=size(cpts))error stop 'Critical side scan capacity exhausted'
          npts=npts+1;cpts(npts)=x
        end do
      end do
    end do
    call sort_real(cpts,npts)
    nout=0
    do i=1,npts
      if(nout>0)then
        spacing=32*epsilon(1._dp)*max(1._dp,abs(cpts(i)),abs(cpts(nout)))
        if(cpts(i)-cpts(nout)<=spacing)cycle
      end if
      nout=nout+1;cpts(nout)=cpts(i)
    end do
    npts=nout
  end subroutine add_critical_side_points


  subroutine mark_local_refinement(model,c,v,branch_lo,mark)
    ! Unified heuristic; it is not a completeness theorem. The global2 mode
    ! remains the reference fallback and all physical acceptance is unchanged.
    type(hvsr_model),intent(in)::model
    real(dp),intent(in)::c(:),v(0:,:),branch_lo
    logical,intent(out)::mark(:)
    logical::raw(size(mark))
    real(dp)::scale,interp,critical,pad
    integer::i,j,k,n
    n=size(c);raw=.false.
    raw(1:min(2,n-1))=.true.;raw(max(1,n-2):n-1)=.true.
    do i=1,n-1
      if(v(0,i)*v(0,i+1)<0)raw(i)=.true.
      if(any(v(1:,i)>=1.e29_dp).or.any(v(1:,i+1)>=1.e29_dp))raw(i)=.true.
      if(.not.all(ieee_is_finite(v(:,i:i+1))))raw(i)=.true.
      if(c(i+1)>=branch_lo)raw(i)=.true.
      do j=1,model%nly
        do k=1,2
          critical=model%vs(j)
          if(k==2)critical=model%vp(j)
          pad=1.e-3_dp*critical
          if(c(i)<=critical+pad.and.c(i+1)>=critical-pad)raw(i)=.true.
        end do
      end do
    end do
    do i=2,n-1
      if(c(i+1)<=c(i-1))then
        raw(i-1:i)=.true.;cycle
      end if
      do j=1,size(v,1)-1
        if(any(v(j,i-1:i+1)>=1.e29_dp))cycle
        if(.not.all(ieee_is_finite(v(j,i-1:i+1))))cycle
        scale=max(maxval(abs(v(j,i-1:i+1))),tiny(1._dp))
        interp=v(j,i-1)+(v(j,i+1)-v(j,i-1))*(c(i)-c(i-1))/(c(i+1)-c(i-1))
        if(abs(v(j,i)-interp)>0.05_dp*scale)raw(i-1:i)=.true.
        if((v(j,i)<v(j,i-1).and.v(j,i)<v(j,i+1)).or. &
           (v(j,i)>v(j,i-1).and.v(j,i)>v(j,i+1)))raw(i-1:i)=.true.
      end do
    end do
    mark=raw
    do i=1,n-1
      if(raw(i))mark(max(1,i-2):min(n-1,i+2))=.true.
    end do
  end subroutine mark_local_refinement

  subroutine scan_roots_rayleigh(model, ws, st, omega, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer, parameter :: np_max = (MAX_SCAN_POINTS + 5000)*4
    integer, parameter :: nl_max = 64   ! generous upper bound on nly-1
    integer, parameter :: n_branch = 80 ! supplementary points near vs_halfspace
    integer :: i, j, n, npts, indx1, indx2, nly_m1, iw, iw_prev, iw_pprev
    integer :: nbr, kb, n_initial, k_lo_f, k_hi_f, k_pass, ibis, n_mid_count
    integer :: full_scan_points, diagnostic_status
    character(len=8) :: scan_diagnostic
    integer :: uniform_pass, probe_pass
    integer :: ncached, ic, ip, np_global, nout, alloc_status
    integer, allocatable :: probe_map(:), probe_pos(:)
    real(dp), allocatable :: first_grid(:), probe_values(:,:)
    logical, allocatable :: refine_interval(:)
    logical :: adaptive_scan
    character(len=16) :: refinement_mode
    real(dp) :: cmin, cmax, c_cur, dc_init, dc_try, app0, delta_branch, c_extra
    real(dp) :: nc_a2, nc_b2, cl2, cr2, cm2, dc5
    real(dp), allocatable :: cpts(:)
    real(dp) :: fre_prev, fre_cur, fab_pprev, fab_prev, fab_cur
    real(dp) :: cpt_pprev, cpt_prev
    real(dp) :: fab_nr_w(nl_max, 3)    ! 3-slot rolling window for per-layer |secfun|
    real(dp) :: cvals(3), fvals(3), croot1, croot2, y1, y2
    real(dp) :: xi_q_w(0:nl_max,3)
    logical :: xi_safe_w(0:nl_max,3)
    complex(dp) :: dsp
    logical :: ok, found

    allocate(cpts(np_max))
    refinement_mode=''
    call get_environment_variable('GRTM_SW_REFINEMENT',refinement_mode)
    probe_pass=2
    if(trim(refinement_mode)=='adaptive_first')probe_pass=1
    adaptive_scan=(trim(refinement_mode)=='adaptive' .or. &
      trim(refinement_mode)=='adaptive_first') .and. model%xi_mode==0
    if(adaptive_scan)then
      allocate(first_grid(np_max),stat=alloc_status)
      if(alloc_status/=0)error stop 'Adaptive first-grid allocation failed'
    end if
    cmin = max(0.80_dp * st%v(1), st%v(1) - 0.1_dp)
    cmax = model%vs(model%nly)

    ! Build adaptive sample list: step governed by n_cf so |Δn_cf| ≤ 0.3 per interval.
    ! 0.3 (down from 0.5) ensures the 3-slot extremum detector can see narrow LVZ-trapped
    ! roots whose |D(c)| minimum falls between coarser sample points.
    ! dc_init is computed once; each step restarts from dc_init so dc recovers after cutoffs.
    npts = 0
    c_cur = cmin
    dc_init = (cmax - cmin) / max(2.0_dp, n_cf(model, cmax, omega) + 2.0_dp)
    do while (npts < np_max)
      npts = npts + 1
      cpts(npts) = c_cur
      if (c_cur >= cmax - 1.0e-12_dp * (cmax - cmin)) exit
      app0   = n_cf(model, c_cur, omega)
      dc_try = min(dc_init, cmax - c_cur)
      do while (dc_try > 1.0e-10_dp * (cmax - cmin))
        if (abs(n_cf(model, c_cur + dc_try, omega) - app0) <= 0.3_dp) exit
        dc_try = dc_try * 0.618_dp
      end do
      c_cur = c_cur + dc_try
      if (c_cur > cmax) c_cur = cmax
    end do
    if(cpts(npts)<cmax-1e-12_dp*(cmax-cmin))error stop 'Adaptive scan stopped before upper boundary'

    ! Integer-crossing refinement: for every adaptive interval [cpts(i), cpts(i+1)]
    ! where n_cf crosses an integer value k, bisect to locate c_cross (n_cf = k) and
    ! plant 5 sample points symmetrically around it.  Rayleigh roots always sit just
    ! below n_cf = integer, so the sign-change detector is guaranteed to bracket them
    ! once the surrounding interval is narrowed to (c_hi - c_lo) / 8.
    n_initial = npts
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf(model, cpts(1), omega)
    do i = 1, n_initial - 1
      if (npts + 5 > np_max)error stop 'Scan workspace exhausted during integer refinement'
      nc_a2 = nc_b2
      nc_b2 = n_cf(model, cpts(i + 1), omega)
      k_lo_f = floor(nc_a2)
      k_hi_f = floor(nc_b2)
      do k_pass = k_lo_f + 1, k_hi_f
        if (npts + 5 > np_max)error stop 'Scan workspace exhausted during integer refinement'
        cl2 = cpts(i); cr2 = cpts(i + 1)
        do ibis = 1, 30
          cm2 = 0.5_dp * (cl2 + cr2)
          if (n_cf(model, cm2, omega) < real(k_pass, dp)) then
            cl2 = cm2
          else
            cr2 = cm2
          end if
        end do
        cm2 = 0.5_dp * (cl2 + cr2)
        dc5 = (cpts(i + 1) - cpts(i)) * 0.125_dp
        cpts(npts + 1) = max(cpts(i),     cm2 - 2.0_dp * dc5)
        cpts(npts + 2) = max(cpts(i),     cm2 -          dc5)
        cpts(npts + 3) =                  cm2
        cpts(npts + 4) = min(cpts(i + 1), cm2 +          dc5)
        cpts(npts + 5) = min(cpts(i + 1), cm2 + 2.0_dp * dc5)
        npts = npts + 5
      end do
    end do
    if (npts > n_initial) call sort_real(cpts, npts)

    ! Midpoint fill: any interval with |Δn_cf| > 0.05 gets a c-space midpoint.
    ! Catches LVZ-trapped modes (n_cf ≈ 0.84–0.96) that do not sit near an integer
    ! crossing, so the sign-change / 3-slot extremum detector finds a tight bracket.
    n_initial = npts
    n_mid_count = 0
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf(model, cpts(1), omega)
    do i = 1, n_initial - 1
      if (npts + 1 > np_max)error stop 'Scan workspace exhausted during midpoint refinement'
      nc_a2 = nc_b2
      nc_b2 = n_cf(model, cpts(i + 1), omega)
      if (abs(nc_b2 - nc_a2) > 0.05_dp) then
        cpts(npts + 1) = 0.5_dp * (cpts(i) + cpts(i + 1))
        npts = npts + 1
        n_mid_count = n_mid_count + 1
      end if
    end do
    if (n_mid_count > 0) call sort_real(cpts, npts)

    ! Supplementary dense scan near vs_halfspace: D(c) is flat close to the branch
    ! point so the 3-slot extremum detector misses near-cutoff modes whose roots lie
    ! within a thin margin of cmax.  Add n_branch uniform points in [cmax-delta, cmax).
    delta_branch = min(0.5_dp * (cmax - cmin) / max(1.0_dp, n_cf(model, cmax, omega) + 1.0_dp), &
                       0.05_dp)
    nbr = 0
    do kb = 1, n_branch
      if (npts + nbr >= np_max)error stop 'Scan workspace exhausted during branch refinement'
      c_extra = cmax - delta_branch * real(n_branch - kb + 1, dp) / real(n_branch, dp)
      if (c_extra > cmin + 1.0e-10_dp * (cmax - cmin)) then
        nbr = nbr + 1
        cpts(npts + nbr) = c_extra
      end if
    end do
    npts = npts + nbr
    if (nbr > 0) call sort_real(cpts, npts)

    ! c_interval supplies physically important candidate velocities (not just
    ! a request for a denser uniform grid).  Merge them into the same ordered
    ! list so each unique velocity is propagated exactly once below.
    call merge_scan_points(cpts, npts, st%ccc, st%nccc, max(tol, 10.0_dp * model%tolmin))
    call add_critical_side_points(model,.false.,cpts,npts)
    do uniform_pass=1,2
      if(adaptive_scan .and. uniform_pass==probe_pass)then
        ncached=npts
        first_grid(1:ncached)=cpts(1:ncached)
      end if
      n_initial=npts
      do i=1,n_initial-1
        if(cpts(i+1)-cpts(i)<=32*epsilon(1._dp)*max(1._dp,abs(cpts(i))))cycle
        if(npts>=np_max)error stop 'Supplemental scan capacity exhausted'
        npts=npts+1;cpts(npts)=(cpts(i)+cpts(i+1))*.5_dp
      end do
      call sort_real(cpts,npts)
    end do


    ! WKB supplies only an initial search estimate, never a completeness claim.
    ! The caller expands this range after physical acceptance when necessary.
    full_scan_points=npts
    if (model%search_budget_r > 0) then
      do i = 1, npts
        if (n_cf(model, cpts(i), omega) > real(model%search_budget_r, dp) + 1.0_dp) then
          npts = min(npts,i+2); exit
        end if
      end do
    end if


    ! Keep the global2 coordinates and budget boundary unchanged. Probe the
    ! global1 subset (adaptive), or the original merged grid (adaptive_first).
    ! Marked probe intervals retain every original global2 descendant.
    ! All arrays belong to this frequency task; no cross-thread cache is used.
    if(adaptive_scan .and. npts>=3)then
      np_global=npts
      allocate(probe_map(npts),probe_pos(npts),stat=alloc_status)
      if(alloc_status/=0)error stop 'Adaptive point-map allocation failed'
      probe_map=0
      ic=1;ip=0
      do i=1,npts
        do while(ic<ncached)
          if(first_grid(ic)>=cpts(i))exit
          ic=ic+1
        end do
        if(first_grid(ic)==cpts(i) .or. i==1 .or. i==npts)then
          ip=ip+1;probe_map(i)=ip;probe_pos(ip)=i
        end if
      end do
      ncached=ip
      allocate(probe_values(0:model%nly,ncached),refine_interval(ncached-1),stat=alloc_status)
      if(alloc_status/=0)error stop 'Adaptive probe-cache allocation failed'
      do ip=1,ncached
        call secfun_r(model, ws, cpts(probe_pos(ip)), omega, dsp, ok)
        if(ok)then
          probe_values(0,ip)=real(dsp,dp);probe_values(1,ip)=abs(dsp)
        else
          probe_values(0,ip)=0;probe_values(1,ip)=1.e30_dp
        end if
        do j=1,model%nly-1
          call secfun_nr_ws(model, ws, st%indent(j), dsp, ok)
          probe_values(j+1,ip)=merge(abs(dsp),1.e30_dp,ok)
        end do
      end do
      call mark_local_refinement(model,cpts(probe_pos(1:ncached)),probe_values, &
        cmax-delta_branch,refine_interval)
      nout=0;ip=1
      do i=1,np_global
        if(probe_map(i)>0)ip=probe_map(i)
        if(probe_map(i)==0)then
          if(.not.refine_interval(min(ip,ncached-1)))cycle
        end if
        nout=nout+1;cpts(nout)=cpts(i);probe_map(nout)=probe_map(i)
      end do
      npts=nout
    else
      adaptive_scan=.false.
    end if

    scan_diagnostic=''
    call get_environment_variable('GRTM_SW_SEARCH_DIAGNOSTIC',scan_diagnostic,status=diagnostic_status)
    if(trim(scan_diagnostic)=='1')then
      !$OMP CRITICAL(grtm_search_diagnostic)
      if(adaptive_scan)write(*,*) 'GRTM_ADAPT R f,full2_full,full2_bounded,probe_count,retained:', &
        omega/(2*PI),full_scan_points,np_global,ncached,npts
      write(*,*) 'GRTM_SCAN R f,budget,npts,full_npts:',omega/(2*PI),model%search_budget_r,npts,full_scan_points
      !$OMP END CRITICAL(grtm_search_diagnostic)
    end if

    ! Streaming single-pass: call grtc_psv once per c-point via secfun_r, then extract
    ! per-layer values using the already-populated workspace (secfun_nr_ws).
    ! Sign-change and extremum detection are interleaved using a 3-slot rolling window
    ! for the per-layer |secfun| values, avoiding any large 2D heap allocation.

    xi_q_w = 0.0_dp
    xi_safe_w = .false.
    nly_m1 = model%nly - 1
    if(nly_m1>nl_max)error stop 'Interface scan workspace exhausted'
    if (npts < 2) return

    ! Seed the window with point 1
    if(adaptive_scan)then
      ic=probe_map(1)
    else
      ic=0
    end if
    if(ic>0)then
      fre_prev=probe_values(0,ic);fab_prev=probe_values(1,ic)
      fab_nr_w(1:nly_m1,1)=probe_values(2:model%nly,ic)
    else
    call secfun_r(model, ws, cpts(1), omega, dsp, ok)
    if (ok) then; fre_prev = real(dsp,dp); fab_prev = abs(dsp)
    else;         fre_prev = 0.0_dp;       fab_prev = 1.0e30_dp; end if
    fab_pprev = 1.0e30_dp   ! no i-2 exists yet
    do j = 1, nly_m1
      call secfun_nr_ws(model, ws, st%indent(j), dsp, ok)
      fab_nr_w(j, 1) = merge(abs(dsp), 1.0e30_dp, ok)
    end do
    end if
    fab_pprev=1.e30_dp
    if (model%xi_mode /= 0) &
      call xi_grid_values(model, ws, omega, st%indent, nly_m1, xi_q_w(:,1), xi_safe_w(:,1))
    cpt_prev = cpts(1); cpt_pprev = cpts(1)

    ! Main streaming loop from point 2 to npts
    do i = 2, npts
      iw      = mod(i-1, 3) + 1  ! slot for current point i
      iw_prev = mod(i-2, 3) + 1  ! slot for point i-1

      if(adaptive_scan)then
        ic=probe_map(i)
      else
        ic=0
      end if
      if(ic>0)then
        fre_cur=probe_values(0,ic);fab_cur=probe_values(1,ic)
        fab_nr_w(1:nly_m1,iw)=probe_values(2:model%nly,ic)
      else
      call secfun_r(model, ws, cpts(i), omega, dsp, ok)
      if (ok) then; fre_cur = real(dsp,dp); fab_cur = abs(dsp)
      else;         fre_cur = 0.0_dp;       fab_cur = 1.0e30_dp; end if

      ! Per-layer values from already-populated workspace (one grtc_psv per point)
      do j = 1, nly_m1
        call secfun_nr_ws(model, ws, st%indent(j), dsp, ok)
        fab_nr_w(j, iw) = merge(abs(dsp), 1.0e30_dp, ok)
      end do
      end if

      if (model%xi_mode /= 0) &
        call xi_grid_values(model, ws, omega, st%indent, nly_m1, xi_q_w(:,iw), xi_safe_w(:,iw))

      ! Sign-change between i-1 and i
      if (fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
        y1 = fre_prev; y2 = fre_cur
        if (y1 * y2 < 0.0_dp) then
          call refine_surface_root(model, ws, omega, cpt_prev, cpts(i), y1, y2, &
               tol, smin, croot1, found)
          if (found) call append_root(tol, roots, nroots, croot1)
        end if
      end if

      ! Global and per-layer extremum at i-1 (requires 3 valid consecutive points)
      if (i >= 3) then
        iw_pprev = mod(i-3, 3) + 1  ! slot for point i-2

        if (fab_pprev < 1.0e29_dp .and. fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
          if (fab_prev < fab_pprev .and. fab_prev < fab_cur) then
            cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
            fvals(1) = fab_pprev;  fvals(2) = fab_prev; fvals(3) = fab_cur
            if (model%xi_mode == 2) then
              call refine_rayleigh_window(model, ws, 0, omega, cvals, fvals, &
                   xi_q_w(0,[iw_pprev,iw_prev,iw]), xi_safe_w(0,[iw_pprev,iw_prev,iw]), &
                   tol, smin, croot1, croot2, indx1, indx2)
            else
              call rootfinder_surface_abs(model, ws, omega, cvals, fvals, tol, smin, &
                   croot1, croot2, indx1, indx2)
            end if
            if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
            if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
          end if
        end if

        do j = 1, nly_m1
          if (fab_nr_w(j,iw_pprev) < 1.0e29_dp .and. fab_nr_w(j,iw_prev) < 1.0e29_dp .and. &
              fab_nr_w(j,iw)       < 1.0e29_dp) then
            if (fab_nr_w(j,iw_prev) < fab_nr_w(j,iw_pprev) .and. &
                fab_nr_w(j,iw_prev) < fab_nr_w(j,iw)) then
              n = st%indent(j)
              cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
              fvals(1) = fab_nr_w(j,iw_pprev); fvals(2) = fab_nr_w(j,iw_prev); fvals(3) = fab_nr_w(j,iw)
              if (model%xi_mode == 2) then
                call refine_rayleigh_window(model, ws, n, omega, cvals, fvals, &
                     xi_q_w(j,[iw_pprev,iw_prev,iw]), xi_safe_w(j,[iw_pprev,iw_prev,iw]), &
                     tol, smin, croot1, croot2, indx1, indx2)
              else
                call rootfinder_n(model, ws, n, omega, cvals, fvals, tol, smin, croot1, croot2, indx1, indx2)
              end if
              if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
              if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
            end if
          end if
        end do
      end if

      ! Slide window
      fab_pprev = fab_prev; fab_prev = fab_cur
      fre_prev  = fre_cur
      cpt_pprev = cpt_prev; cpt_prev = cpts(i)
    end do
  end subroutine scan_roots_rayleigh

  subroutine append_root(tol, roots, nroots, value)
    real(dp), intent(in) :: tol
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    real(dp), intent(in) :: value
    integer :: i
    if (.not. finite_real(value) .or. value <= 0.0_dp) return
    do i = 1, nroots
      if (abs(roots(i) - value) < max(4._dp*tol,64._dp*epsilon(value)*max(1._dp,abs(value)))) return
    end do
    if (nroots < size(roots)) then
      nroots = nroots + 1
      roots(nroots) = value
    else
      root_capacity_exhausted = .true.
    end if
  end subroutine append_root

  subroutine finalize_roots(model, st, tol, roots, nroots, modecutoff)
    type(hvsr_model), intent(in) :: model
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: tol
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer, intent(in) :: modecutoff
    real(dp), allocatable :: tmp(:)
    integer :: i, j, n
    logical :: is_branch

    if (nroots <= 0) return
    call sort_real(roots, nroots)
    allocate(tmp(size(roots)))
    n = 0
    do i = 1, nroots
      if (i > 1) then
        if (abs(roots(i) - roots(i-1)) < 4.0_dp * tol) cycle
      end if
      is_branch = .false.
      do j = 1, st%jj
        if (abs(roots(i) - st%v(j)) < 4.0_dp * tol) then
          is_branch = .true.
          exit
        end if
      end do
      if (is_branch) cycle
      if (abs(roots(i)) < 4.0_dp * tol) cycle
      n = n + 1
      tmp(n) = roots(i)
    end do
    if (modecutoff > 0) n = min(n, modecutoff)
    roots = 0.0_dp
    if (n > 0) roots(1:n) = tmp(1:n)
    nroots = n
    deallocate(tmp)
  end subroutine finalize_roots

  ! Phase 2 helper: narrow-window adaptive scan over [c_lo, c_hi].
  ! Identical streaming machinery to dense_rescan_roots but restricted to the given
  ! velocity range with a tighter |Δn_cf| ≤ 0.1 step budget (vs 0.3 globally).
  ! No n_branch supplementary band or modecutoff truncation — caller handles those.
  subroutine dense_rescan_roots_range(model, ws, st, omega, c_lo, c_hi, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, c_lo, c_hi, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer :: np_max
    integer, parameter :: nl_max = 64
    integer :: i, j, n, npts, indx1, indx2, nly_m1, iw, iw_prev, iw_pprev
    integer :: n_initial, k_lo_f, k_hi_f, k_pass, ibis, n_mid_count
    real(dp) :: c_cur, dc_init, dc_try, app0
    real(dp) :: nc_a2, nc_b2, cl2, cr2, cm2, dc5
    real(dp), allocatable :: cpts(:)
    real(dp) :: fre_prev, fre_cur, fab_pprev, fab_prev, fab_cur
    real(dp) :: cpt_pprev, cpt_prev
    real(dp) :: fab_nr_w(nl_max, 3)
    real(dp) :: cvals(3), fvals(3), croot1, croot2, y1, y2
    real(dp) :: xi_q_w(0:nl_max,3)
    logical :: xi_safe_w(0:nl_max,3)
    complex(dp) :: dsp
    logical :: ok, found

    if (c_hi <= c_lo + 1.0e-12_dp * max(1.0_dp, abs(c_hi))) return

    ! Adaptive scan within [c_lo, c_hi]: step kept so |Δn_cf| ≤ 0.1.
    nc_a2=abs(n_cf(model,c_hi,omega)-n_cf(model,c_lo,omega))
    if(.not.finite_real(nc_a2))error stop 'Nonfinite WKB span in dense scan'
    if(nc_a2>real(huge(np_max)/200-2,dp))error stop 'Dense scan capacity integer overflow'
    np_max=max(2000,200*(ceiling(nc_a2)+1))
    allocate(cpts(np_max))
    npts = 0
    c_cur = c_lo
    dc_init = (c_hi - c_lo) / max(2.0_dp, &
              (n_cf(model, c_hi, omega) - n_cf(model, c_lo, omega)) * 10.0_dp + 4.0_dp)
    dc_init = max(dc_init, 1.0e-8_dp * (c_hi - c_lo))
    do while (npts < np_max)
      npts = npts + 1
      cpts(npts) = c_cur
      if (c_cur >= c_hi - 1.0e-12_dp * (c_hi - c_lo)) exit
      app0   = n_cf(model, c_cur, omega)
      dc_try = min(dc_init, c_hi - c_cur)
      do while (dc_try > 1.0e-10_dp * (c_hi - c_lo))
        if (abs(n_cf(model, c_cur + dc_try, omega) - app0) <= 0.1_dp) exit
        dc_try = dc_try * 0.618_dp
      end do
      c_cur = c_cur + dc_try
      if (c_cur > c_hi) c_cur = c_hi
    end do
    if(cpts(npts)<c_hi-1e-12_dp*(c_hi-c_lo))error stop 'Dense scan stopped before upper boundary'

    ! Integer-crossing refinement.
    n_initial = npts
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf(model, cpts(1), omega)
    do i = 1, n_initial - 1
      nc_a2 = nc_b2
      nc_b2 = n_cf(model, cpts(i + 1), omega)
      k_lo_f = floor(nc_a2)
      k_hi_f = floor(nc_b2)
      do k_pass = k_lo_f + 1, k_hi_f
        if (npts + 5 > np_max)error stop 'Scan workspace exhausted during integer refinement'
        cl2 = cpts(i); cr2 = cpts(i + 1)
        do ibis = 1, 30
          cm2 = 0.5_dp * (cl2 + cr2)
          if (n_cf(model, cm2, omega) < real(k_pass, dp)) then
            cl2 = cm2
          else
            cr2 = cm2
          end if
        end do
        cm2 = 0.5_dp * (cl2 + cr2)
        dc5 = (cpts(i + 1) - cpts(i)) * 0.125_dp
        cpts(npts + 1) = max(cpts(i),     cm2 - 2.0_dp * dc5)
        cpts(npts + 2) = max(cpts(i),     cm2 -          dc5)
        cpts(npts + 3) =                  cm2
        cpts(npts + 4) = min(cpts(i + 1), cm2 +          dc5)
        cpts(npts + 5) = min(cpts(i + 1), cm2 + 2.0_dp * dc5)
        npts = npts + 5
      end do
    end do
    if (npts > n_initial) call sort_real(cpts, npts)

    ! Midpoint fill: tighter threshold (0.02) than global scan (0.05).
    n_initial = npts
    n_mid_count = 0
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf(model, cpts(1), omega)
    do i = 1, n_initial - 1
      nc_a2 = nc_b2
      nc_b2 = n_cf(model, cpts(i + 1), omega)
      if (abs(nc_b2 - nc_a2) > 0.02_dp) then
        if (npts + 1 > np_max)error stop 'Dense scan workspace exhausted during midpoint refinement'
        cpts(npts + 1) = 0.5_dp * (cpts(i) + cpts(i + 1))
        npts = npts + 1
        n_mid_count = n_mid_count + 1
      end if
    end do
    if (n_mid_count > 0) call sort_real(cpts, npts)

    ! Streaming sign-change + 3-slot-extremum detector (same as dense_rescan_roots).
    xi_q_w = 0.0_dp
    xi_safe_w = .false.
    nly_m1 = model%nly - 1
    if(nly_m1>nl_max)error stop 'Interface scan workspace exhausted'
    if (npts < 2) return

    call secfun_r(model, ws, cpts(1), omega, dsp, ok)
    if (ok) then; fre_prev = real(dsp,dp); fab_prev = abs(dsp)
    else;         fre_prev = 0.0_dp;       fab_prev = 1.0e30_dp; end if
    fab_pprev = 1.0e30_dp
    do j = 1, nly_m1
      call secfun_nr_ws(model, ws, st%indent(j), dsp, ok)
      fab_nr_w(j, 1) = merge(abs(dsp), 1.0e30_dp, ok)
    end do
    if (model%xi_mode /= 0) &
      call xi_grid_values(model, ws, omega, st%indent, nly_m1, xi_q_w(:,1), xi_safe_w(:,1))
    cpt_prev = cpts(1); cpt_pprev = cpts(1)

    do i = 2, npts
      iw      = mod(i-1, 3) + 1
      iw_prev = mod(i-2, 3) + 1

      call secfun_r(model, ws, cpts(i), omega, dsp, ok)
      if (ok) then; fre_cur = real(dsp,dp); fab_cur = abs(dsp)
      else;         fre_cur = 0.0_dp;       fab_cur = 1.0e30_dp; end if

      do j = 1, nly_m1
        call secfun_nr_ws(model, ws, st%indent(j), dsp, ok)
        fab_nr_w(j, iw) = merge(abs(dsp), 1.0e30_dp, ok)
      end do

      if (model%xi_mode /= 0) &
        call xi_grid_values(model, ws, omega, st%indent, nly_m1, xi_q_w(:,iw), xi_safe_w(:,iw))

      if (fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
        y1 = fre_prev; y2 = fre_cur
        if (y1 * y2 < 0.0_dp) then
          call refine_surface_root(model, ws, omega, cpt_prev, cpts(i), y1, y2, &
               tol, smin, croot1, found)
          if (found) call append_root(tol, roots, nroots, croot1)
        end if
      end if

      if (i >= 3) then
        iw_pprev = mod(i-3, 3) + 1
        if (fab_pprev < 1.0e29_dp .and. fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
          if (fab_prev < fab_pprev .and. fab_prev < fab_cur) then
            cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
            fvals(1) = fab_pprev;  fvals(2) = fab_prev; fvals(3) = fab_cur
            if (model%xi_mode == 2) then
              call refine_rayleigh_window(model, ws, 0, omega, cvals, fvals, &
                   xi_q_w(0,[iw_pprev,iw_prev,iw]), xi_safe_w(0,[iw_pprev,iw_prev,iw]), &
                   tol, smin, croot1, croot2, indx1, indx2)
            else
              call rootfinder_surface_abs(model, ws, omega, cvals, fvals, tol, smin, &
                   croot1, croot2, indx1, indx2)
            end if
            if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
            if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
          end if
        end if
        do j = 1, nly_m1
          if (fab_nr_w(j,iw_pprev) < 1.0e29_dp .and. fab_nr_w(j,iw_prev) < 1.0e29_dp .and. &
              fab_nr_w(j,iw)       < 1.0e29_dp) then
            if (fab_nr_w(j,iw_prev) < fab_nr_w(j,iw_pprev) .and. &
                fab_nr_w(j,iw_prev) < fab_nr_w(j,iw)) then
              n = st%indent(j)
              cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
              fvals(1) = fab_nr_w(j,iw_pprev); fvals(2) = fab_nr_w(j,iw_prev); fvals(3) = fab_nr_w(j,iw)
              if (model%xi_mode == 2) then
                call refine_rayleigh_window(model, ws, n, omega, cvals, fvals, &
                     xi_q_w(j,[iw_pprev,iw_prev,iw]), xi_safe_w(j,[iw_pprev,iw_prev,iw]), &
                     tol, smin, croot1, croot2, indx1, indx2)
              else
                call rootfinder_n(model, ws, n, omega, cvals, fvals, tol, smin, croot1, croot2, indx1, indx2)
              end if
              if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
              if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
            end if
          end if
        end do
      end if

      fab_pprev = fab_prev; fab_prev = fab_cur
      fre_prev  = fre_cur
      cpt_pprev = cpt_prev; cpt_prev = cpts(i)
    end do
  end subroutine dense_rescan_roots_range

  subroutine search_roots_rayleigh(model, ws, st, freq_hz, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: freq_hz, tol, smin
    real(dp), intent(out) :: roots(:)
    integer, intent(out) :: nroots
    integer :: i, n_exp_p2, k_miss, ibis2
    real(dp) :: omega, n_wkb_hi, c_b_lo2, c_b_hi2, c_b_mid2, slot_w

    roots = 0.0_dp
    nroots = 0
    omega = 2.0_dp * PI * freq_hz
    call c_interval(model, st, omega)
    do i = 1, model%nly
      call rayleigh_halfspace_root(model%vs(i), model%vp(i), st%cray(i))
    end do
    ! One adaptive scan evaluates the surface determinant and all interface
    ! determinants. secfun_nr_ws reuses the PSV workspace from secfun_r.
    call scan_roots_rayleigh(model, ws, st, omega, tol, smin, roots, nroots)
    call finalize_roots(model, st, tol, roots, nroots, model%n_modecutoff)

    ! Phase 2: mode birth detection.
    ! WKB predicts floor(n_cf(cmax)) + 1 modes; if fewer found, bisect n_cf to
    ! locate each missing mode's birth velocity and rescan that narrow window.
    n_wkb_hi = n_cf(model, model%vs(model%nly), omega)
    n_exp_p2 = floor(n_wkb_hi) + 1
    if (model%n_modecutoff > 0) n_exp_p2 = min(n_exp_p2, model%n_modecutoff)
    if (model%search_budget_r > 0) n_exp_p2 = min(n_exp_p2, model%search_budget_r+1)
    if (nroots < n_exp_p2) then
      do k_miss = nroots + 1, n_exp_p2
        c_b_lo2 = max(0.80_dp * st%v(1), st%v(1) - 0.1_dp)
        c_b_hi2 = model%vs(model%nly)
        do ibis2 = 1, 50
          c_b_mid2 = 0.5_dp * (c_b_lo2 + c_b_hi2)
          if (n_cf(model, c_b_mid2, omega) < real(k_miss, dp)) then
            c_b_lo2 = c_b_mid2
          else
            c_b_hi2 = c_b_mid2
          end if
        end do
        c_b_mid2 = 0.5_dp * (c_b_lo2 + c_b_hi2)
        slot_w = (model%vs(model%nly) - max(0.80_dp * st%v(1), st%v(1) - 0.1_dp)) / max(1.0_dp, n_wkb_hi + 1.0_dp)
        call dense_rescan_roots_range(model, ws, st, omega, &
             max(max(0.80_dp * st%v(1), st%v(1) - 0.1_dp), c_b_mid2 - 1.5_dp * slot_w), &
             min(model%vs(model%nly), c_b_mid2 + 0.1_dp * slot_w), &
             tol, smin, roots, nroots)
      end do
      call finalize_roots(model, st, tol, roots, nroots, model%n_modecutoff)
    end if

    ! Phase 2b: consecutive-root gap fill.
    ! Iterate over sorted roots; if floor(n_cf) jumps by ≥ 2 between roots(i)
    ! and roots(i+1), the main scan missed a root in that window.  Rescan with
    ! the tighter |Δn_cf|≤0.1 budget of dense_rescan_roots_range.
    ! False alarms (gap=2 from WKB overshoot with no missing root) are harmless:
    ! append_root deduplicates and no new root is added.
    ibis2 = nroots
    if (ibis2 >= 2) then
      call sort_real(roots, nroots)
      do i = 1, ibis2 - 1
        n_wkb_hi = n_cf(model, roots(i + 1), omega)
        slot_w   = n_cf(model, roots(i),     omega)
        if (floor(n_wkb_hi) - floor(slot_w) >= 2) then
          call dense_rescan_roots_range(model, ws, st, omega, roots(i), roots(i + 1), &
               tol, smin, roots, nroots)
        end if
      end do
      if (nroots > ibis2) call finalize_roots(model, st, tol, roots, nroots, model%n_modecutoff)
    end if
  end subroutine search_roots_rayleigh

  subroutine seed_rescan_rayleigh(model, ws, st, omega, tol, smin, prev_roots, nprev, roots, nroots, capacity_exhausted)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(in) :: prev_roots(:)
    integer, intent(in) :: nprev
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    logical, intent(out), optional :: capacity_exhausted
    integer :: i, j, nlocal
    real(dp) :: cmin, cmax, width, c0, c_lo, c_hi, probe, f_lo, f_hi
    real(dp) :: local_roots(size(roots))
    complex(dp) :: dsp_lo, dsp_hi, dsp_root
    logical :: ok_lo, ok_hi, ok_root

    if (present(capacity_exhausted)) capacity_exhausted = .false.
    if (nprev <= 0) return
    cmin = max(0.80_dp * st%v(1), st%v(1) - 0.1_dp)
    cmax = model%vs(model%nly)
    ! Keep the continuation probe local.  A broad interval can include a
    ! neighboring branch or a cutoff artifact; the authoritative global scan
    ! remains responsible for large mode motion and mode birth/death.
    width = 0.05_dp * (cmax - cmin) / max(1.0_dp, real(nprev, dp))
    width = max(width, 32.0_dp * tol)
    do i = 1, min(nprev, size(prev_roots))
      c0 = prev_roots(i)
      if (.not. finite_real(c0)) cycle
      ! Branch/cutoff neighborhoods are deliberately left to the global scan;
      ! a local rescan clipped by cmin/cmax can manufacture a near-boundary
      ! minimum that is not a physical continuation of the previous root.
      if (c0 <= cmin + width .or. c0 >= cmax - width) cycle
      c_lo = max(cmin, c0 - width)
      c_hi = min(cmax, c0 + width)
      if (c_hi > c_lo + 4.0_dp * tol) then
        local_roots = 0.0_dp; nlocal = 0
        call dense_rescan_roots_range(model, ws, st, omega, c_lo, c_hi, tol, smin, local_roots, nlocal)
        if (present(capacity_exhausted)) then
          if (nlocal >= size(local_roots)) capacity_exhausted = .true.
        end if
        do j = 1, nlocal
          if (abs(local_roots(j) - c0) <= 0.5_dp * width) then
            ! The abs-minimum detector can lock onto a pole-like minimum.
            ! Sign changes alone do not distinguish a zero from a pole.
            ! Require a small surface residual at the candidate as well.
            probe = max(2.0_dp * tol, min(0.05_dp * width, 1.0e-5_dp * (cmax-cmin)))
            call secfun_r(model, ws, max(cmin, local_roots(j)-probe), omega, dsp_lo, ok_lo)
            call secfun_r(model, ws, min(cmax, local_roots(j)+probe), omega, dsp_hi, ok_hi)
            call secfun_r(model, ws, local_roots(j), omega, dsp_root, ok_root)
            f_lo = real(dsp_lo, dp); f_hi = real(dsp_hi, dp)
            if (ok_root .and. abs(dsp_root) < smin .and. ok_lo .and. ok_hi .and. &
                finite_real(f_lo) .and. finite_real(f_hi) .and. &
                ((f_lo < 0.0_dp .and. f_hi > 0.0_dp) .or. (f_lo > 0.0_dp .and. f_hi < 0.0_dp))) &
              call append_root(tol, roots, nroots, local_roots(j))
          end if
        end do
      end if
    end do
    if (present(capacity_exhausted)) then
      if (nroots >= size(roots)) capacity_exhausted = .true.
    end if
  end subroutine seed_rescan_rayleigh


  ! Cheap opt-in continuation: nine surface probes per history root.
  ! Failure leaves a missing candidate and the existing block gate runs global.
  ! No interface/dense scan is performed on this path.
  subroutine seed_bracket_rayleigh(model, ws, st, omega, tol, smin, prev_roots, nprev, roots, nroots, capacity_exhausted)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin, prev_roots(:)
    integer, intent(in) :: nprev
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    logical, intent(out), optional :: capacity_exhausted
    real(dp) :: cmin, cmax, width, c0, grid(9), values(9), local_tol, probe
    real(dp) :: candidate, best, best_distance, f_lo, f_hi
    complex(dp) :: dsp, dsp_lo, dsp_hi
    logical :: finite(9), ok, ok_lo, ok_hi, found
    integer :: i, j

    if (present(capacity_exhausted)) capacity_exhausted = .false.
    if (nprev <= 0) return
    cmin = max(0.80_dp*st%v(1), st%v(1)-0.1_dp)
    cmax = model%vs(model%nly)
    if (.not. finite_real(cmin) .or. cmax <= cmin .or. tol <= 0.0_dp) return
    width = max(0.05_dp*(cmax-cmin)/max(1.0_dp,real(nprev,dp)), 32.0_dp*tol)
    local_tol = min(tol, 1.0e-10_dp)
    probe = max(2.0_dp*local_tol, min(0.05_dp*width, 1.0e-5_dp*(cmax-cmin)))
    do i = 1, min(nprev, size(prev_roots))
      c0 = prev_roots(i)
      if (.not. finite_real(c0)) cycle
      if (c0 <= cmin+width .or. c0 >= cmax-width) cycle
      do j = 1, 9
        grid(j) = c0 + (real(j-1,dp)/8.0_dp-0.5_dp)*width
        call secfun_r(model, ws, grid(j), omega, dsp, ok)
        finite(j) = ok
        values(j) = real(dsp,dp)
      end do
      best = 0.0_dp; best_distance = huge(1.0_dp)
      do j = 1, 8
        if (.not. finite(j) .or. .not. finite(j+1)) cycle
        found = .false.; candidate = 0.0_dp
        if (values(j) == 0.0_dp) then
          candidate = grid(j); found = .true.
        else if (values(j+1) == 0.0_dp) then
          candidate = grid(j+1); found = .true.
        else if ((values(j) < 0.0_dp .and. values(j+1) > 0.0_dp) .or. &
                 (values(j) > 0.0_dp .and. values(j+1) < 0.0_dp)) then
          call refine_surface_root(model, ws, omega, grid(j), grid(j+1), values(j), values(j+1), &
                             local_tol, smin, candidate, found)
        end if
        if (.not. found) cycle
        if (abs(candidate-c0) > 0.5_dp*width) cycle
        call secfun_r(model, ws, candidate, omega, dsp, ok)
        if (.not. ok) cycle
        if (abs(dsp) >= smin) cycle
        call secfun_r(model, ws, candidate-probe, omega, dsp_lo, ok_lo)
        call secfun_r(model, ws, candidate+probe, omega, dsp_hi, ok_hi)
        if (.not. ok_lo .or. .not. ok_hi) cycle
        f_lo = real(dsp_lo,dp); f_hi = real(dsp_hi,dp)
        if (.not. ((f_lo < 0.0_dp .and. f_hi > 0.0_dp) .or. &
                   (f_lo > 0.0_dp .and. f_hi < 0.0_dp))) cycle
        if (abs(candidate-c0) < best_distance) then
          best = candidate; best_distance = abs(candidate-c0)
        end if
      end do
      if (best > 0.0_dp) call append_root(tol, roots, nroots, best)
    end do
    if (present(capacity_exhausted)) capacity_exhausted = root_capacity_exhausted .or. nroots >= size(roots)
  end subroutine seed_bracket_rayleigh

  subroutine compute_rayleigh_frequency(model, ws, st, frequency, tol, smin, roots, velocities, valid, root_count, &
                                        prev_roots, nprev, seed_only, history_roots, history_count, history_complete, &
                                        history_labels, outcome)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: frequency, tol, smin
    real(dp), intent(inout) :: roots(:)
    real(dp), intent(out) :: velocities(:)
    logical, intent(out) :: valid(:)
    integer, intent(out) :: root_count
    real(dp), intent(in), optional :: prev_roots(:)
    integer, intent(in), optional :: nprev
    logical, intent(in), optional :: seed_only
    real(dp), intent(out), optional :: history_roots(:)
    integer, intent(out), optional :: history_count, history_labels(:), outcome
    logical, intent(out), optional :: history_complete
    type(hvsr_model) :: history_model, discovery_model
    type(hlove_workspace) :: wsl
    integer :: j, kmode, max_modes, raw_count, capped_history_count
    real(dp) :: omega_i,refined_c,check_h,check_v,check_rr,check_ri,check_residual
    integer :: accepted_count, search_budget, full_budget, search_attempts, env_status, initial_budget
    character(len=32) :: search_option, search_diagnostic
    logical :: bounded_search
    logical :: candidate_accepted
    real(dp) :: raw_roots(size(roots))
    logical :: refinement_bound(size(roots))
    logical :: only_seed, keep_history, exhausted, output_exhausted

    discovery_model=model
    discovery_model%n_modecutoff=0;discovery_model%n_modecutoff_love=0
    max_modes = size(velocities)
    roots = 0.0_dp; root_count = 0
    velocities = 0.0_dp; valid = .false.
    only_seed = .false.
    if (present(seed_only)) only_seed = seed_only
    keep_history = present(history_roots) .and. present(history_count)
    if (present(history_count)) history_count = 0
    if (present(history_complete)) history_complete = .false.
    if (present(history_roots)) history_roots = 0.0_dp
    if (present(history_labels)) history_labels = 0
    if (present(outcome)) outcome = 0
    omega_i = 2.0_dp * PI * frequency
    call scalar_reuse_begin(model%nly,omega_i)
    ! Separate discovery budget from the final output cap. The model physics,
    ! candidate capacity, root refinement and acceptance criteria stay unchanged.
    search_budget=0;search_attempts=0
    full_budget=max(1,floor(n_cf(model,model%vs(model%nly),omega_i)))
    search_option='';search_diagnostic=''
    call get_environment_variable('GRTM_SW_SEARCH',search_option,status=env_status)
    call get_environment_variable('GRTM_SW_SEARCH_DIAGNOSTIC',search_diagnostic,status=env_status)
    bounded_search=model%n_modecutoff>0.and..not.only_seed.and..not.keep_history.and..not.present(prev_roots)
    bounded_search=bounded_search.and.trim(search_option)/='full'
    if(bounded_search)then
      search_budget=model%n_modecutoff
      ! Optional smaller starting estimate exercises the same expansion path.
      search_option=''
      call get_environment_variable('GRTM_SW_INITIAL_BUDGET',search_option,status=env_status)
      if(env_status==0.and.len_trim(search_option)>0)then
        read(search_option,*,iostat=env_status)initial_budget
        if(env_status==0)then
          if(initial_budget>0)search_budget=min(search_budget,initial_budget)
        end if
      end if
      if(search_budget>=full_budget)search_budget=0
    end if
    do
    search_attempts=search_attempts+1
    discovery_model%search_budget_r=search_budget
    roots=0._dp;root_count=0
    exhausted = .false.; root_capacity_exhausted = .false.
    if (only_seed) then
      ! Seed-only calls must rebuild the current frequency state and start empty.
      call c_interval(model, st, omega_i)
      do j = 1, model%nly
        call rayleigh_halfspace_root(model%vs(j), model%vp(j), st%cray(j))
      end do
      if (present(prev_roots) .and. present(nprev)) then
        if (frequency_root_fast) then
          call seed_bracket_rayleigh(model, ws, st, omega_i, tol, smin, prev_roots, nprev, roots, root_count, exhausted)
        else
        call seed_rescan_rayleigh(model, ws, st, omega_i, tol, smin, prev_roots, nprev, roots, root_count, exhausted)
        end if
      end if
      call finalize_roots(model, st, tol, roots, root_count, 0)
      if (present(outcome)) outcome = 1
    else
      ! Keep the authoritative capped result exactly on the original search path.
      call search_roots_rayleigh(discovery_model, ws, st, frequency, tol, smin, roots, root_count)
      if (present(prev_roots) .and. present(nprev)) then
        call seed_rescan_rayleigh(model, ws, st, omega_i, tol, smin, prev_roots, nprev, roots, root_count)
        call finalize_roots(model, st, tol, roots, root_count, 0)
      end if
    end if
    output_exhausted = root_capacity_exhausted
    if(output_exhausted)error stop 'GRTM internal root capacity exhausted; increase capacity'
    if (keep_history) then
      if (only_seed) then
        raw_count = min(root_count, size(history_roots))
        if (raw_count > 0) history_roots(1:raw_count) = roots(1:raw_count)
        exhausted = exhausted .or. root_count >= size(roots) .or. root_count > size(history_roots)
      else
        ! A separate untruncated scan supplies history. Its extra Phase 2 roots
        ! must never replace the original capped output at a global anchor.
        root_capacity_exhausted = .false.
        history_model = model
        history_model%n_modecutoff = 0
        call search_roots_rayleigh(history_model, ws, st, frequency, tol, smin, history_roots, raw_count)
        exhausted = raw_count >= size(history_roots)
      end if
      exhausted = exhausted .or. output_exhausted .or. root_capacity_exhausted
      ! Capacity and cap semantics are separate checks. A full-history
      ! prefix differing from the authoritative capped scan is unsafe to reuse.
      exhausted = exhausted .or. floor(n_cf(model, model%vs(model%nly), omega_i))+1 >= size(history_roots)
      if (.not. only_seed) then
        capped_history_count = raw_count
        if (model%n_modecutoff > 0) capped_history_count = min(capped_history_count, model%n_modecutoff)
        if (capped_history_count /= root_count) then
          exhausted = .true.
        else if (root_count > 0) then
          if (any(abs(history_roots(1:root_count)-roots(1:root_count)) > 4.0_dp*tol)) exhausted = .true.
        end if
      end if
      history_count = raw_count
      if (present(history_labels)) then
        kmode = 0
        do j = 1, min(raw_count, size(history_labels))
          kmode = max(kmode + 1, floor(n_cf(model, history_roots(j), omega_i) - 0.45_dp) + 1)
          history_labels(j) = kmode
        end do
        exhausted = exhausted .or. raw_count > size(history_labels)
      end if
      if (present(history_complete)) history_complete = .not. exhausted
    end if
    if (only_seed) then
      call finalize_roots(model, st, tol, roots, root_count, 0)
    end if
    raw_roots=roots
    do j=1,root_count
      refined_c=roots(j)
      call local_refine(model,ws,wsl,omega_i,tol,'R',refined_c,roots(:root_count),[(.true.,kmode=1,root_count)],refinement_bound(j))
      roots(j)=refined_c
    end do
    accepted_count=0
    do j=1,root_count
      call rayleigh_green(model,ws,omega_i,roots(j),roots(j),roots(j),frequency,frequency,check_h,check_v,check_rr,check_ri,.true.,candidate_accepted,check_residual)
      ! A point clamped to its seed/neighbor/material refinement boundary is
      ! not a converged independent root, even if the physical residual passes.
      if(refinement_bound(j))then
        !$OMP CRITICAL(grtm_candidate_rejection)
        write(*,*) 'GRTM_REJECTED_CANDIDATE R reason=refinement_bound f,initial_c,c,residual,hit_bound,index,raw_count:', &
          frequency,raw_roots(j),roots(j),check_residual,refinement_bound(j),j,root_count
        !$OMP END CRITICAL(grtm_candidate_rejection)
        cycle
      end if
      if(candidate_accepted)then
        accepted_count=accepted_count+1
        roots(accepted_count)=roots(j)
      else
        !$OMP CRITICAL(grtm_candidate_rejection)
        write(*,*) 'GRTM_REJECTED_CANDIDATE R reason=boundary_residual f,initial_c,c,residual,hit_bound,index,raw_count:', &
          frequency,raw_roots(j),roots(j),check_residual,refinement_bound(j),j,root_count
        !$OMP END CRITICAL(grtm_candidate_rejection)
      end if
    end do
    call sort_real(roots,accepted_count)
    root_count=0
    do j=1,accepted_count
      if(root_count>0)then
        if(abs(roots(j)-roots(root_count))<=64*epsilon(1._dp)*max(1._dp,abs(roots(j))))cycle
      end if
      root_count=root_count+1;roots(root_count)=roots(j)
    end do
    if(trim(search_diagnostic)=='1')then
      !$OMP CRITICAL(grtm_search_diagnostic)
      write(*,*) 'GRTM_SEARCH R f,request,budget,attempt,accepted:',frequency,model%n_modecutoff,search_budget,search_attempts,root_count
      !$OMP END CRITICAL(grtm_search_diagnostic)
    end if
    ! One physically accepted guard mode protects the requested prefix from
    ! a root sitting at the estimated upper boundary. If the model has fewer
    ! modes, terminate only after the original full-range search has run.
    if(search_budget==0)exit
    ! A supplemental rescan may find roots beyond the main discovery window.
    ! Counts alone must not let a deliberately undersized initial estimate
    ! bypass the normal N-budget grid and its lower-root checks.
    if(search_budget>=model%n_modecutoff.and.root_count>model%n_modecutoff)exit
    if(search_budget>=full_budget/2)then
      search_budget=0
    else
      if(search_budget<model%n_modecutoff)then
        search_budget=min(model%n_modecutoff,2*search_budget)
      else
        search_budget=2*search_budget
      end if
    end if
    end do
    if(model%n_modecutoff>0)root_count=min(root_count,model%n_modecutoff)
    if(root_count<size(roots))roots(root_count+1:)=0._dp
    ! Preserve the existing WKB mode labels and monotone constraint.
    kmode = 0
    do j = 1, root_count
      kmode = j
      if (kmode > max_modes)error stop 'GRTM mode slot capacity exhausted; increase mode storage'
      velocities(kmode) = roots(j)
      valid(kmode) = .true.
    end do
    root_count = min(root_count, max_modes)
    if (verbose_progress) then
      !$OMP CRITICAL
      write(*,'(A,F8.3,A,I4)') 'Freq ', frequency, ' Hz roots=', root_count
      !$OMP END CRITICAL
    end if
    call scalar_reuse_end(frequency)
  end subroutine compute_rayleigh_frequency

  ! Block outcomes: 1 accepted seed, 2 first anchor, 3 last anchor,
  ! 4 periodic anchor, 5 unordered grid, 6 incomplete/empty history,
  ! 7 large frequency step, 8 root-count check, 9 mode-label/mask change,
  ! 10 reserved, 11 boundary neighborhood, 12 excessive motion,
  ! 13 internal label gap, 14 capacity exhausted, 16 anchor audit mismatch, 17 whole-block rollback,
  ! 18 later global scan changed root count, labels, or valid mask after accepted seeds.
  ! Any rejection runs global; anchors always publish the original capped result.
  integer function seed_block_rejection(roots, labels, nroots, complete, prev_roots, prev_labels, nprev, &
                                       prev_valid, valid, expected, cmin, cmax, tol) result(reason)
    real(dp), intent(in) :: roots(:), prev_roots(:), cmin, cmax, tol
    integer, intent(in) :: labels(:), prev_labels(:), nroots, nprev, expected
    logical, intent(in) :: complete, prev_valid(:), valid(:)
    integer :: j
    real(dp) :: width
    reason = 14
    if (.not. complete .or. nroots >= size(roots) .or. expected >= size(roots)) return
    reason = 8
    if (nroots <= 0 .or. nroots /= nprev .or. nroots < expected) return
    if (nroots > size(labels) .or. nprev > size(prev_labels)) return
    reason = 9
    if (any(labels(1:nroots) /= prev_labels(1:nprev))) return
    if (size(valid) /= size(prev_valid)) return
    if (any(valid .neqv. prev_valid)) return
    reason = 11
    if (cmax <= cmin) return
    width = max(0.05_dp*(cmax-cmin)/max(1.0_dp,real(nprev,dp)), 32.0_dp*tol)
    do j = 1, nroots
      if (.not. finite_real(roots(j)) .or. .not. finite_real(prev_roots(j))) return
      if (roots(j) <= cmin+width .or. roots(j) >= cmax-width) return
      if (prev_roots(j) <= cmin+width .or. prev_roots(j) >= cmax-width) return
    end do
    reason = 12
    if (any(abs(roots(1:nroots)-prev_roots(1:nprev)) > 0.5_dp*width)) return
    reason = 13
    if (labels(1) /= 1) return
    do j = 2, nroots
      if (labels(j) /= labels(j-1)+1) return
      if (roots(j)-roots(j-1) < 4.0_dp*tol) return
    end do
    reason = 1
  end function seed_block_rejection

  subroutine compute_rayleigh_dispersion_blocks(model, st, freqs, velocities, valid, root_counts, outcomes)
    type(hvsr_model), intent(in) :: model
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: freqs(:)
    real(dp), intent(out) :: velocities(:,:)
    logical, intent(out) :: valid(:,:)
    integer, intent(out) :: root_counts(:)
    integer, intent(out), optional :: outcomes(:)
    integer :: nf, max_modes, block_size, nblocks, root_capacity
    real(dp) :: max_wkb
    logical :: ordered

    nf = size(freqs); max_modes = size(velocities, 2)
    velocities = 0.0_dp; valid = .false.; root_counts = 0
    if (present(outcomes)) outcomes = 0
    if (nf <= 0) return
    block_size = max(2, frequency_root_block_size)
    nblocks = (nf + block_size - 1) / block_size
    ordered = all(finite_real(freqs)) .and. all(freqs > 0.0_dp)
    if (nf > 1) ordered = ordered .and. all(freqs(2:nf) > freqs(1:nf-1))
    ! Allocate history independently of the output mode cap. The WKB value
    ! sizes storage only; it is not evidence that all roots have been found.
    root_capacity = max_modes*8 + 256
    if (ordered) then
      max_wkb = n_cf(model, model%vs(model%nly), 2.0_dp*PI*maxval(freqs))
      if (finite_real(max_wkb)) then
        if (max_wkb >= 0.0_dp .and. max_wkb < real(huge(1)/4-257,dp)) then
          root_capacity = max(root_capacity, 4*(ceiling(max_wkb)+1)+256)
        else
          ordered = .false.
        end if
      else
        ordered = .false.
      end if
    end if
    !$OMP PARALLEL DEFAULT(NONE) SHARED(model, st, freqs, velocities, valid, root_counts, outcomes, &
    !$OMP& nf, max_modes, block_size, nblocks, ordered, root_capacity)
    block
      type(hgrt_workspace) :: ws_b
      type(hsearch_state) :: st_b
      real(dp), allocatable :: roots(:), prev_roots(:), history(:), audit_history(:), block_history(:,:)
      integer, allocatable :: labels(:), prev_labels(:), audit_labels(:), block_labels(:,:), block_count(:), block_reason(:)
      logical, allocatable :: prev_valid(:), audit_valid(:), block_complete(:)
      integer :: b, lo, hi, i, nprev, nraw, reason, nexpected, audit_count, audit_rejection
      real(dp) :: tol, smin, omega_i, cmin, cmax
      logical :: history_complete, prev_complete, audit_complete, audit_attempt, block_failed, block_seed_seen
      allocate(roots(root_capacity), prev_roots(root_capacity), history(root_capacity))
      allocate(labels(size(history)), prev_labels(size(history)), prev_valid(max_modes))
      allocate(audit_history(size(history)), audit_labels(size(history)), audit_valid(max_modes))
      allocate(block_history(root_capacity,block_size), block_labels(root_capacity,block_size))
      allocate(block_count(block_size), block_reason(block_size), block_complete(block_size))
      call alloc_hgrt(model, ws_b)
      !$OMP DO SCHEDULE(STATIC)
      do b = 1, nblocks
        lo = (b-1)*block_size + 1
        hi = min(nf, b*block_size)
        call copy_search_state(st, st_b)
        prev_roots = 0.0_dp; prev_labels = 0; prev_valid = .false.
        nprev = 0; prev_complete = .false.; block_failed = .false.; block_seed_seen = .false.
        do i = lo, hi
          tol  = model%tolmin + real(nf-i+1,dp) * (model%tolmax-model%tolmin) / real(max(1,nf),dp)
          smin = model%smin_min + real(i-1,dp) * (model%smin_max-model%smin_min) / real(max(1,nf),dp)
          reason = 1
          if (.not. ordered) then
            reason = 5
          else if (i == lo) then
            reason = 2
          else if (i == hi) then
            reason = 3
          else if (mod(i-lo, 4) == 0) then
            reason = 4
          else if (.not. prev_complete .or. nprev <= 0) then
            reason = 6
          else if ((freqs(i)-freqs(i-1))/freqs(i-1) > 0.10_dp) then
            reason = 7
          end if
          if (reason == 1) then
            call compute_rayleigh_frequency(model, ws_b, st_b, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                 root_counts(i), prev_roots=prev_roots, nprev=nprev, seed_only=.true., &
                 history_roots=history, history_count=nraw, history_complete=history_complete, history_labels=labels)
            omega_i = 2.0_dp * PI * freqs(i)
            cmin = max(0.80_dp*st_b%v(1), st_b%v(1)-0.1_dp)
            cmax = model%vs(model%nly)
            nexpected = floor(n_cf(model, cmax, omega_i)) + 1
            reason = seed_block_rejection(history, labels, nraw, history_complete, prev_roots, prev_labels, &
                                          nprev, prev_valid, valid(i,:), nexpected, cmin, cmax, tol)
          end if
          ! At periodic/end anchors evaluate continuation against the same
          ! frequency's global result. Disagreement is explicit, never hidden.
          audit_rejection = 0
          audit_attempt = (reason == 3 .or. reason == 4) .and. prev_complete .and. nprev > 0
          if (audit_attempt) then
            call compute_rayleigh_frequency(model, ws_b, st_b, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                 root_counts(i), prev_roots=prev_roots, nprev=nprev, seed_only=.true., &
                 history_roots=audit_history, history_count=audit_count, history_complete=audit_complete, &
                 history_labels=audit_labels)
            audit_valid = valid(i,:)
            omega_i = 2.0_dp * PI * freqs(i)
            cmin = max(0.80_dp*st_b%v(1), st_b%v(1)-0.1_dp)
            cmax = model%vs(model%nly)
            nexpected = floor(n_cf(model, cmax, omega_i)) + 1
            audit_rejection = seed_block_rejection(audit_history, audit_labels, audit_count, audit_complete, &
                 prev_roots, prev_labels, nprev, prev_valid, audit_valid, nexpected, cmin, cmax, tol)
          end if
          if (reason /= 1) then
            call compute_rayleigh_frequency(model, ws_b, st_b, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                 root_counts(i), history_roots=history, history_count=nraw, history_complete=history_complete, &
                 history_labels=labels)
          end if
          if (audit_attempt .and. audit_rejection == 1) then
            if (.not. audit_complete .or. audit_count /= nraw) then
              reason = 16
            else if (any(audit_labels(1:nraw) /= labels(1:nraw)) .or. &
                     any(abs(audit_history(1:nraw)-history(1:nraw)) > 4.0_dp*tol) .or. &
                     any(audit_valid .neqv. valid(i,:))) then
              reason = 16
            end if
          end if
          ! A later global result can reveal a mode born between anchors.
          ! Failed continuation at the current point cannot certify earlier
          ! accepted points; discard the block on any global topology change.
          if (i > lo .and. reason /= 1 .and. block_seed_seen) then
            if (nraw /= nprev) then
              if (reason /= 16) reason = 18
              block_failed = .true.
            else if (any(labels(1:nraw) /= prev_labels(1:nprev)) .or. &
                     any(valid(i,:) .neqv. prev_valid)) then
              if (reason /= 16) reason = 18
              block_failed = .true.
            end if
          end if
          if (reason == 1) block_seed_seen = .true.
          ! SEED_ANCHOR_AUDIT_R: original candidate and same-frequency global comparison.
          if (reason == 16) block_failed = .true.
          block_history(:,i-lo+1) = history; block_labels(:,i-lo+1) = labels
          block_count(i-lo+1) = nraw; block_reason(i-lo+1) = reason
          block_complete(i-lo+1) = history_complete
          prev_roots = history; prev_labels = labels; nprev = nraw
          prev_complete = history_complete; prev_valid = valid(i,:)
        end do
        ! An accepted-candidate audit or later global topology change
        ! invalidates the entire block.
        ! Recompute earlier accepted points before publishing final history.
        if (block_failed) then
          call copy_search_state(st, st_b)
          do i = lo, hi
            tol  = model%tolmin + real(nf-i+1,dp) * (model%tolmax-model%tolmin) / real(max(1,nf),dp)
            smin = model%smin_min + real(i-1,dp) * (model%smin_max-model%smin_min) / real(max(1,nf),dp)
            call compute_rayleigh_frequency(model, ws_b, st_b, freqs(i), tol, smin, roots, &
                 velocities(i,:), valid(i,:), root_counts(i), history_roots=history, history_count=nraw, &
                 history_complete=history_complete, history_labels=labels)
            block_history(:,i-lo+1) = history; block_labels(:,i-lo+1) = labels
            block_count(i-lo+1) = nraw; block_reason(i-lo+1) = 17
            block_complete(i-lo+1) = history_complete
          end do
        end if
        do i = lo, hi
          tol  = model%tolmin + real(nf-i+1,dp) * (model%tolmax-model%tolmin) / real(max(1,nf),dp)
          smin = model%smin_min + real(i-1,dp) * (model%smin_max-model%smin_min) / real(max(1,nf),dp)
          history = block_history(:,i-lo+1); labels = block_labels(:,i-lo+1)
          nraw = block_count(i-lo+1); reason = block_reason(i-lo+1)
          history_complete = block_complete(i-lo+1)
          ! SEED_BLOCK_AUDIT_R: final frequency result; reason=17 means whole-block rollback.
          if (present(outcomes)) outcomes(i) = reason
        end do
      end do
      !$OMP END DO
      deallocate(roots, prev_roots, history, labels, prev_labels, prev_valid, audit_history, audit_labels, audit_valid)
      deallocate(block_history, block_labels, block_count, block_reason, block_complete)
    end block
    !$OMP END PARALLEL
  end subroutine compute_rayleigh_dispersion_blocks

  subroutine compute_rayleigh_dispersion(model, ws, st, freqs, velocities, valid, root_counts)
    type(hvsr_model), intent(in) :: model
    type(hgrt_workspace), intent(inout) :: ws
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: freqs(:)
    real(dp), intent(out) :: velocities(:,:)
    logical, intent(out) :: valid(:,:)
    integer, intent(out) :: root_counts(:)
    integer :: i, max_modes, nprev
    real(dp) :: tol, smin
    type(hgrt_workspace) :: ws_t
    type(hsearch_state)  :: st_t
    real(dp), allocatable :: roots(:)
    real(dp), allocatable :: prev_roots(:)

    max_modes = size(velocities, 2)
    velocities = 0.0_dp
    valid = .false.
    root_counts = 0
    if (frequency_root_blocks) then
      call compute_rayleigh_dispersion_blocks(model, st, freqs, velocities, valid, root_counts)
      return
    end if
    if (frequency_root_seed) then
      allocate(roots(root_work_capacity(model,maxval(freqs),max_modes)), prev_roots(root_work_capacity(model,maxval(freqs),max_modes)))
      roots = 0.0_dp; prev_roots = 0.0_dp
      nprev = 0
      do i = 1, size(freqs)
        tol    = model%tolmin + real(size(freqs)-i+1,dp) * (model%tolmax - model%tolmin) / real(max(1,size(freqs)), dp)
        smin   = model%smin_min + real(i-1,dp) * (model%smin_max - model%smin_min) / real(max(1,size(freqs)), dp)
        call compute_rayleigh_frequency(model, ws, st, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                                         root_counts(i), prev_roots, nprev)
        prev_roots = 0.0_dp
        nprev = min(root_counts(i), size(prev_roots))
        if (nprev > 0) prev_roots(1:nprev) = roots(1:nprev)
      end do
      deallocate(roots, prev_roots)
      return
    end if
    !$OMP PARALLEL PRIVATE(ws_t, st_t, roots, tol, smin)
    allocate(roots(root_work_capacity(model,maxval(freqs),max_modes)))
    call alloc_hgrt(model, ws_t)
    call copy_search_state(st, st_t)
    !$OMP DO SCHEDULE(DYNAMIC)
    do i = 1, size(freqs)
      tol    = model%tolmin + real(size(freqs)-i+1,dp) * (model%tolmax - model%tolmin) / real(max(1,size(freqs)), dp)
      smin   = model%smin_min + real(i-1,dp) * (model%smin_max - model%smin_min) / real(max(1,size(freqs)), dp)
      call compute_rayleigh_frequency(model, ws_t, st_t, freqs(i), tol, smin, roots, &
                                       velocities(i,:), valid(i,:), root_counts(i))
    end do
    !$OMP END DO NOWAIT
    deallocate(roots)
    !$OMP END PARALLEL
  end subroutine compute_rayleigh_dispersion

  real(dp) function n_cf_love(model, c, omega) result(val)
    type(hvsr_model), intent(in) :: model
    real(dp), intent(in) :: c, omega
    real(dp) :: f, h, ratio
    integer :: i
    f = omega / (2.0_dp * PI)
    val = 0.0_dp
    do i = 1, model%nly - 1
      if (model%vs(i) <= 0.0_dp) cycle
      if (c <= model%vs(i)) cycle
      h = model%z(i) - model%z(i-1)
      ratio = c / model%vs(i)
      val = val + 2.0_dp * h * sqrt(ratio*ratio - 1.0_dp) / c
    end do
    val = f * val
  end function n_cf_love

  subroutine c_interval_love(model, st, omega)
    type(hvsr_model), intent(in) :: model
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: omega
    real(dp) :: vvv(MAX_SCAN_POINTS), c0, c1, c2, dc, dN, c00, c01, hi, ni, tol0, f
    real(dp) :: vs_min, vs_max
    integer :: i, j, index, nnc, intemp

    f = omega / (2.0_dp * PI)

    vs_min = huge(1.0_dp)
    do i = 1, model%nly - 1
      if (model%vs(i) > 0.0_dp) vs_min = min(vs_min, model%vs(i))
    end do
    vs_max = model%vs(model%nly)

    st%nnnn = nint(n_cf_love(model, vs_max, omega) - n_cf_love(model, vs_min, omega))
    index = 0

    if (f < 0.12_dp .or. st%nnnn < 3) then
      if(st%nnnn<0.or.st%nnnn+1>size(st%ccc)/1024)error stop 'Initial scan workspace exhausted'
      st%nccc = (st%nnnn + 1) * 2**10
      do i = 1, st%nccc
        st%ccc(i) = vs_min + real(i, dp) * (vs_max - vs_min) / real(st%nccc, dp)
      end do
      do i = 1, 1000
        c0 = vs_max - real(i, dp) * vs_max * 0.8_dp / 1000.0_dp
        st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
        st%ccc(st%nccc) = c0
      end do
      do i = 1, 100
        st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
        c0 = vs_max - real(i, dp) * 10.0_dp * model%tolmin
        st%ccc(st%nccc) = c0
      end do
      st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
      st%ccc(st%nccc) = vs_max - 3.0_dp * model%tolmin
      call sort_real(st%ccc, st%nccc)
      return
    end if

    c1 = vs_min
    index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
    vvv(index) = c1
    c2 = vs_max - 3.0_dp * model%tolmin
    c0 = c2
    nnc = st%nnnn

    do while (c0 > c1)
      if (nnc > 0) dc = (c2 - c1) / real(nnc, dp)
      c0 = c2 - dc
      do
        dN = n_cf_love(model, c2, omega) - n_cf_love(model, c0, omega)
        if (dN < 0.5_dp) then
          index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
          vvv(index) = c0
          nnc = nnc - 1
          c2 = c0
          exit
        else
          c0 = (c2 + c0) / 2.0_dp
        end if
      end do
    end do

    do i = 1, model%nly - 1
      if (model%vs(i) <= 0.0_dp) cycle
      c01 = model%vs(i)
      if (c01 >= vs_max) cycle
      hi = model%z(i) - model%z(i-1)
      ni = 2.0_dp * f * hi / max(c01, 1.0e-12_dp)
      do j = 1, int(ni)
        c00 = c01 / sqrt(max(1.0e-12_dp, 1.0_dp - (real(j,dp)/max(ni,1.0e-12_dp))**2))
        if (c00 < vs_max) then
          index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
          vvv(index) = c00
        end if
      end do
    end do

    call sort_real(vvv, index)
    intemp = index
    do i = 1, intemp - 1
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      vvv(index) = (vvv(i) + vvv(i+1)) / 2.0_dp
    end do
    intemp = index
    do i = 1, intemp - 1
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      vvv(index) = (vvv(i) + vvv(i+1)) / 2.0_dp
    end do
    do i = 1, 1000
      c0 = vs_max - real(i, dp) * 0.1_dp / 1000.0_dp
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      vvv(index) = c0
    end do
    do i = 1, 10
      index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
      c0 = vs_max - real(i, dp) * 10.0_dp * model%tolmin
      vvv(index) = c0
    end do
    index = index + 1
      if(index>size(vvv))error stop 'Auxiliary velocity workspace exhausted'
    vvv(index) = vs_max - 3.0_dp * model%tolmin

    call sort_real(vvv, index)
    tol0 = 10.0_dp * model%tolmin
    st%nccc = 0
    do i = 1, index
      if (i > 1) then
        if ((vvv(i) - vvv(i-1)) < tol0) cycle
      end if
      st%nccc = st%nccc + 1
      if(st%nccc>size(st%ccc))error stop 'Search-state velocity workspace exhausted'
      st%ccc(st%nccc) = vvv(i)
    end do
  end subroutine c_interval_love

  subroutine refine_love_root(model, wsl, omega, c1, c2, f1, f2, tol, smin, root, found)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    real(dp), intent(in) :: omega, c1, c2, f1, f2, tol, smin
    real(dp), intent(out) :: root
    logical, intent(out) :: found
    real(dp) :: a, b, fa, fb, c0, fc
    complex(dp) :: dsp
    logical :: ok
    integer :: last, iter

    a = c1; b = c2; fa = f1; fb = f2; last = 0
    do iter = 1, 60
      if (abs(b - a) <= tol) exit
      ! Illinois method: regula falsi with stagnation correction
      if (abs(fb - fa) > 1.0e-30_dp) then
        c0 = a - fa * (b - a) / (fb - fa)
        if (c0 <= a .or. c0 >= b) c0 = 0.5_dp * (a + b)
      else
        c0 = 0.5_dp * (a + b)
      end if
      call secfun_l(model, wsl, c0, omega, dsp, ok)
      if (.not. ok) then; root = 0.0_dp; found = .false.; return; end if
      fc = real(dsp, kind=dp)
      if (fa * fc < 0.0_dp) then
        if (last == 2) fa = 0.5_dp * fa
        b = c0; fb = fc; last = 2
      else
        if (last == 1) fb = 0.5_dp * fb
        a = c0; fa = fc; last = 1
      end if
    end do
    root = 0.5_dp * (a + b)
    call secfun_l(model, wsl, root, omega, dsp, ok)
    found = ok .and. abs(aimag(dsp)) < smin
    if (.not. found) root = 0.0_dp
  end subroutine refine_love_root

  subroutine rootfinder_love_abs(model, wsl, omega, temc, tem, tol, smin, ctem1, ctem2, indx1, indx2)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    real(dp), intent(in) :: omega, temc(3), tem(3), tol, smin
    real(dp), intent(out) :: ctem1, ctem2
    integer, intent(out) :: indx1, indx2
    real(dp) :: c1, c2, c3, a1, a2, a3, dc, c01, c02, f1, f2
    real(dp) :: cc10, cc20, cc30, a10, a20, a30, dcc, c001, c002, f10, f20
    complex(dp) :: dsp
    logical :: ok, recovered_main, recovered_branch
    integer :: extra_main, extra_branch

    recovered_main=.false.;recovered_branch=.false.
    extra_main=0;extra_branch=0
    indx1 = 0; indx2 = 0
    ctem1 = 0.0_dp; ctem2 = 0.0_dp
    if(.not.all(ieee_is_finite([temc,tem,tol,smin])))return
    a1 = tem(1); a2 = tem(2); a3 = tem(3)
    c1 = temc(1); c2 = temc(2); c3 = temc(3)
    dc = abs(c3 - c1)

    do
      if(.not.finite_real(dc))return
      if (dc < tol) then
        if(a2<smin)exit
        ! Width convergence alone cannot reject an unresolved narrow minimum.
        ! Continue only inside the existing bracket and retain the same smin.
        if(.not.all(ieee_is_finite([c1,c2,c3,a1,a2,a3])))exit
        if(extra_main>=64)exit
        c01=.5_dp*(c1+c2);c02=.5_dp*(c2+c3)
        if(c01<=c1.or.c01>=c2.or.c02<=c2.or.c02>=c3)exit
        recovered_main=.true.;extra_main=extra_main+1
      end if
      c01 = 0.5_dp * (c1 + c2)
      call secfun_l(model, wsl, c01, omega, dsp, ok)
      if (.not. ok) return
      f1 = abs(dsp)
      if(recovered_main.and..not.finite_real(f1))return
      c02 = 0.5_dp * (c2 + c3)
      call secfun_l(model, wsl, c02, omega, dsp, ok)
      if (.not. ok) return
      f2 = abs(dsp)
      if(recovered_main.and..not.finite_real(f2))return

      if (f1 < a2 .and. f2 >= a2) then
        c3 = 0.5_dp * (c2 + c3); c2 = 0.5_dp * (c1 + c2); a3 = f2; a2 = f1
      else if (f1 >= a2 .and. f2 < a2) then
        c1 = 0.5_dp * (c2 + c1); c2 = 0.5_dp * (c3 + c2); a1 = f1; a2 = f2
      else if (f1 >= a2 .and. f2 >= a2) then
        c1 = 0.5_dp * (c2 + c1); c3 = 0.5_dp * (c2 + c3); a1 = f1; a3 = f2
      else
        cc10 = c1; a10 = a1; cc20 = c01; a20 = f1; cc30 = c2; a30 = a2
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_l(model, wsl, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_l(model, wsl, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20; cc20 = 0.5_dp*(cc10+cc20); a30 = a20; a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20; cc20 = 0.5_dp*(cc30+cc20); a10 = a20; a20 = f20
          else
            cc10 = 0.5_dp*(cc20+cc10); cc30 = 0.5_dp*(cc20+cc30); a10 = f10; a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx1 = 1; ctem1 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem1=cc20
        end if

        cc10 = c2; a10 = a2; cc20 = c02; a20 = f2; cc30 = c3; a30 = a3
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_l(model, wsl, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_l(model, wsl, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20; cc20 = 0.5_dp*(cc10+cc20); a30 = a20; a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20; cc20 = 0.5_dp*(cc30+cc20); a10 = a20; a20 = f20
          else
            cc10 = 0.5_dp*(cc20+cc10); cc30 = 0.5_dp*(cc20+cc30); a10 = f10; a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx2 = 1; ctem2 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem2=cc20
        end if
        return
      end if
      dc = abs(c3 - c1)
    end do

    if (a2 < smin) then
      indx1 = 1; ctem1 = 0.5_dp * (c1 + c3)
      if(recovered_main)ctem1=c2
    end if
  end subroutine rootfinder_love_abs

  subroutine rootfinder_n_love(model, wsl, n, omega, ctem, temp, tol, smin, ctem1, ctem2, indx1, indx2)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    integer, intent(in) :: n
    real(dp), intent(in) :: omega, ctem(3), temp(3), tol, smin
    real(dp), intent(out) :: ctem1, ctem2
    integer, intent(out) :: indx1, indx2
    real(dp) :: c1, c2, c3, a1, a2, a3, dc, c01, c02, f1, f2
    real(dp) :: cc10, cc20, cc30, a10, a20, a30, dcc, c001, c002, f10, f20
    complex(dp) :: dsp
    logical :: ok, recovered_main, recovered_branch
    integer :: extra_main, extra_branch

    recovered_main=.false.;recovered_branch=.false.
    extra_main=0;extra_branch=0
    indx1 = 0; indx2 = 0
    ctem1 = 0.0_dp; ctem2 = 0.0_dp
    if(.not.all(ieee_is_finite([ctem,temp,tol,smin])))return
    a1 = temp(1); a2 = temp(2); a3 = temp(3)
    c1 = ctem(1); c2 = ctem(2); c3 = ctem(3)
    dc = abs(c3 - c1)

    do
      if(.not.finite_real(dc))return
      if (dc < tol) then
        if(a2<smin)exit
        ! Width convergence alone cannot reject an unresolved narrow minimum.
        ! Continue only inside the existing bracket and retain the same smin.
        if(.not.all(ieee_is_finite([c1,c2,c3,a1,a2,a3])))exit
        if(extra_main>=64)exit
        c01=.5_dp*(c1+c2);c02=.5_dp*(c2+c3)
        if(c01<=c1.or.c01>=c2.or.c02<=c2.or.c02>=c3)exit
        recovered_main=.true.;extra_main=extra_main+1
      end if
      c01 = 0.5_dp * (c1 + c2)
      call secfun_nl(model, wsl, n, c01, omega, dsp, ok)
      if (.not. ok) return
      f1 = abs(dsp)
      if(recovered_main.and..not.finite_real(f1))return
      c02 = 0.5_dp * (c2 + c3)
      call secfun_nl(model, wsl, n, c02, omega, dsp, ok)
      if (.not. ok) return
      f2 = abs(dsp)
      if(recovered_main.and..not.finite_real(f2))return

      if (f1 < a2 .and. f2 >= a2) then
        c3 = 0.5_dp*(c2+c3); c2 = 0.5_dp*(c1+c2); a3 = f2; a2 = f1
      else if (f1 >= a2 .and. f2 < a2) then
        c1 = 0.5_dp*(c2+c1); c2 = 0.5_dp*(c3+c2); a1 = f1; a2 = f2
      else if (f1 >= a2 .and. f2 >= a2) then
        c1 = 0.5_dp*(c2+c1); c3 = 0.5_dp*(c2+c3); a1 = f1; a3 = f2
      else
        cc10 = c1; a10 = a1; cc20 = c01; a20 = f1; cc30 = c2; a30 = a2
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_nl(model, wsl, n, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_nl(model, wsl, n, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20; cc20 = 0.5_dp*(cc10+cc20); a30 = a20; a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20; cc20 = 0.5_dp*(cc30+cc20); a10 = a20; a20 = f20
          else
            cc10 = 0.5_dp*(cc20+cc10); cc30 = 0.5_dp*(cc20+cc30); a10 = f10; a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx1 = 1; ctem1 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem1=cc20
        end if

        cc10 = c2; a10 = a2; cc20 = c02; a20 = f2; cc30 = c3; a30 = a3
        dcc = abs(cc30 - cc10)
        recovered_branch=recovered_main;extra_branch=0
        do
          if(.not.finite_real(dcc))return
          if(dcc<tol)then
            if(a20<smin)exit
            if(.not.all(ieee_is_finite([cc10,cc20,cc30,a10,a20,a30])))exit
            if(extra_branch>=64)exit
            c001=.5_dp*(cc10+cc20);c002=.5_dp*(cc20+cc30)
            if(c001<=cc10.or.c001>=cc20.or.c002<=cc20.or.c002>=cc30)exit
            recovered_branch=.true.;extra_branch=extra_branch+1
          end if
          c001 = 0.5_dp * (cc10 + cc20)
          call secfun_nl(model, wsl, n, c001, omega, dsp, ok)
          if (.not. ok) exit
          f10 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f10))return
          c002 = 0.5_dp * (cc20 + cc30)
          call secfun_nl(model, wsl, n, c002, omega, dsp, ok)
          if (.not. ok) exit
          f20 = abs(dsp)
          if(recovered_branch.and..not.finite_real(f20))return
          if (f10 < a20 .and. f20 >= a20) then
            cc30 = cc20; cc20 = 0.5_dp*(cc10+cc20); a30 = a20; a20 = f10
          else if (f10 >= a20 .and. f20 < a20) then
            cc10 = cc20; cc20 = 0.5_dp*(cc30+cc20); a10 = a20; a20 = f20
          else
            cc10 = 0.5_dp*(cc20+cc10); cc30 = 0.5_dp*(cc20+cc30); a10 = f10; a30 = f20
          end if
          dcc = abs(cc30 - cc10)
        end do
        if (a20 < smin) then
          indx2 = 1; ctem2 = 0.5_dp * (cc10 + cc30)
          if(recovered_branch)ctem2=cc20
        end if
        return
      end if
      dc = abs(c3 - c1)
    end do

    if (a2 < smin) then
      indx1 = 1; ctem1 = 0.5_dp * (c1 + c3)
      if(recovered_main)ctem1=c2
    end if
  end subroutine rootfinder_n_love

  subroutine search_surface_root_love(model, wsl, st, omega, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer :: i, indx1, indx2
    real(dp) :: tem1, tem2, croot, croot2
    real(dp) :: ctrip(3), ftrip(3)
    complex(dp) :: dsp
    logical :: ok, found

    do i = 1, st%nccc - 1
      call secfun_l(model, wsl, st%ccc(i), omega, dsp, ok)
      if (.not. ok) cycle
      tem1 = real(dsp, kind=dp)
      call secfun_l(model, wsl, st%ccc(i+1), omega, dsp, ok)
      if (.not. ok) cycle
      tem2 = real(dsp, kind=dp)
      if (tem1 * tem2 < 0.0_dp) then
        call refine_love_root(model, wsl, omega, st%ccc(i), st%ccc(i+1), tem1, tem2, tol, smin, croot, found)
        if (found) call append_root(tol, roots, nroots, croot)
      end if
    end do

    do i = 1, st%nccc - 2
      ctrip(1) = st%ccc(i)
      ctrip(2) = st%ccc(i+1)
      ctrip(3) = st%ccc(i+2)
      call secfun_l(model, wsl, ctrip(1), omega, dsp, ok)
      if (.not. ok) cycle
      ftrip(1) = abs(dsp)
      call secfun_l(model, wsl, ctrip(2), omega, dsp, ok)
      if (.not. ok) cycle
      ftrip(2) = abs(dsp)
      call secfun_l(model, wsl, ctrip(3), omega, dsp, ok)
      if (.not. ok) cycle
      ftrip(3) = abs(dsp)
      if (ftrip(2) < ftrip(1) .and. ftrip(2) < ftrip(3)) then
        call rootfinder_love_abs(model, wsl, omega, ctrip, ftrip, tol, smin, croot, croot2, indx1, indx2)
        if (indx1 == 1) call append_root(tol, roots, nroots, croot)
        if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
      end if
    end do
  end subroutine search_surface_root_love

  subroutine search_interface_roots_love(model, wsl, st, omega, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer :: i, j, n, sign, ntemp, indx1, indx2
    real(dp) :: c1, c2, c3, temp(3), ctemp(3), ctem1, ctem2
    complex(dp) :: dsp
    logical :: ok

    do i = 1, st%nccc - 2
      c1 = st%ccc(i)
      c2 = st%ccc(i+1)
      c3 = st%ccc(i+2)
      ntemp = 0
      do j = 1, model%nly - 1
        n = st%indent(j)
        if (model%vs(n) > c1) cycle
        ctemp(1) = c1
        call secfun_nl(model, wsl, n, ctemp(1), omega, dsp, ok)
        if (.not. ok) cycle
        temp(1) = abs(dsp)
        ctemp(2) = c2
        call secfun_nl(model, wsl, n, ctemp(2), omega, dsp, ok)
        if (.not. ok) cycle
        temp(2) = abs(dsp)
        ctemp(3) = c3
        call secfun_nl(model, wsl, n, ctemp(3), omega, dsp, ok)
        if (.not. ok) cycle
        temp(3) = abs(dsp)
        sign = 0
        if (temp(2) < temp(1) .and. temp(2) < temp(3)) then
          call rootfinder_n_love(model, wsl, n, omega, ctemp, temp, tol, smin, ctem1, ctem2, indx1, indx2)
          if (indx1 == 1) then
            call append_root(tol, roots, nroots, ctem1); sign = sign + 1
          end if
          if (indx2 == 1) then
            call append_root(tol, roots, nroots, ctem2); sign = sign + 1
          end if
        end if
        ntemp = ntemp + sign
        if (ntemp >= 3) exit
      end do
    end do
  end subroutine search_interface_roots_love

  subroutine scan_roots_love(model, wsl, st, omega, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer, parameter :: np_max = (MAX_SCAN_POINTS + 5000)*4
    integer, parameter :: nl_max = 64
    integer, parameter :: n_branch = 1000
    integer :: i, j, n, npts, indx1, indx2, nly_m1, iw, iw_prev, iw_pprev
    integer :: n_initial, k_lo_f, k_hi_f, k_pass, ibis, n_mid_count
    integer :: nbr, kb
    integer :: full_scan_points, diagnostic_status
    character(len=8) :: scan_diagnostic
    integer :: uniform_pass, probe_pass
    integer :: ncached, ic, ip, np_global, nout, alloc_status
    integer, allocatable :: probe_map(:), probe_pos(:)
    real(dp), allocatable :: first_grid(:), probe_values(:,:)
    logical, allocatable :: refine_interval(:)
    logical :: adaptive_scan
    character(len=16) :: refinement_mode
    real(dp) :: cmin, cmax, c_cur, dc_init, dc_try, app0, freq_hz
    real(dp) :: delta_branch, c_extra, c_branch_lo, ncf_branch_lo
    real(dp) :: nc_a2, nc_b2, cl2, cr2, cm2, dc5
    real(dp), allocatable :: cpts(:)
    real(dp) :: fre_prev, fre_cur, fab_pprev, fab_prev, fab_cur
    real(dp) :: cpt_pprev, cpt_prev
    real(dp) :: fab_nr_w(nl_max, 3)
    real(dp) :: cvals(3), fvals(3), croot1, croot2, y1, y2
    complex(dp) :: dsp
    logical :: ok, found

    allocate(cpts(np_max))
    refinement_mode=''
    call get_environment_variable('GRTM_SW_REFINEMENT',refinement_mode)
    probe_pass=2
    if(trim(refinement_mode)=='adaptive_first')probe_pass=1
    adaptive_scan=(trim(refinement_mode)=='adaptive' .or. &
      trim(refinement_mode)=='adaptive_first') .and. model%xi_mode==0
    if(adaptive_scan)then
      allocate(first_grid(np_max),stat=alloc_status)
      if(alloc_status/=0)error stop 'Adaptive first-grid allocation failed'
    end if
    cmin = max(0.80_dp * st%v(1), st%v(1) - 0.1_dp)
    cmax = model%vs(model%nly)
    freq_hz = omega / (2.0_dp * PI)

    ! Build adaptive sample list: step governed by n_cf_love so |Δn_cf_love| ≤ 0.3 per interval.
    ! dc_init is computed once; each step restarts from dc_init so dc recovers after cutoffs.
    npts = 0
    if (freq_hz < 0.12_dp .or. st%nnnn < 3) then
      ! Reuse the dense low-frequency candidate band from c_interval_love.
      if(st%nccc>np_max)error stop 'Scan workspace cannot hold initial grid'
      npts = min(st%nccc, np_max)
      if (npts > 0) cpts(1:npts) = st%ccc(1:npts)
    else
      c_cur = cmin
      dc_init = (cmax - cmin) / max(2.0_dp, n_cf_love(model, cmax, omega) + 2.0_dp)
      do while (npts < np_max)
        npts = npts + 1
        cpts(npts) = c_cur
        if (c_cur >= cmax - 1.0e-12_dp * (cmax - cmin)) exit
        app0   = n_cf_love(model, c_cur, omega)
        dc_try = min(dc_init, cmax - c_cur)
        do while (dc_try > 1.0e-10_dp * (cmax - cmin))
          if (abs(n_cf_love(model, c_cur + dc_try, omega) - app0) <= 0.3_dp) exit
          dc_try = dc_try * 0.618_dp
        end do
        c_cur = c_cur + dc_try
        if (c_cur > cmax) c_cur = cmax
      end do
    if(cpts(npts)<cmax-1e-12_dp*(cmax-cmin))error stop 'Adaptive scan stopped before upper boundary'
    end if

    ! Integer-crossing refinement for Love: same logic as Rayleigh but using n_cf_love.
    n_initial = npts
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf_love(model, cpts(1), omega)
    do i = 1, n_initial - 1
      if (npts + 5 > np_max)error stop 'Scan workspace exhausted during integer refinement'
      nc_a2 = nc_b2
      nc_b2 = n_cf_love(model, cpts(i + 1), omega)
      k_lo_f = floor(nc_a2)
      k_hi_f = floor(nc_b2)
      do k_pass = k_lo_f + 1, k_hi_f
        if (npts + 5 > np_max)error stop 'Scan workspace exhausted during integer refinement'
        cl2 = cpts(i); cr2 = cpts(i + 1)
        do ibis = 1, 30
          cm2 = 0.5_dp * (cl2 + cr2)
          if (n_cf_love(model, cm2, omega) < real(k_pass, dp)) then
            cl2 = cm2
          else
            cr2 = cm2
          end if
        end do
        cm2 = 0.5_dp * (cl2 + cr2)
        dc5 = (cpts(i + 1) - cpts(i)) * 0.125_dp
        cpts(npts + 1) = max(cpts(i),     cm2 - 2.0_dp * dc5)
        cpts(npts + 2) = max(cpts(i),     cm2 -          dc5)
        cpts(npts + 3) =                  cm2
        cpts(npts + 4) = min(cpts(i + 1), cm2 +          dc5)
        cpts(npts + 5) = min(cpts(i + 1), cm2 + 2.0_dp * dc5)
        npts = npts + 5
      end do
    end do
    if (npts > n_initial) call sort_real(cpts, npts)

    ! Midpoint fill for Love: same logic as Rayleigh but using n_cf_love.
    n_initial = npts
    n_mid_count = 0
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf_love(model, cpts(1), omega)
    do i = 1, n_initial - 1
      if (npts + 1 > np_max)error stop 'Scan workspace exhausted during midpoint refinement'
      nc_a2 = nc_b2
      nc_b2 = n_cf_love(model, cpts(i + 1), omega)
      if (abs(nc_b2 - nc_a2) > 0.05_dp) then
        cpts(npts + 1) = 0.5_dp * (cpts(i) + cpts(i + 1))
        npts = npts + 1
        n_mid_count = n_mid_count + 1
      end if
    end do
    if (n_mid_count > 0) call sort_real(cpts, npts)

    ! Supplement the scan near the halfspace branch point. Love roots can lie
    ! in a very narrow band below cmax even when n_cf changes slowly there.
    ! Always append the branch band before midpoint refinement so the low-speed
    ! grid is identical to full discovery. Apply the WKB estimate only afterwards.
    delta_branch = min(0.5_dp * (cmax - cmin) / max(1.0_dp, n_cf_love(model, cmax, omega) + 1.0_dp), &
                       0.1_dp)
    c_branch_lo = cmax - delta_branch
    ncf_branch_lo = n_cf_love(model, c_branch_lo, omega)
    nbr = 0
    if (.true.) then
      do kb = 1, n_branch
        if (npts + nbr >= np_max)error stop 'Scan workspace exhausted during branch refinement'
        c_extra = cmax - delta_branch * real(n_branch - kb + 1, dp) / real(n_branch, dp)
        if (c_extra > cmin + 1.0e-10_dp * (cmax - cmin)) then
          nbr = nbr + 1
          cpts(npts + nbr) = c_extra
        end if
      end do
      npts = npts + nbr
      if (nbr > 0) call sort_real(cpts, npts)
    end if

    ! Merge c_interval_love candidates with the adaptive grid before the
    ! single-propagation streaming pass; near-duplicates are one scan point.
    call merge_scan_points(cpts, npts, st%ccc, st%nccc, max(tol, 10.0_dp * model%tolmin))
    call add_critical_side_points(model,.true.,cpts,npts)
    do uniform_pass=1,2
      if(adaptive_scan .and. uniform_pass==probe_pass)then
        ncached=npts
        first_grid(1:ncached)=cpts(1:ncached)
      end if
      n_initial=npts
      do i=1,n_initial-1
        if(cpts(i+1)-cpts(i)<=32*epsilon(1._dp)*max(1._dp,abs(cpts(i))))cycle
        if(npts>=np_max)error stop 'Supplemental scan capacity exhausted'
        npts=npts+1;cpts(npts)=(cpts(i)+cpts(i+1))*.5_dp
      end do
      call sort_real(cpts,npts)
    end do


    full_scan_points=npts
    if (model%search_budget_l > 0) then
      do i = 1, npts
        if (n_cf_love(model, cpts(i), omega) > real(model%search_budget_l, dp) + 1.0_dp) then
          npts = min(npts,i+2); exit
        end if
      end do
    end if

    ! Streaming single-pass: call grtc_sh once per c-point via secfun_l, then extract
    ! per-layer values using the already-populated workspace (secfun_nl_ws).

    ! Keep the global2 coordinates and budget boundary unchanged. Probe the
    ! global1 subset (adaptive), or the original merged grid (adaptive_first).
    ! Marked probe intervals retain every original global2 descendant.
    ! All arrays belong to this frequency task; no cross-thread cache is used.
    if(adaptive_scan .and. npts>=3)then
      np_global=npts
      allocate(probe_map(npts),probe_pos(npts),stat=alloc_status)
      if(alloc_status/=0)error stop 'Adaptive point-map allocation failed'
      probe_map=0
      ic=1;ip=0
      do i=1,npts
        do while(ic<ncached)
          if(first_grid(ic)>=cpts(i))exit
          ic=ic+1
        end do
        if(first_grid(ic)==cpts(i) .or. i==1 .or. i==npts)then
          ip=ip+1;probe_map(i)=ip;probe_pos(ip)=i
        end if
      end do
      ncached=ip
      allocate(probe_values(0:model%nly,ncached),refine_interval(ncached-1),stat=alloc_status)
      if(alloc_status/=0)error stop 'Adaptive probe-cache allocation failed'
      do ip=1,ncached
        call secfun_l(model, wsl, cpts(probe_pos(ip)), omega, dsp, ok)
        if(ok)then
          probe_values(0,ip)=real(dsp,dp);probe_values(1,ip)=abs(dsp)
        else
          probe_values(0,ip)=0;probe_values(1,ip)=1.e30_dp
        end if
        do j=1,model%nly-1
          call secfun_nl_ws(model, wsl, st%indent(j), omega, dsp, ok)
          probe_values(j+1,ip)=merge(abs(dsp),1.e30_dp,ok)
        end do
      end do
      call mark_local_refinement(model,cpts(probe_pos(1:ncached)),probe_values, &
        cmax-delta_branch,refine_interval)
      nout=0;ip=1
      do i=1,np_global
        if(probe_map(i)>0)ip=probe_map(i)
        if(probe_map(i)==0)then
          if(.not.refine_interval(min(ip,ncached-1)))cycle
        end if
        nout=nout+1;cpts(nout)=cpts(i);probe_map(nout)=probe_map(i)
      end do
      npts=nout
    else
      adaptive_scan=.false.
    end if

    scan_diagnostic=''
    call get_environment_variable('GRTM_SW_SEARCH_DIAGNOSTIC',scan_diagnostic,status=diagnostic_status)
    if(trim(scan_diagnostic)=='1')then
      !$OMP CRITICAL(grtm_search_diagnostic)
      if(adaptive_scan)write(*,*) 'GRTM_ADAPT L f,full2_full,full2_bounded,probe_count,retained:', &
        omega/(2*PI),full_scan_points,np_global,ncached,npts
      write(*,*) 'GRTM_SCAN L f,budget,npts,full_npts:',omega/(2*PI),model%search_budget_l,npts,full_scan_points
      !$OMP END CRITICAL(grtm_search_diagnostic)
    end if

    nly_m1 = model%nly - 1
    if(nly_m1>nl_max)error stop 'Interface scan workspace exhausted'
    if (npts < 2) return

    if(adaptive_scan)then
      ic=probe_map(1)
    else
      ic=0
    end if
    if(ic>0)then
      fre_prev=probe_values(0,ic);fab_prev=probe_values(1,ic)
      fab_nr_w(1:nly_m1,1)=probe_values(2:model%nly,ic)
    else
    call secfun_l(model, wsl, cpts(1), omega, dsp, ok)
    if (ok) then; fre_prev = real(dsp,dp); fab_prev = abs(dsp)
    else;         fre_prev = 0.0_dp;       fab_prev = 1.0e30_dp; end if
    fab_pprev = 1.0e30_dp
    do j = 1, nly_m1
      call secfun_nl_ws(model, wsl, st%indent(j), omega, dsp, ok)
      fab_nr_w(j, 1) = merge(abs(dsp), 1.0e30_dp, ok)
    end do
    end if
    fab_pprev=1.e30_dp
    cpt_prev = cpts(1); cpt_pprev = cpts(1)

    do i = 2, npts
      iw      = mod(i-1, 3) + 1
      iw_prev = mod(i-2, 3) + 1

      if(adaptive_scan)then
        ic=probe_map(i)
      else
        ic=0
      end if
      if(ic>0)then
        fre_cur=probe_values(0,ic);fab_cur=probe_values(1,ic)
        fab_nr_w(1:nly_m1,iw)=probe_values(2:model%nly,ic)
      else
      call secfun_l(model, wsl, cpts(i), omega, dsp, ok)
      if (ok) then; fre_cur = real(dsp,dp); fab_cur = abs(dsp)
      else;         fre_cur = 0.0_dp;       fab_cur = 1.0e30_dp; end if

      do j = 1, nly_m1
        call secfun_nl_ws(model, wsl, st%indent(j), omega, dsp, ok)
        fab_nr_w(j, iw) = merge(abs(dsp), 1.0e30_dp, ok)
      end do
      end if

      if (fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
        y1 = fre_prev; y2 = fre_cur
        if (y1 * y2 < 0.0_dp) then
          call refine_love_root(model, wsl, omega, cpt_prev, cpts(i), y1, y2, &
               tol, smin, croot1, found)
          if (found) call append_root(tol, roots, nroots, croot1)
        end if
      end if

      if (i >= 3) then
        iw_pprev = mod(i-3, 3) + 1

        if (fab_pprev < 1.0e29_dp .and. fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
          if (fab_prev < fab_pprev .and. fab_prev < fab_cur) then
            cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
            fvals(1) = fab_pprev;  fvals(2) = fab_prev; fvals(3) = fab_cur
            call rootfinder_love_abs(model, wsl, omega, cvals, fvals, tol, smin, &
                 croot1, croot2, indx1, indx2)
            if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
            if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
          end if
        end if

        do j = 1, nly_m1
          if (fab_nr_w(j,iw_pprev) < 1.0e29_dp .and. fab_nr_w(j,iw_prev) < 1.0e29_dp .and. &
              fab_nr_w(j,iw)       < 1.0e29_dp) then
            if (fab_nr_w(j,iw_prev) < fab_nr_w(j,iw_pprev) .and. &
                fab_nr_w(j,iw_prev) < fab_nr_w(j,iw)) then
              n = st%indent(j)
              cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
              fvals(1) = fab_nr_w(j,iw_pprev); fvals(2) = fab_nr_w(j,iw_prev); fvals(3) = fab_nr_w(j,iw)
              call rootfinder_n_love(model, wsl, n, omega, cvals, fvals, tol, smin, &
                   croot1, croot2, indx1, indx2)
              if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
              if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
            end if
          end if
        end do
      end if

      fab_pprev = fab_prev; fab_prev = fab_cur
      fre_prev  = fre_cur
      cpt_pprev = cpt_prev; cpt_prev = cpts(i)
    end do
  end subroutine scan_roots_love

  ! Phase 2 helper for Love: narrow-window adaptive scan over [c_lo, c_hi].
  ! Mirror of dense_rescan_roots_range but using Love kernel functions.
  subroutine dense_rescan_roots_range_love(model, wsl, st, omega, c_lo, c_hi, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, c_lo, c_hi, tol, smin
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer :: np_max
    integer, parameter :: nl_max = 64
    integer :: i, j, n, npts, indx1, indx2, nly_m1, iw, iw_prev, iw_pprev
    integer :: n_initial, k_lo_f, k_hi_f, k_pass, ibis, n_mid_count
    real(dp) :: c_cur, dc_init, dc_try, app0
    real(dp) :: nc_a2, nc_b2, cl2, cr2, cm2, dc5
    real(dp), allocatable :: cpts(:)
    real(dp) :: fre_prev, fre_cur, fab_pprev, fab_prev, fab_cur
    real(dp) :: cpt_pprev, cpt_prev
    real(dp) :: fab_nr_w(nl_max, 3)
    real(dp) :: cvals(3), fvals(3), croot1, croot2, y1, y2
    complex(dp) :: dsp
    logical :: ok, found

    if (c_hi <= c_lo + 1.0e-12_dp * max(1.0_dp, abs(c_hi))) return

    nc_a2=abs(n_cf_love(model,c_hi,omega)-n_cf_love(model,c_lo,omega))
    if(.not.finite_real(nc_a2))error stop 'Nonfinite WKB span in dense scan'
    if(nc_a2>real(huge(np_max)/200-2,dp))error stop 'Dense scan capacity integer overflow'
    np_max=max(2000,200*(ceiling(nc_a2)+1))
    allocate(cpts(np_max))
    npts = 0
    c_cur = c_lo
    dc_init = (c_hi - c_lo) / max(2.0_dp, &
              (n_cf_love(model, c_hi, omega) - n_cf_love(model, c_lo, omega)) * 10.0_dp + 4.0_dp)
    dc_init = max(dc_init, 1.0e-8_dp * (c_hi - c_lo))
    do while (npts < np_max)
      npts = npts + 1
      cpts(npts) = c_cur
      if (c_cur >= c_hi - 1.0e-12_dp * (c_hi - c_lo)) exit
      app0   = n_cf_love(model, c_cur, omega)
      dc_try = min(dc_init, c_hi - c_cur)
      do while (dc_try > 1.0e-10_dp * (c_hi - c_lo))
        if (abs(n_cf_love(model, c_cur + dc_try, omega) - app0) <= 0.1_dp) exit
        dc_try = dc_try * 0.618_dp
      end do
      c_cur = c_cur + dc_try
      if (c_cur > c_hi) c_cur = c_hi
    end do
    if(cpts(npts)<c_hi-1e-12_dp*(c_hi-c_lo))error stop 'Dense scan stopped before upper boundary'

    n_initial = npts
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf_love(model, cpts(1), omega)
    do i = 1, n_initial - 1
      nc_a2 = nc_b2
      nc_b2 = n_cf_love(model, cpts(i + 1), omega)
      k_lo_f = floor(nc_a2)
      k_hi_f = floor(nc_b2)
      do k_pass = k_lo_f + 1, k_hi_f
        if (npts + 5 > np_max)error stop 'Scan workspace exhausted during integer refinement'
        cl2 = cpts(i); cr2 = cpts(i + 1)
        do ibis = 1, 30
          cm2 = 0.5_dp * (cl2 + cr2)
          if (n_cf_love(model, cm2, omega) < real(k_pass, dp)) then
            cl2 = cm2
          else
            cr2 = cm2
          end if
        end do
        cm2 = 0.5_dp * (cl2 + cr2)
        dc5 = (cpts(i + 1) - cpts(i)) * 0.125_dp
        cpts(npts + 1) = max(cpts(i),     cm2 - 2.0_dp * dc5)
        cpts(npts + 2) = max(cpts(i),     cm2 -          dc5)
        cpts(npts + 3) =                  cm2
        cpts(npts + 4) = min(cpts(i + 1), cm2 +          dc5)
        cpts(npts + 5) = min(cpts(i + 1), cm2 + 2.0_dp * dc5)
        npts = npts + 5
      end do
    end do
    if (npts > n_initial) call sort_real(cpts, npts)

    n_initial = npts
    n_mid_count = 0
    ! Adjacent intervals share an endpoint; keep its exact WKB value.
    if (n_initial >= 2) nc_b2 = n_cf_love(model, cpts(1), omega)
    do i = 1, n_initial - 1
      nc_a2 = nc_b2
      nc_b2 = n_cf_love(model, cpts(i + 1), omega)
      if (abs(nc_b2 - nc_a2) > 0.02_dp) then
        if (npts + 1 > np_max)error stop 'Dense scan workspace exhausted during midpoint refinement'
        cpts(npts + 1) = 0.5_dp * (cpts(i) + cpts(i + 1))
        npts = npts + 1
        n_mid_count = n_mid_count + 1
      end if
    end do
    if (n_mid_count > 0) call sort_real(cpts, npts)

    nly_m1 = model%nly - 1
    if(nly_m1>nl_max)error stop 'Interface scan workspace exhausted'
    if (npts < 2) return

    call secfun_l(model, wsl, cpts(1), omega, dsp, ok)
    if (ok) then; fre_prev = real(dsp,dp); fab_prev = abs(dsp)
    else;         fre_prev = 0.0_dp;       fab_prev = 1.0e30_dp; end if
    fab_pprev = 1.0e30_dp
    do j = 1, nly_m1
      call secfun_nl_ws(model, wsl, st%indent(j), omega, dsp, ok)
      fab_nr_w(j, 1) = merge(abs(dsp), 1.0e30_dp, ok)
    end do
    cpt_prev = cpts(1); cpt_pprev = cpts(1)

    do i = 2, npts
      iw      = mod(i-1, 3) + 1
      iw_prev = mod(i-2, 3) + 1

      call secfun_l(model, wsl, cpts(i), omega, dsp, ok)
      if (ok) then; fre_cur = real(dsp,dp); fab_cur = abs(dsp)
      else;         fre_cur = 0.0_dp;       fab_cur = 1.0e30_dp; end if

      do j = 1, nly_m1
        call secfun_nl_ws(model, wsl, st%indent(j), omega, dsp, ok)
        fab_nr_w(j, iw) = merge(abs(dsp), 1.0e30_dp, ok)
      end do

      if (fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
        y1 = fre_prev; y2 = fre_cur
        if (y1 * y2 < 0.0_dp) then
          call refine_love_root(model, wsl, omega, cpt_prev, cpts(i), y1, y2, &
               tol, smin, croot1, found)
          if (found) call append_root(tol, roots, nroots, croot1)
        end if
      end if

      if (i >= 3) then
        iw_pprev = mod(i-3, 3) + 1
        if (fab_pprev < 1.0e29_dp .and. fab_prev < 1.0e29_dp .and. fab_cur < 1.0e29_dp) then
          if (fab_prev < fab_pprev .and. fab_prev < fab_cur) then
            cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
            fvals(1) = fab_pprev;  fvals(2) = fab_prev; fvals(3) = fab_cur
            call rootfinder_love_abs(model, wsl, omega, cvals, fvals, tol, smin, &
                 croot1, croot2, indx1, indx2)
            if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
            if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
          end if
        end if
        do j = 1, nly_m1
          if (fab_nr_w(j,iw_pprev) < 1.0e29_dp .and. fab_nr_w(j,iw_prev) < 1.0e29_dp .and. &
              fab_nr_w(j,iw)       < 1.0e29_dp) then
            if (fab_nr_w(j,iw_prev) < fab_nr_w(j,iw_pprev) .and. &
                fab_nr_w(j,iw_prev) < fab_nr_w(j,iw)) then
              n = st%indent(j)
              cvals(1) = cpt_pprev; cvals(2) = cpt_prev; cvals(3) = cpts(i)
              fvals(1) = fab_nr_w(j,iw_pprev); fvals(2) = fab_nr_w(j,iw_prev); fvals(3) = fab_nr_w(j,iw)
              call rootfinder_n_love(model, wsl, n, omega, cvals, fvals, tol, smin, &
                   croot1, croot2, indx1, indx2)
              if (indx1 == 1) call append_root(tol, roots, nroots, croot1)
              if (indx2 == 1) call append_root(tol, roots, nroots, croot2)
            end if
          end if
        end do
      end if

      fab_pprev = fab_prev; fab_prev = fab_cur
      fre_prev  = fre_cur
      cpt_pprev = cpt_prev; cpt_prev = cpts(i)
    end do
  end subroutine dense_rescan_roots_range_love

  subroutine finalize_love_roots(model, wsl, st, omega, tol, roots, nroots, modecutoff)
    ! Interface secular functions are useful for locating candidate windows, but
    ! a minimum can coincide with a pole of the surface representation rather
    ! than a distinct mode.  Keep ordinary interface-localized roots (for which
    ! the alternate representation may be O(1)), and reject only gross poles.
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    integer, intent(in) :: modecutoff
    integer :: i, nvalid
    complex(dp) :: dsp
    logical :: ok

    nvalid = 0
    do i = 1, nroots
      call secfun_l(model, wsl, roots(i), omega, dsp, ok)
      if (.not. ok .or. abs(dsp) > LOVE_SURFACE_POLE_LIMIT) cycle
      nvalid = nvalid + 1
      roots(nvalid) = roots(i)
    end do
    if (nvalid < size(roots)) roots(nvalid + 1:) = 0.0_dp
    nroots = nvalid
    call finalize_roots(model, st, tol, roots, nroots, modecutoff)
  end subroutine finalize_love_roots

  subroutine search_roots_love(model, wsl, st, freq_hz, tol, smin, roots, nroots)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: freq_hz, tol, smin
    real(dp), intent(out) :: roots(:)
    integer, intent(out) :: nroots
    integer :: i, n_exp_p2, k_miss, ibis2
    real(dp) :: omega, n_wkb_hi, c_b_lo2, c_b_hi2, c_b_mid2, slot_w
    real(dp) :: vs_min_love

    roots = 0.0_dp
    nroots = 0
    omega = 2.0_dp * PI * freq_hz
    call c_interval_love(model, st, omega)
    ! One adaptive scan evaluates the surface determinant and all interface
    ! determinants. secfun_nl_ws reuses the SH workspace from secfun_l.
    call scan_roots_love(model, wsl, st, omega, tol, smin, roots, nroots)
    call finalize_love_roots(model, wsl, st, omega, tol, roots, nroots, model%n_modecutoff_love)

    ! Phase 2: mode birth detection for Love.
    n_wkb_hi = n_cf_love(model, model%vs(model%nly), omega)
    n_exp_p2 = floor(n_wkb_hi) + 1
    if (model%n_modecutoff_love > 0) n_exp_p2 = min(n_exp_p2, model%n_modecutoff_love)
    if (model%search_budget_l > 0) n_exp_p2 = min(n_exp_p2, model%search_budget_l+1)
    if (nroots < n_exp_p2) then
      vs_min_love = huge(1.0_dp)
      do ibis2 = 1, model%nly - 1
        if (model%vs(ibis2) > 0.0_dp) vs_min_love = min(vs_min_love, model%vs(ibis2))
      end do
      do k_miss = nroots + 1, n_exp_p2
        c_b_lo2 = vs_min_love
        c_b_hi2 = model%vs(model%nly)
        do ibis2 = 1, 50
          c_b_mid2 = 0.5_dp * (c_b_lo2 + c_b_hi2)
          if (n_cf_love(model, c_b_mid2, omega) < real(k_miss, dp)) then
            c_b_lo2 = c_b_mid2
          else
            c_b_hi2 = c_b_mid2
          end if
        end do
        c_b_mid2 = 0.5_dp * (c_b_lo2 + c_b_hi2)
        slot_w = (model%vs(model%nly) - vs_min_love) / max(1.0_dp, n_wkb_hi + 1.0_dp)
        call dense_rescan_roots_range_love(model, wsl, st, omega, &
             max(vs_min_love, c_b_mid2 - 1.5_dp * slot_w), &
             min(model%vs(model%nly), c_b_mid2 + 0.1_dp * slot_w), &
             tol, smin, roots, nroots)
      end do
      call finalize_love_roots(model, wsl, st, omega, tol, roots, nroots, model%n_modecutoff_love)
    end if

    ! Phase 2b: consecutive-root gap fill (Love).
    ibis2 = nroots
    if (ibis2 >= 2) then
      call sort_real(roots, nroots)
      do i = 1, ibis2 - 1
        n_wkb_hi = n_cf_love(model, roots(i + 1), omega)
        slot_w   = n_cf_love(model, roots(i),     omega)
        if (floor(n_wkb_hi) - floor(slot_w) >= 2) then
          call dense_rescan_roots_range_love(model, wsl, st, omega, roots(i), roots(i + 1), &
               tol, smin, roots, nroots)
        end if
      end do
      if (nroots > ibis2) then
        call finalize_love_roots(model, wsl, st, omega, tol, roots, nroots, model%n_modecutoff_love)
      end if
    end if
  end subroutine search_roots_love

  subroutine seed_rescan_love(model, wsl, st, omega, tol, smin, prev_roots, nprev, roots, nroots, capacity_exhausted)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin
    real(dp), intent(in) :: prev_roots(:)
    integer, intent(in) :: nprev
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    logical, intent(out), optional :: capacity_exhausted
    integer :: i, j, nlocal
    real(dp) :: cmin, cmax, width, c0, c_lo, c_hi, probe, f_lo, f_hi
    real(dp) :: local_roots(size(roots))
    complex(dp) :: dsp_lo, dsp_hi, dsp_root
    logical :: ok_lo, ok_hi, ok_root

    if (present(capacity_exhausted)) capacity_exhausted = .false.
    if (nprev <= 0) return
    cmin = huge(1.0_dp)
    do i = 1, model%nly - 1
      if (model%vs(i) > 0.0_dp) cmin = min(cmin, model%vs(i))
    end do
    cmax = model%vs(model%nly)
    width = 0.05_dp * (cmax - cmin) / max(1.0_dp, real(nprev, dp))
    width = max(width, 32.0_dp * tol)
    do i = 1, min(nprev, size(prev_roots))
      c0 = prev_roots(i)
      if (.not. finite_real(c0)) cycle
      if (c0 <= cmin + width .or. c0 >= cmax - width) cycle
      c_lo = max(cmin, c0 - width)
      c_hi = min(cmax, c0 + width)
      if (c_hi > c_lo + 4.0_dp * tol) then
        local_roots = 0.0_dp; nlocal = 0
        call dense_rescan_roots_range_love(model, wsl, st, omega, c_lo, c_hi, tol, smin, local_roots, nlocal)
        if (present(capacity_exhausted)) then
          if (nlocal >= size(local_roots)) capacity_exhausted = .true.
        end if
        do j = 1, nlocal
          if (abs(local_roots(j) - c0) <= 0.5_dp * width) then
            probe = max(2.0_dp * tol, min(0.05_dp * width, 1.0e-5_dp * (cmax-cmin)))
            call secfun_l(model, wsl, max(cmin, local_roots(j)-probe), omega, dsp_lo, ok_lo)
            call secfun_l(model, wsl, min(cmax, local_roots(j)+probe), omega, dsp_hi, ok_hi)
            call secfun_l(model, wsl, local_roots(j), omega, dsp_root, ok_root)
            f_lo = real(dsp_lo, dp); f_hi = real(dsp_hi, dp)
            if (ok_root .and. abs(dsp_root) < smin .and. ok_lo .and. ok_hi .and. &
                finite_real(f_lo) .and. finite_real(f_hi) .and. &
                ((f_lo < 0.0_dp .and. f_hi > 0.0_dp) .or. (f_lo > 0.0_dp .and. f_hi < 0.0_dp))) &
              call append_root(tol, roots, nroots, local_roots(j))
          end if
        end do
      end if
    end do
    if (present(capacity_exhausted)) then
      if (nroots >= size(roots)) capacity_exhausted = .true.
    end if
  end subroutine seed_rescan_love


  ! Cheap opt-in continuation: nine surface probes per history root.
  ! Failure leaves a missing candidate and the existing block gate runs global.
  ! No interface/dense scan is performed on this path.
  subroutine seed_bracket_love(model, wsl, st, omega, tol, smin, prev_roots, nprev, roots, nroots, capacity_exhausted)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: omega, tol, smin, prev_roots(:)
    integer, intent(in) :: nprev
    real(dp), intent(inout) :: roots(:)
    integer, intent(inout) :: nroots
    logical, intent(out), optional :: capacity_exhausted
    real(dp) :: cmin, cmax, width, c0, grid(9), values(9), local_tol, probe
    real(dp) :: candidate, best, best_distance, f_lo, f_hi
    complex(dp) :: dsp, dsp_lo, dsp_hi
    logical :: finite(9), ok, ok_lo, ok_hi, found
    integer :: i, j

    if (present(capacity_exhausted)) capacity_exhausted = .false.
    if (nprev <= 0) return
    cmin = minval(model%vs, mask=model%vs > 0.0_dp)
    cmax = model%vs(model%nly)
    if (.not. finite_real(cmin) .or. cmax <= cmin .or. tol <= 0.0_dp) return
    width = max(0.05_dp*(cmax-cmin)/max(1.0_dp,real(nprev,dp)), 32.0_dp*tol)
    local_tol = min(tol, 1.0e-10_dp)
    probe = max(2.0_dp*local_tol, min(0.05_dp*width, 1.0e-5_dp*(cmax-cmin)))
    do i = 1, min(nprev, size(prev_roots))
      c0 = prev_roots(i)
      if (.not. finite_real(c0)) cycle
      if (c0 <= cmin+width .or. c0 >= cmax-width) cycle
      do j = 1, 9
        grid(j) = c0 + (real(j-1,dp)/8.0_dp-0.5_dp)*width
        call secfun_l(model, wsl, grid(j), omega, dsp, ok)
        finite(j) = ok
        values(j) = real(dsp,dp)
      end do
      best = 0.0_dp; best_distance = huge(1.0_dp)
      do j = 1, 8
        if (.not. finite(j) .or. .not. finite(j+1)) cycle
        found = .false.; candidate = 0.0_dp
        if (values(j) == 0.0_dp) then
          candidate = grid(j); found = .true.
        else if (values(j+1) == 0.0_dp) then
          candidate = grid(j+1); found = .true.
        else if ((values(j) < 0.0_dp .and. values(j+1) > 0.0_dp) .or. &
                 (values(j) > 0.0_dp .and. values(j+1) < 0.0_dp)) then
          call refine_love_root(model, wsl, omega, grid(j), grid(j+1), values(j), values(j+1), &
                             local_tol, smin, candidate, found)
        end if
        if (.not. found) cycle
        if (abs(candidate-c0) > 0.5_dp*width) cycle
        call secfun_l(model, wsl, candidate, omega, dsp, ok)
        if (.not. ok) cycle
        if (abs(dsp) >= smin) cycle
        call secfun_l(model, wsl, candidate-probe, omega, dsp_lo, ok_lo)
        call secfun_l(model, wsl, candidate+probe, omega, dsp_hi, ok_hi)
        if (.not. ok_lo .or. .not. ok_hi) cycle
        f_lo = real(dsp_lo,dp); f_hi = real(dsp_hi,dp)
        if (.not. ((f_lo < 0.0_dp .and. f_hi > 0.0_dp) .or. &
                   (f_lo > 0.0_dp .and. f_hi < 0.0_dp))) cycle
        if (abs(candidate-c0) < best_distance) then
          best = candidate; best_distance = abs(candidate-c0)
        end if
      end do
      if (best > 0.0_dp) call append_root(tol, roots, nroots, best)
    end do
    if (present(capacity_exhausted)) capacity_exhausted = root_capacity_exhausted .or. nroots >= size(roots)
  end subroutine seed_bracket_love

  subroutine compute_love_frequency(model, wsl, st, frequency, tol, smin, roots, velocities, valid, root_count, &
                                        prev_roots, nprev, seed_only, history_roots, history_count, history_complete, &
                                        history_labels, outcome)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: frequency, tol, smin
    real(dp), intent(inout) :: roots(:)
    real(dp), intent(out) :: velocities(:)
    logical, intent(out) :: valid(:)
    integer, intent(out) :: root_count
    real(dp), intent(in), optional :: prev_roots(:)
    integer, intent(in), optional :: nprev
    logical, intent(in), optional :: seed_only
    real(dp), intent(out), optional :: history_roots(:)
    integer, intent(out), optional :: history_count, history_labels(:), outcome
    logical, intent(out), optional :: history_complete
    type(hvsr_model) :: history_model, discovery_model
    type(hgrt_workspace) :: ws
    integer :: j, kmode, max_modes, raw_count, capped_history_count
    real(dp) :: omega_i,refined_c,check_h,check_v,check_rr,check_ri,check_residual
    integer :: accepted_count, search_budget, full_budget, search_attempts, env_status, initial_budget
    character(len=32) :: search_option, search_diagnostic
    logical :: bounded_search
    logical :: candidate_accepted
    real(dp) :: raw_roots(size(roots))
    logical :: refinement_bound(size(roots))
    logical :: only_seed, keep_history, exhausted, output_exhausted

    discovery_model=model
    discovery_model%n_modecutoff=0;discovery_model%n_modecutoff_love=0
    max_modes = size(velocities)
    roots = 0.0_dp; root_count = 0
    velocities = 0.0_dp; valid = .false.
    only_seed = .false.
    if (present(seed_only)) only_seed = seed_only
    keep_history = present(history_roots) .and. present(history_count)
    if (present(history_count)) history_count = 0
    if (present(history_complete)) history_complete = .false.
    if (present(history_roots)) history_roots = 0.0_dp
    if (present(history_labels)) history_labels = 0
    if (present(outcome)) outcome = 0
    ! A homogeneous halfspace has no discrete Love modes. Return only after
    ! initializing every output; no finite-layer minimum speed exists to scan.
    if(model%nly==1)then
      if(present(history_complete))history_complete=.true.
      return
    end if
    omega_i = 2.0_dp * PI * frequency
    ! Separate discovery budget from the final output cap. The model physics,
    ! candidate capacity, root refinement and acceptance criteria stay unchanged.
    search_budget=0;search_attempts=0
    full_budget=max(1,floor(n_cf_love(model,model%vs(model%nly),omega_i)))
    search_option='';search_diagnostic=''
    call get_environment_variable('GRTM_SW_SEARCH',search_option,status=env_status)
    call get_environment_variable('GRTM_SW_SEARCH_DIAGNOSTIC',search_diagnostic,status=env_status)
    bounded_search=model%n_modecutoff_love>0.and..not.only_seed.and..not.keep_history.and..not.present(prev_roots)
    bounded_search=bounded_search.and.trim(search_option)/='full'
    if(bounded_search)then
      search_budget=model%n_modecutoff_love
      ! Optional smaller starting estimate exercises the same expansion path.
      search_option=''
      call get_environment_variable('GRTM_SW_INITIAL_BUDGET',search_option,status=env_status)
      if(env_status==0.and.len_trim(search_option)>0)then
        read(search_option,*,iostat=env_status)initial_budget
        if(env_status==0)then
          if(initial_budget>0)search_budget=min(search_budget,initial_budget)
        end if
      end if
      if(search_budget>=full_budget)search_budget=0
    end if
    do
    search_attempts=search_attempts+1
    discovery_model%search_budget_l=search_budget
    roots=0._dp;root_count=0
    exhausted = .false.; root_capacity_exhausted = .false.
    if (only_seed) then
      ! Seed-only calls must rebuild the current frequency state and start empty.
      call c_interval_love(model, st, omega_i)
      if (present(prev_roots) .and. present(nprev)) then
        if (frequency_root_fast) then
          call seed_bracket_love(model, wsl, st, omega_i, tol, smin, prev_roots, nprev, roots, root_count, exhausted)
        else
        call seed_rescan_love(model, wsl, st, omega_i, tol, smin, prev_roots, nprev, roots, root_count, exhausted)
        end if
      end if
      call finalize_love_roots(model, wsl, st, omega_i, tol, roots, root_count, 0)
      if (present(outcome)) outcome = 1
    else
      ! Keep the authoritative capped result exactly on the original search path.
      call search_roots_love(discovery_model, wsl, st, frequency, tol, smin, roots, root_count)
      if (present(prev_roots) .and. present(nprev)) then
        call seed_rescan_love(model, wsl, st, omega_i, tol, smin, prev_roots, nprev, roots, root_count)
        call finalize_love_roots(model, wsl, st, omega_i, tol, roots, root_count, 0)
      end if
    end if
    output_exhausted = root_capacity_exhausted
    if(output_exhausted)error stop 'GRTM internal root capacity exhausted; increase capacity'
    if (keep_history) then
      if (only_seed) then
        raw_count = min(root_count, size(history_roots))
        if (raw_count > 0) history_roots(1:raw_count) = roots(1:raw_count)
        exhausted = exhausted .or. root_count >= size(roots) .or. root_count > size(history_roots)
      else
        ! A separate untruncated scan supplies history. Its extra Phase 2 roots
        ! must never replace the original capped output at a global anchor.
        root_capacity_exhausted = .false.
        history_model = model
        history_model%n_modecutoff_love = 0
        call search_roots_love(history_model, wsl, st, frequency, tol, smin, history_roots, raw_count)
        exhausted = raw_count >= size(history_roots)
      end if
      exhausted = exhausted .or. output_exhausted .or. root_capacity_exhausted
      ! Capacity and cap semantics are separate checks. A full-history
      ! prefix differing from the authoritative capped scan is unsafe to reuse.
      exhausted = exhausted .or. floor(n_cf_love(model, model%vs(model%nly), omega_i))+1 >= size(history_roots)
      if (.not. only_seed) then
        capped_history_count = raw_count
        if (model%n_modecutoff_love > 0) capped_history_count = min(capped_history_count, model%n_modecutoff_love)
        if (capped_history_count /= root_count) then
          exhausted = .true.
        else if (root_count > 0) then
          if (any(abs(history_roots(1:root_count)-roots(1:root_count)) > 4.0_dp*tol)) exhausted = .true.
        end if
      end if
      history_count = raw_count
      if (present(history_labels)) then
        kmode = 0
        do j = 1, min(raw_count, size(history_labels))
          kmode = max(kmode + 1, floor(n_cf_love(model, history_roots(j), omega_i) - 0.45_dp) + 1)
          history_labels(j) = kmode
        end do
        exhausted = exhausted .or. raw_count > size(history_labels)
      end if
      if (present(history_complete)) history_complete = .not. exhausted
    end if
    if (only_seed) then
      call finalize_love_roots(model, wsl, st, omega_i, tol, roots, root_count, 0)
    end if
    raw_roots=roots
    do j=1,root_count
      refined_c=roots(j)
      call local_refine(model,ws,wsl,omega_i,tol,'L',refined_c,roots(:root_count),[(.true.,kmode=1,root_count)],refinement_bound(j))
      roots(j)=refined_c
    end do
    accepted_count=0
    do j=1,root_count
      call love_green(model,wsl,omega_i,roots(j),roots(j),roots(j),frequency,frequency,check_h,.true.,candidate_accepted,check_residual)
      ! A point clamped to its seed/neighbor/material refinement boundary is
      ! not a converged independent root, even if the physical residual passes.
      if(refinement_bound(j))then
        !$OMP CRITICAL(grtm_candidate_rejection)
        write(*,*) 'GRTM_REJECTED_CANDIDATE L reason=refinement_bound f,initial_c,c,residual,hit_bound,index,raw_count:', &
          frequency,raw_roots(j),roots(j),check_residual,refinement_bound(j),j,root_count
        !$OMP END CRITICAL(grtm_candidate_rejection)
        cycle
      end if
      if(candidate_accepted)then
        accepted_count=accepted_count+1
        roots(accepted_count)=roots(j)
      else
        !$OMP CRITICAL(grtm_candidate_rejection)
        write(*,*) 'GRTM_REJECTED_CANDIDATE L reason=boundary_residual f,initial_c,c,residual,hit_bound,index,raw_count:', &
          frequency,raw_roots(j),roots(j),check_residual,refinement_bound(j),j,root_count
        !$OMP END CRITICAL(grtm_candidate_rejection)
      end if
    end do
    call sort_real(roots,accepted_count)
    root_count=0
    do j=1,accepted_count
      if(root_count>0)then
        if(abs(roots(j)-roots(root_count))<=64*epsilon(1._dp)*max(1._dp,abs(roots(j))))cycle
      end if
      root_count=root_count+1;roots(root_count)=roots(j)
    end do
    if(trim(search_diagnostic)=='1')then
      !$OMP CRITICAL(grtm_search_diagnostic)
      write(*,*) 'GRTM_SEARCH L f,request,budget,attempt,accepted:',frequency,model%n_modecutoff_love,search_budget,search_attempts,root_count
      !$OMP END CRITICAL(grtm_search_diagnostic)
    end if
    ! One physically accepted guard mode protects the requested prefix from
    ! a root sitting at the estimated upper boundary. If the model has fewer
    ! modes, terminate only after the original full-range search has run.
    if(search_budget==0)exit
    ! A supplemental rescan may find roots beyond the main discovery window.
    ! Counts alone must not let a deliberately undersized initial estimate
    ! bypass the normal N-budget grid and its lower-root checks.
    if(search_budget>=model%n_modecutoff_love.and.root_count>model%n_modecutoff_love)exit
    if(search_budget>=full_budget/2)then
      search_budget=0
    else
      if(search_budget<model%n_modecutoff_love)then
        search_budget=min(model%n_modecutoff_love,2*search_budget)
      else
        search_budget=2*search_budget
      end if
    end if
    end do
    if(model%n_modecutoff_love>0)root_count=min(root_count,model%n_modecutoff_love)
    if(root_count<size(roots))roots(root_count+1:)=0._dp
    ! Preserve the existing WKB mode labels and monotone constraint.
    kmode = 0
    do j = 1, root_count
      kmode = j
      if (kmode > max_modes)error stop 'GRTM mode slot capacity exhausted; increase mode storage'
      velocities(kmode) = roots(j)
      valid(kmode) = .true.
    end do
    root_count = min(root_count, max_modes)
    if (verbose_progress) then
      !$OMP CRITICAL
      write(*,'(A,F8.3,A,I4)') 'Love freq ', frequency, ' Hz roots=', root_count
      !$OMP END CRITICAL
    end if
  end subroutine compute_love_frequency

  subroutine compute_love_dispersion_blocks(model, st, freqs, velocities, valid, root_counts, outcomes)
    type(hvsr_model), intent(in) :: model
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: freqs(:)
    real(dp), intent(out) :: velocities(:,:)
    logical, intent(out) :: valid(:,:)
    integer, intent(out) :: root_counts(:)
    integer, intent(out), optional :: outcomes(:)
    integer :: nf, max_modes, block_size, nblocks, root_capacity
    real(dp) :: max_wkb
    logical :: ordered

    nf = size(freqs); max_modes = size(velocities, 2)
    velocities = 0.0_dp; valid = .false.; root_counts = 0
    if (present(outcomes)) outcomes = 0
    if (nf <= 0) return
    block_size = max(2, frequency_root_block_size)
    nblocks = (nf + block_size - 1) / block_size
    ordered = all(finite_real(freqs)) .and. all(freqs > 0.0_dp)
    if (nf > 1) ordered = ordered .and. all(freqs(2:nf) > freqs(1:nf-1))
    ! Allocate history independently of the output mode cap. The WKB value
    ! sizes storage only; it is not evidence that all roots have been found.
    root_capacity = max_modes*8 + 256
    if (ordered) then
      max_wkb = n_cf_love(model, model%vs(model%nly), 2.0_dp*PI*maxval(freqs))
      if (finite_real(max_wkb)) then
        if (max_wkb >= 0.0_dp .and. max_wkb < real(huge(1)/4-257,dp)) then
          root_capacity = max(root_capacity, 4*(ceiling(max_wkb)+1)+256)
        else
          ordered = .false.
        end if
      else
        ordered = .false.
      end if
    end if
    !$OMP PARALLEL DEFAULT(NONE) SHARED(model, st, freqs, velocities, valid, root_counts, outcomes, &
    !$OMP& nf, max_modes, block_size, nblocks, ordered, root_capacity)
    block
      type(hlove_workspace) :: wsl_b
      type(hsearch_state) :: st_b
      real(dp), allocatable :: roots(:), prev_roots(:), history(:), audit_history(:), block_history(:,:)
      integer, allocatable :: labels(:), prev_labels(:), audit_labels(:), block_labels(:,:), block_count(:), block_reason(:)
      logical, allocatable :: prev_valid(:), audit_valid(:), block_complete(:)
      integer :: b, lo, hi, i, nprev, nraw, reason, nexpected, audit_count, audit_rejection
      real(dp) :: tol, smin, omega_i, cmin, cmax
      logical :: history_complete, prev_complete, audit_complete, audit_attempt, block_failed, block_seed_seen
      allocate(roots(root_capacity), prev_roots(root_capacity), history(root_capacity))
      allocate(labels(size(history)), prev_labels(size(history)), prev_valid(max_modes))
      allocate(audit_history(size(history)), audit_labels(size(history)), audit_valid(max_modes))
      allocate(block_history(root_capacity,block_size), block_labels(root_capacity,block_size))
      allocate(block_count(block_size), block_reason(block_size), block_complete(block_size))
      call alloc_hlove(model, wsl_b)
      !$OMP DO SCHEDULE(STATIC)
      do b = 1, nblocks
        lo = (b-1)*block_size + 1
        hi = min(nf, b*block_size)
        call copy_search_state(st, st_b)
        prev_roots = 0.0_dp; prev_labels = 0; prev_valid = .false.
        nprev = 0; prev_complete = .false.; block_failed = .false.; block_seed_seen = .false.
        do i = lo, hi
          tol  = model%tolmin + real(nf-i+1,dp) * (model%tolmax-model%tolmin) / real(max(1,nf),dp)
          smin = model%smin_min + real(i-1,dp) * (model%smin_max-model%smin_min) / real(max(1,nf),dp)
          reason = 1
          if (.not. ordered) then
            reason = 5
          else if (i == lo) then
            reason = 2
          else if (i == hi) then
            reason = 3
          else if (mod(i-lo, 4) == 0) then
            reason = 4
          else if (.not. prev_complete .or. nprev <= 0) then
            reason = 6
          else if ((freqs(i)-freqs(i-1))/freqs(i-1) > 0.10_dp) then
            reason = 7
          end if
          if (reason == 1) then
            call compute_love_frequency(model, wsl_b, st_b, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                 root_counts(i), prev_roots=prev_roots, nprev=nprev, seed_only=.true., &
                 history_roots=history, history_count=nraw, history_complete=history_complete, history_labels=labels)
            omega_i = 2.0_dp * PI * freqs(i)
            cmin = minval(model%vs, mask=model%vs > 0.0_dp)
            cmax = model%vs(model%nly)
            nexpected = floor(n_cf_love(model, cmax, omega_i)) + 1
            reason = seed_block_rejection(history, labels, nraw, history_complete, prev_roots, prev_labels, &
                                          nprev, prev_valid, valid(i,:), nexpected, cmin, cmax, tol)
          end if
          ! At periodic/end anchors evaluate continuation against the same
          ! frequency's global result. Disagreement is explicit, never hidden.
          audit_rejection = 0
          audit_attempt = (reason == 3 .or. reason == 4) .and. prev_complete .and. nprev > 0
          if (audit_attempt) then
            call compute_love_frequency(model, wsl_b, st_b, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                 root_counts(i), prev_roots=prev_roots, nprev=nprev, seed_only=.true., &
                 history_roots=audit_history, history_count=audit_count, history_complete=audit_complete, &
                 history_labels=audit_labels)
            audit_valid = valid(i,:)
            omega_i = 2.0_dp * PI * freqs(i)
            cmin = minval(model%vs, mask=model%vs > 0.0_dp)
            cmax = model%vs(model%nly)
            nexpected = floor(n_cf_love(model, cmax, omega_i)) + 1
            audit_rejection = seed_block_rejection(audit_history, audit_labels, audit_count, audit_complete, &
                 prev_roots, prev_labels, nprev, prev_valid, audit_valid, nexpected, cmin, cmax, tol)
          end if
          if (reason /= 1) then
            call compute_love_frequency(model, wsl_b, st_b, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                 root_counts(i), history_roots=history, history_count=nraw, history_complete=history_complete, &
                 history_labels=labels)
          end if
          if (audit_attempt .and. audit_rejection == 1) then
            if (.not. audit_complete .or. audit_count /= nraw) then
              reason = 16
            else if (any(audit_labels(1:nraw) /= labels(1:nraw)) .or. &
                     any(abs(audit_history(1:nraw)-history(1:nraw)) > 4.0_dp*tol) .or. &
                     any(audit_valid .neqv. valid(i,:))) then
              reason = 16
            end if
          end if
          ! A later global result can reveal a mode born between anchors.
          ! Failed continuation at the current point cannot certify earlier
          ! accepted points; discard the block on any global topology change.
          if (i > lo .and. reason /= 1 .and. block_seed_seen) then
            if (nraw /= nprev) then
              if (reason /= 16) reason = 18
              block_failed = .true.
            else if (any(labels(1:nraw) /= prev_labels(1:nprev)) .or. &
                     any(valid(i,:) .neqv. prev_valid)) then
              if (reason /= 16) reason = 18
              block_failed = .true.
            end if
          end if
          if (reason == 1) block_seed_seen = .true.
          ! SEED_ANCHOR_AUDIT_L: original candidate and same-frequency global comparison.
          if (reason == 16) block_failed = .true.
          block_history(:,i-lo+1) = history; block_labels(:,i-lo+1) = labels
          block_count(i-lo+1) = nraw; block_reason(i-lo+1) = reason
          block_complete(i-lo+1) = history_complete
          prev_roots = history; prev_labels = labels; nprev = nraw
          prev_complete = history_complete; prev_valid = valid(i,:)
        end do
        ! An accepted-candidate audit or later global topology change
        ! invalidates the entire block.
        ! Recompute earlier accepted points before publishing final history.
        if (block_failed) then
          call copy_search_state(st, st_b)
          do i = lo, hi
            tol  = model%tolmin + real(nf-i+1,dp) * (model%tolmax-model%tolmin) / real(max(1,nf),dp)
            smin = model%smin_min + real(i-1,dp) * (model%smin_max-model%smin_min) / real(max(1,nf),dp)
            call compute_love_frequency(model, wsl_b, st_b, freqs(i), tol, smin, roots, &
                 velocities(i,:), valid(i,:), root_counts(i), history_roots=history, history_count=nraw, &
                 history_complete=history_complete, history_labels=labels)
            block_history(:,i-lo+1) = history; block_labels(:,i-lo+1) = labels
            block_count(i-lo+1) = nraw; block_reason(i-lo+1) = 17
            block_complete(i-lo+1) = history_complete
          end do
        end if
        do i = lo, hi
          tol  = model%tolmin + real(nf-i+1,dp) * (model%tolmax-model%tolmin) / real(max(1,nf),dp)
          smin = model%smin_min + real(i-1,dp) * (model%smin_max-model%smin_min) / real(max(1,nf),dp)
          history = block_history(:,i-lo+1); labels = block_labels(:,i-lo+1)
          nraw = block_count(i-lo+1); reason = block_reason(i-lo+1)
          history_complete = block_complete(i-lo+1)
          ! SEED_BLOCK_AUDIT_L: final frequency result; reason=17 means whole-block rollback.
          if (present(outcomes)) outcomes(i) = reason
        end do
      end do
      !$OMP END DO
      deallocate(roots, prev_roots, history, labels, prev_labels, prev_valid, audit_history, audit_labels, audit_valid)
      deallocate(block_history, block_labels, block_count, block_reason, block_complete)
    end block
    !$OMP END PARALLEL
  end subroutine compute_love_dispersion_blocks

  subroutine compute_love_dispersion(model, wsl, st, freqs, velocities, valid, root_counts)
    type(hvsr_model), intent(in) :: model
    type(hlove_workspace), intent(inout) :: wsl
    type(hsearch_state), intent(inout) :: st
    real(dp), intent(in) :: freqs(:)
    real(dp), intent(out) :: velocities(:,:)
    logical, intent(out) :: valid(:,:)
    integer, intent(out) :: root_counts(:)
    integer :: i, max_modes, nprev
    real(dp) :: tol, smin
    type(hlove_workspace) :: wsl_t
    type(hsearch_state)   :: st_t
    real(dp), allocatable :: roots(:)
    real(dp), allocatable :: prev_roots(:)

    max_modes = size(velocities, 2)
    velocities = 0.0_dp
    valid = .false.
    root_counts = 0
    if (frequency_root_blocks) then
      call compute_love_dispersion_blocks(model, st, freqs, velocities, valid, root_counts)
      return
    end if
    if (frequency_root_seed) then
      allocate(roots(root_work_capacity(model,maxval(freqs),max_modes)), prev_roots(root_work_capacity(model,maxval(freqs),max_modes)))
      roots = 0.0_dp; prev_roots = 0.0_dp
      nprev = 0
      do i = 1, size(freqs)
        tol  = model%tolmin + real(size(freqs)-i+1,dp) * (model%tolmax - model%tolmin) / real(max(1,size(freqs)), dp)
        smin = model%smin_min + real(i-1,dp) * (model%smin_max - model%smin_min) / real(max(1,size(freqs)), dp)
        call compute_love_frequency(model, wsl, st, freqs(i), tol, smin, roots, velocities(i,:), valid(i,:), &
                                     root_counts(i), prev_roots, nprev)
        prev_roots = 0.0_dp
        nprev = min(root_counts(i), size(prev_roots))
        if (nprev > 0) prev_roots(1:nprev) = roots(1:nprev)
      end do
      deallocate(roots, prev_roots)
      return
    end if
    !$OMP PARALLEL PRIVATE(wsl_t, st_t, roots, tol, smin)
    allocate(roots(root_work_capacity(model,maxval(freqs),max_modes)))
    call alloc_hlove(model, wsl_t)
    call copy_search_state(st, st_t)
    !$OMP DO SCHEDULE(DYNAMIC)
    do i = 1, size(freqs)
      tol  = model%tolmin + real(size(freqs)-i+1,dp) * (model%tolmax - model%tolmin) / real(max(1,size(freqs)), dp)
      smin = model%smin_min + real(i-1,dp) * (model%smin_max - model%smin_min) / real(max(1,size(freqs)), dp)
      call compute_love_frequency(model, wsl_t, st_t, freqs(i), tol, smin, roots, &
                                       velocities(i,:), valid(i,:), root_counts(i))
    end do
    !$OMP END DO NOWAIT
    deallocate(roots)
    !$OMP END PARALLEL
  end subroutine compute_love_dispersion


  subroutine compute_surface_dispersion(model, st, freqs, rv, rvalid, rc, lv, lvalid, lc)
    type(hvsr_model), intent(in) :: model
    type(hsearch_state), intent(in) :: st
    real(dp), intent(in) :: freqs(:)
    real(dp), intent(out) :: rv(:,:), lv(:,:)
    logical, intent(out) :: rvalid(:,:), lvalid(:,:)
    integer, intent(out) :: rc(:), lc(:)
    type(hgrt_workspace) :: ws_seed
    type(hlove_workspace) :: wsl_seed
    type(hsearch_state) :: st_seed

    rv = 0.0_dp; lv = 0.0_dp
    rvalid = .false.; lvalid = .false.
    rc = 0; lc = 0
    ! The continuation path needs an ordered frequency sweep.  Keep the
    ! existing dynamic wave/frequency queue as the default; the opt-in seed
    ! mode delegates to the ordered Rayleigh/Love loops above.
    if (frequency_root_blocks) then
      call alloc_hgrt(model, ws_seed)
      call alloc_hlove(model, wsl_seed)
      call copy_search_state(st, st_seed)
      call compute_rayleigh_dispersion(model, ws_seed, st_seed, freqs, rv, rvalid, rc)
      call compute_love_dispersion(model, wsl_seed, st_seed, freqs, lv, lvalid, lc)
      return
    end if
    if (frequency_root_seed) then
      call alloc_hgrt(model, ws_seed)
      call alloc_hlove(model, wsl_seed)
      call copy_search_state(st, st_seed)
      call compute_rayleigh_dispersion(model, ws_seed, st_seed, freqs, rv, rvalid, rc)
      call compute_love_dispersion(model, wsl_seed, st_seed, freqs, lv, lvalid, lc)
      return
    end if
    ! Independent (wave type, frequency) jobs share one dynamic queue.
    ! Block-local allocatables are private and finalized once per worker.
    !$OMP PARALLEL DEFAULT(NONE) SHARED(model, st, freqs, rv, rvalid, rc, lv, lvalid, lc)
    block
      type(hgrt_workspace) :: ws_t
      type(hlove_workspace) :: wsl_t
      type(hsearch_state) :: st_t
      real(dp), allocatable :: roots(:)
      real(dp) :: tol, smin
      integer :: job, i, max_r, max_l

      max_r = size(rv, 2); max_l = size(lv, 2)
      allocate(roots(root_work_capacity(model,maxval(freqs),max(max_r,max_l))))
      call alloc_hgrt(model, ws_t)
      call alloc_hlove(model, wsl_t)
      call copy_search_state(st, st_t)
      !$OMP DO SCHEDULE(DYNAMIC)
      do job = 1, 2*size(freqs)
        i = (job + 1)/2
        tol = model%tolmin + real(size(freqs)-i+1,dp) * (model%tolmax - model%tolmin) / real(max(1,size(freqs)), dp)
        smin = model%smin_min + real(i-1,dp) * (model%smin_max - model%smin_min) / real(max(1,size(freqs)), dp)
        ! Each search rebuilds nnnn, nccc and ccc before reading them; v and
        ! indent are immutable. Only Rayleigh uses its rebuilt cray values.
        ! Preserve each wave's original root capacity even for unequal caps.
        if (mod(job, 2) == 1) then
          call compute_rayleigh_frequency(model, ws_t, st_t, freqs(i), tol, smin, roots, &
                                          rv(i,:), rvalid(i,:), rc(i))
        else
          call compute_love_frequency(model, wsl_t, st_t, freqs(i), tol, smin, roots, &
                                      lv(i,:), lvalid(i,:), lc(i))
        end if
      end do
      !$OMP END DO NOWAIT
    end block
    !$OMP END PARALLEL
  end subroutine compute_surface_dispersion

  subroutine local_refine(model,ws,wsl,omega,tol,wave,c,vel,valid,hit_bound)
    type(hvsr_model),intent(in)::model
    type(hgrt_workspace),intent(inout)::ws
    type(hlove_workspace),intent(inout)::wsl
    real(dp),intent(in)::omega,tol
    character,intent(in)::wave
    real(dp),intent(inout)::c
    real(dp),intent(in)::vel(:)
    logical,intent(in)::valid(:)
    logical,intent(out)::hit_bound
    real(dp)::lo,hi,origin,span,best,h,x,step,trial,err,oldabs
    complex(dp)::f,fp,fm,df,ft,mat(2,2)
    integer::n,anchor,it,k,ls
    logical::ok
    hit_bound=.false.
    if(model%nly==1)return
    origin=c;span=max(1e-6_dp*c,4._dp*tol,1e-9_dp)
    lo=c-span;hi=c+span
    do k=1,size(vel)
      if(.not.valid(k))cycle
      if(vel(k)<c)lo=max(lo,(vel(k)+c)/2)
      if(vel(k)>c)hi=min(hi,(vel(k)+c)/2)
    end do
    do k=1,model%nly
      if(model%vs(k)<c)lo=max(lo,model%vs(k)+epsilon(c)*c)
      if(model%vs(k)>c)hi=min(hi,model%vs(k)-epsilon(c)*c)
      if(model%vp(k)<c)lo=max(lo,model%vp(k)+epsilon(c)*c)
      if(model%vp(k)>c)hi=min(hi,model%vp(k)-epsilon(c)*c)
    end do
    ! All anchor candidates share exactly the same (omega,c). Populate the
    ! thread-local GRTM workspace once, then reuse its interface closures.
    if(c>0._dp)then
      if(wave=='R')then
        call grtc_psv(model,ws,c,cmplx(omega,0._dp,dp))
      else
        call grtc_sh(model,wsl,c,cmplx(omega,0._dp,dp))
      end if
    end if
    best=huge(c);anchor=1
    do n=1,model%nly-1
      call local_refine_value_ws(model,ws,wsl,omega,wave,n,c,f)
      err=abs(f)
      if(wave=='R')then
        mat=-matmul(ws%grud(:,:,n-1),ws%grdu(:,:,n))
        mat(1,1)=mat(1,1)+CONE;mat(2,2)=mat(2,2)+CONE
        err=err/max(1._dp,maxval(abs(mat))**2)
      end if
      if(err<best)then
        best=err;anchor=n
      end if
    end do
    call local_refine_value_ws(model,ws,wsl,omega,wave,anchor,c,f);oldabs=abs(f)
    h=min(1e-8_dp*c,(hi-lo)*.01_dp)
    do it=1,60
      h=min(h,(hi-c)*.2_dp,(c-lo)*.2_dp)
      h=max(h,4*epsilon(c)*c)
      call local_refine_value(model,ws,wsl,omega,wave,anchor,c+h,fp);call local_refine_value(model,ws,wsl,omega,wave,anchor,c-h,fm)
      df=(fp-fm)/(2*h)
      if(abs(df)<=tiny(c))exit
      step=real(conjg(df)*f,dp)/abs(df)**2
      step=sign(min(abs(step),(hi-lo)*.2_dp),step)
      trial=max(lo,min(hi,c-step))
      do ls=1,20
        call local_refine_value(model,ws,wsl,omega,wave,anchor,trial,ft)
        if(abs(ft)<abs(f))exit
        trial=(c+trial)/2
      end do
      if(abs(ft)>=abs(f))exit
      x=abs(trial-c);c=trial;f=ft
      if(x<4*epsilon(c)*c)exit
      h=max(4*epsilon(c)*c,min(h,x*.1_dp))
    end do
    hit_bound=min(abs(c-lo),abs(c-hi))<=16*epsilon(c)*max(1._dp,abs(c))
  end subroutine
  subroutine local_refine_value_ws(model,ws,wsl,omega,wave,n,c,f)
    ! Only use while the workspace still belongs to this exact (omega,c).
    type(hvsr_model),intent(in)::model
    type(hgrt_workspace),intent(inout)::ws
    type(hlove_workspace),intent(inout)::wsl
    real(dp),intent(in)::omega,c
    character,intent(in)::wave
    integer,intent(in)::n
    complex(dp),intent(out)::f
    logical::ok
    ok=.false.;f=CZERO
    if(c>0._dp)then
      if(wave=='R')then
        call secfun_nr_ws(model,ws,n,f,ok)
      else
        call secfun_nl_ws(model,wsl,n,omega,f,ok)
      end if
    end if
    if(.not.ok)f=cmplx(huge(1._dp)**.25_dp,0._dp,dp)
  end subroutine

  subroutine local_refine_value(model,ws,wsl,omega,wave,n,c,f)
    type(hvsr_model),intent(in)::model
    type(hgrt_workspace),intent(inout)::ws
    type(hlove_workspace),intent(inout)::wsl
    real(dp),intent(in)::omega
    character,intent(in)::wave
    integer,intent(in)::n
    real(dp),intent(in)::c
    complex(dp),intent(out)::f
    logical::ok
    if(wave=='R')then
      call secfun_nr(model,ws,n,c,omega,f,ok)
    else
      call secfun_nl(model,wsl,n,c,omega,f,ok)
    end if
    if(.not.ok)f=cmplx(huge(1._dp)**.25_dp,0._dp,dp)
  end subroutine


  integer function root_work_capacity(model,frequency,requested) result(n)
    type(hvsr_model),intent(in)::model
    real(dp),intent(in)::frequency
    integer,intent(in)::requested
    real(dp)::estimate
    estimate=max(n_cf(model,model%vs(model%nly),2*PI*frequency), &
                 n_cf_love(model,model%vs(model%nly),2*PI*frequency))
    if(.not.finite_real(estimate).or.estimate>real(huge(n)/8,dp))error stop 'Invalid root capacity estimate'
    n=max(requested*4+32,4*(ceiling(max(0._dp,estimate))+1)+256)
  end function

end module hvsr_search



program grtm_hvsr
  use hvsr_precision; use hvsr_types; use hvsr_io
  use hvsr_kernel;    use hvsr_search; use hvsr_green
  implicit none
  character(len=1024)::paper_arg
  integer::paper_ios,paper_unit,paper_status
  real(dp)::paper_extra
  logical::paper_modal_only

  type(hvsr_model)     :: model
  type(hgrt_workspace) :: ws, ws_t
  type(hlove_workspace):: wsl, wsl_t
  type(hsearch_state)  :: st
  character(len=512)   :: model_path, output_path, debug_path, debug_freq_path
  character(len=512)   :: rdisp_path, ldisp_path, swmode_path
  character(len=16)    :: freq_spacing, disp_arg, progress_arg, cache_arg
  character(len=64)    :: xi_arg, seed_arg, block_arg
  integer :: xi_status, block_status
  logical              :: output_dispersion, use_global_q
  real(dp), allocatable :: freqs(:)
  real(dp), allocatable :: rv(:,:), lv(:,:)
  logical,  allocatable :: rvalid(:,:), lvalid(:,:)
  integer,  allocatable :: rc(:), lc(:)
  real(dp), allocatable :: hvsr_sw(:), hvsr_bw(:), hvsr_tot(:)
  real(dp), allocatable :: out_img11_pihalf(:), out_img33(:), out_g1r_pihalf(:), out_g2l_pihalf(:), out_g3r(:)
  real(dp), allocatable :: out_imhpsv(:), out_imhsh(:), out_imvv(:)
  real(dp), allocatable :: mode_rh(:,:), mode_rv(:,:), mode_rr(:,:), mode_ri(:,:), mode_lh(:,:)
  real(dp)  :: G_H_SW, G_V_SW, G_H_R, G_H_L, G_V_R, G_H_BW, G_V_BW, GH_PSV_INT, GH_SH_INT, GV_PSV_INT
  real(dp)  :: imgh, imgv, imgh_l, imgh_bw, imgv_bw, ratio_real, ratio_imag
  real(dp)  :: cprev, cnext, fprev, fnext, psv_damp, sh_damp
  logical, parameter :: debug_bodywave_integrand = .false.
  integer   :: i, j, fi, max_modes, max_modes_r, max_modes_l, debug_unit, debug_freq_unit, sep1, sep2, sep

  call get_command_argument(1, model_path)
  if (len_trim(model_path) == 0) then
    write(*,'(A)') 'Usage: grtm_hvsr <model2input> <output_file> [linear|log] [disp|q|disp_q] [progress]'
    stop 1
  end if
  call get_command_argument(2, output_path)
  if (len_trim(output_path) == 0) output_path = 'hvsr_output.txt'
  freq_spacing = 'log'
  call get_command_argument(3, freq_spacing)
  freq_spacing = adjustl(freq_spacing)
  if (len_trim(freq_spacing) == 0) freq_spacing = 'log'

  disp_arg = ''
  call get_command_argument(4, disp_arg)
  disp_arg = adjustl(disp_arg)
  select case (trim(disp_arg))
  case ('q')
    output_dispersion = .false.
    use_global_q = .true.
  case ('disp_q', 'q_disp')
    output_dispersion = .true.
    use_global_q = .true.
  case default
    output_dispersion = (len_trim(disp_arg) > 0)
    use_global_q = .false.
  end select
  call get_command_argument(5, progress_arg)
  verbose_progress = (trim(adjustl(progress_arg)) == 'progress')

  seed_arg = ''
  call get_environment_variable('GRTM_FREQ_ROOT_SEED', seed_arg)
  frequency_root_seed = (trim(adjustl(seed_arg)) == 'union' .or. trim(adjustl(seed_arg)) == 'blocks' .or. &
                         trim(adjustl(seed_arg)) == 'blocks_fast')
  frequency_root_fast = (trim(adjustl(seed_arg)) == 'blocks_fast')
  frequency_root_blocks = (trim(adjustl(seed_arg)) == 'blocks' .or. frequency_root_fast)
  block_arg = ''
  call get_environment_variable('GRTM_FREQ_ROOT_BLOCK', block_arg)
  frequency_root_block_size = 8
  if (len_trim(block_arg) > 0) then
    read(block_arg, *, iostat=block_status) frequency_root_block_size
    if (block_status /= 0 .or. frequency_root_block_size < 2) frequency_root_block_size = 8
  end if
  if (trim(adjustl(seed_arg)) == 'union') &
    write(*,'(A)') 'Frequency root seed union: enabled (full scan retained)'
  if (frequency_root_blocks) write(*,'(A,I0)') 'Frequency root seed blocks: enabled, block size=', frequency_root_block_size
  if (frequency_root_fast) write(*,'(A)') 'Frequency root seed blocks: cheap surface brackets enabled'

  call read_hvsr_model(trim(model_path), model)
  xi_arg = ''
  call get_environment_variable('GRTM_XI_MODE', xi_arg, status=xi_status)
  if (xi_status == -1) then
    write(*,'(A)') 'Error: GRTM_XI_MODE is too long; expected off/classic, shadow, or on/impedance.'
    stop 2
  end if
  select case (trim(adjustl(xi_arg)))
  case ('', 'off', 'classic')
    model%xi_mode = 0
  case ('shadow')
    model%xi_mode = 1
  case ('on', 'impedance')
    model%xi_mode = 2
  case default
    write(*,'(A)') 'Error: invalid GRTM_XI_MODE; expected off/classic, shadow, or on/impedance.'
    stop 2
  end select

  call set_elastic_complex_velocities(model)
  if (use_global_q) then
    if (model%qp(1) <= 0.0_dp .or. model%qs(1) <= 0.0_dp) then
      write(*,'(A)') 'Error: global Q mode requires positive Qp and Qs in the first layer.'
      stop 2
    end if
    psv_damp = 1.0_dp / (2.0_dp * model%qp(1))
    sh_damp  = 1.0_dp / (2.0_dp * model%qs(1))
  else
    psv_damp = 1.0e-5_dp
    sh_damp  = 1.0e-5_dp
  end if
  ! Explicit paper-production controls; mandatory even for modal-only runs.
  call get_environment_variable('GRTM_BW_NK',paper_arg,status=paper_status)
  if(paper_status/=0)error stop 'Explicit GRTM_BW_NK required'
  read(paper_arg,*,iostat=paper_ios)model%n_bw_k
  if(paper_ios/=0)error stop 'Invalid GRTM_BW_NK'
  call get_environment_variable('GRTM_BW_ETA',paper_arg,status=paper_status)
  if(paper_status/=0)error stop 'Explicit GRTM_BW_ETA required'
  read(paper_arg,*,iostat=paper_ios)psv_damp
  if(paper_ios/=0)error stop 'Invalid GRTM_BW_ETA'
  sh_damp=psv_damp
  call validate_body_parameters(model%n_bw_k,psv_damp,sh_damp)
  paper_arg=''
  call get_environment_variable('GRTM_PAPER_MODAL_ONLY',paper_arg)
  paper_modal_only=trim(paper_arg)=='1'
  ! An explicit opt-out retains the original body-wave path for regression
  ! comparisons. Build once before any OpenMP workers read the shared model.
  call get_environment_variable('GRTM_BW_CACHE', cache_arg)
  if (trim(cache_arg) /= 'off'.and..not.paper_modal_only) then
    call prepare_bodywave_cache(model, max(model%n_bw_k,10), psv_damp, sh_damp)
  end if
  call alloc_hgrt(model, ws)
  call alloc_hlove(model, wsl)
  call initialize_search_state(model, st)

  allocate(freqs(model%nf))
  call build_frequency_grid(model%ff1, model%ff4, model%nf, trim(freq_spacing), freqs)
  paper_arg=''
  call get_environment_variable('GRTM_PAPER_FREQUENCIES',paper_arg,status=paper_status)
  if(paper_status==-1)error stop 'Frequency path too long'
  if(len_trim(paper_arg)>0)then
    open(newunit=paper_unit,file=trim(paper_arg),status='old',action='read')
    do i=1,model%nf
      read(paper_unit,*,iostat=paper_ios)freqs(i)
      if(paper_ios/=0)error stop 'Frequency file length mismatch'
    enddo
    read(paper_unit,*,iostat=paper_ios)paper_extra
    if(paper_ios/=-1)error stop 'Frequency file has extra row'
    close(paper_unit)
    if(any(freqs<=0._dp).or.any(.not.ieee_is_finite(freqs)))error stop 'Invalid exact frequencies'
    if(model%nf>1)then
      if(any(freqs(2:)<=freqs(:model%nf-1)))error stop 'Unordered exact frequencies'
    endif
  endif
  write(*,'(A,A)') 'Frequency spacing: ', trim(freq_spacing)
  if (use_global_q) then
    write(*,'(A,2(ES12.4,1X))') 'Global body-wave Q damping (PSV, SH): ', psv_damp, sh_damp
  else
    write(*,'(A,2(ES12.4,1X))') 'Body-wave baseline damping (PSV, SH): ', psv_damp, sh_damp
  end if
  sep1 = index(trim(output_path), '\', back=.true.)
  sep2 = index(trim(output_path), '/', back=.true.)
  sep = max(sep1, sep2)
  if (sep > 0) then
    debug_path = trim(output_path(:sep)) // 'bodywave_integrand_debug.txt'
    debug_freq_path = trim(output_path(:sep)) // 'bodywave_frequency_debug.txt'
  else
    debug_path = 'bodywave_integrand_debug.txt'
    debug_freq_path = 'bodywave_frequency_debug.txt'
  end if
  if (debug_bodywave_integrand) then
    open(newunit=debug_unit, file=trim(debug_path), status='replace', action='write')
    write(debug_unit,'(A)') '# freq_hz k_real gv_psv gh_psv g_sh abs_fl'
    close(debug_unit)
    open(newunit=debug_freq_unit, file=trim(debug_freq_path), status='replace', action='write')
    write(debug_freq_unit,'(A)') '# freq_hz gv_bw gh_bw hvsr_bw gv_psv_int gh_psv_int gh_sh_int min_abs_fl max_abs_fl'
    close(debug_freq_unit)
    write(*,'(A)') 'Body-wave debug file: ' // trim(debug_path)
    write(*,'(A)') 'Body-wave frequency debug file: ' // trim(debug_freq_path)
  end if

  max_modes = max(32, min(512, 16*model%nly))
  if (model%n_modecutoff > 0) then
    max_modes_r = model%n_modecutoff
  else
    max_modes_r = max_modes
  end if
  if (model%n_modecutoff_love > 0) then
    max_modes_l = model%n_modecutoff_love
  else
    max_modes_l = max_modes
  end if
  write(*,'(A,I4,A,I4)') 'Mode limits: Rayleigh=', max_modes_r, '  Love=', max_modes_l
  allocate(rv(model%nf,max_modes_r), rvalid(model%nf,max_modes_r), rc(model%nf))
  allocate(lv(model%nf,max_modes_l), lvalid(model%nf,max_modes_l), lc(model%nf))
  allocate(hvsr_sw(model%nf), hvsr_bw(model%nf), hvsr_tot(model%nf))
  allocate(out_img11_pihalf(model%nf), out_img33(model%nf), out_g1r_pihalf(model%nf), out_g2l_pihalf(model%nf), out_g3r(model%nf))
  allocate(out_imhpsv(model%nf), out_imhsh(model%nf), out_imvv(model%nf))
  allocate(mode_rh(model%nf,max_modes_r), mode_rv(model%nf,max_modes_r))
  allocate(mode_rr(model%nf,max_modes_r), mode_ri(model%nf,max_modes_r))
  allocate(mode_lh(model%nf,max_modes_l))
  mode_rh = 0.0_dp; mode_rv = 0.0_dp; mode_rr = 0.0_dp; mode_ri = 0.0_dp; mode_lh = 0.0_dp

  ! ── 1. Dispersion (elastic, real velocities) ──────────────────
  call compute_surface_dispersion(model, st, freqs, rv, rvalid, rc, lv, lvalid, lc)

  if (output_dispersion) then
    if (sep > 0) then
      write(rdisp_path,'(A,"rayleigh_disper",I0,".txt")') trim(output_path(:sep)), model%n_modecutoff
      write(ldisp_path,'(A,"love_disper",I0,".txt")')     trim(output_path(:sep)), model%n_modecutoff
    else
      write(rdisp_path,'("rayleigh_disper",I0,".txt")') model%n_modecutoff
      write(ldisp_path,'("love_disper",I0,".txt")')     model%n_modecutoff
    end if
    call write_dispersion_curves(trim(rdisp_path), freqs, rv, rvalid)
    call write_dispersion_curves(trim(ldisp_path), freqs, lv, lvalid)
    write(*,'(A)') 'Rayleigh dispersion: ' // trim(rdisp_path)
    write(*,'(A)') 'Love dispersion:     ' // trim(ldisp_path)
  end if

  ! ── 2. HVSR per frequency (OpenMP parallel over frequencies) ─────
  !$OMP PARALLEL PRIVATE(ws_t, wsl_t, G_H_SW, G_V_SW, G_H_R, G_H_L, G_V_R, &
  !$OMP&  G_H_BW, G_V_BW, imgh, imgv, imgh_l, imgh_bw, imgv_bw, ratio_real, ratio_imag, &
  !$OMP&  gh_psv_int, gh_sh_int, gv_psv_int, cprev, cnext, fprev, fnext, j)
  call alloc_hgrt(model, ws_t)
  call alloc_hlove(model, wsl_t)
  !$OMP DO SCHEDULE(DYNAMIC)
  do fi = 1, model%nf
    G_H_SW = 0.0_dp;  G_V_SW = 0.0_dp
    G_H_R = 0.0_dp;   G_H_L = 0.0_dp;   G_V_R = 0.0_dp
    G_H_BW = 0.0_dp;  G_V_BW = 0.0_dp

    ! Rayleigh modes
    do j = 1, size(rv, 2)
      if (.not. rvalid(fi,j)) cycle
      cprev = rv(fi,j); cnext = rv(fi,j)
      fprev = freqs(fi); fnext = freqs(fi)
      if (fi > 1) then
        if (rvalid(fi-1,j)) then; cprev=rv(fi-1,j); fprev=freqs(fi-1); end if
      end if
      if (fi < model%nf) then
        if (rvalid(fi+1,j)) then; cnext=rv(fi+1,j); fnext=freqs(fi+1); end if
      end if
      call rayleigh_green(model, ws_t, 2*PI*freqs(fi), rv(fi,j), cprev, cnext, &
                          fprev, fnext, imgh, imgv, ratio_real, ratio_imag)
      G_H_SW = G_H_SW + imgh
      G_V_SW = G_V_SW + imgv
      G_H_R = G_H_R + imgh
      G_V_R = G_V_R + imgv
      mode_rh(fi,j) = 0.5_dp * imgh
      mode_rv(fi,j) = imgv
      mode_rr(fi,j) = ratio_real
      mode_ri(fi,j) = ratio_imag
    end do

    ! Love modes
    do j = 1, size(lv, 2)
      if (.not. lvalid(fi,j)) cycle
      cprev = lv(fi,j); cnext = lv(fi,j)
      fprev = freqs(fi); fnext = freqs(fi)
      if (fi > 1) then
        if (lvalid(fi-1,j)) then; cprev=lv(fi-1,j); fprev=freqs(fi-1); end if
      end if
      if (fi < model%nf) then
        if (lvalid(fi+1,j)) then; cnext=lv(fi+1,j); fnext=freqs(fi+1); end if
      end if
      call love_green(model, wsl_t, 2*PI*freqs(fi), lv(fi,j), cprev, cnext, &
                      fprev, fnext, imgh_l)
      G_H_SW = G_H_SW + imgh_l
      G_H_L = G_H_L + imgh_l
      mode_lh(fi,j) = 0.5_dp * imgh_l
    end do

    ! Body waves use real material velocities and optional global
    ! HV-DFA-compatible complex-frequency damping.
    if(paper_modal_only)then
      imgh_bw=0._dp;imgv_bw=0._dp;gh_psv_int=0._dp;gh_sh_int=0._dp;gv_psv_int=0._dp
    else
    call bodywave_green(model, ws_t, 2*PI*freqs(fi), &
                        imgh_bw, imgv_bw, gh_psv_int, gh_sh_int, gv_psv_int, wsl_t, &
                        psv_damp, sh_damp)
    endif
    G_H_BW = imgh_bw;  G_V_BW = imgv_bw
    out_imhpsv(fi) = gh_psv_int
    out_imhsh(fi) = gh_sh_int
    out_imvv(fi) = gv_psv_int

    ! HVSR assembly: HVSR² = (G_H^R + G_H^L) / G_V^R  (Garcia-Jerez 2016)
    if(.not.finite_real(G_H_SW).or..not.finite_real(G_V_SW))error stop 'Nonfinite SW Green sum'
    if (abs(G_V_SW) > 0.0_dp) then
      ! Deep modes can have nonzero surface energy far below an absolute 1e-30
      ! cutoff. Take square roots before division to preserve the finite ratio.
      hvsr_sw(fi) = sqrt(abs(G_H_SW)) / sqrt(abs(G_V_SW))
    else
      hvsr_sw(fi) = 0.0_dp
    end if
    out_img11_pihalf(fi) = 0.5_dp * G_H_SW
    out_img33(fi) = G_V_SW
    out_g1r_pihalf(fi) = 0.5_dp * G_H_R
    out_g2l_pihalf(fi) = 0.5_dp * G_H_L
    out_g3r(fi) = G_V_R

    if (abs(G_V_BW) > 1.0e-30_dp) then
      hvsr_bw(fi) = sqrt(2.0_dp * abs(G_H_BW) / abs(G_V_BW))
    else
      hvsr_bw(fi) = 0.0_dp
    end if

    if (abs(G_V_SW + G_V_BW) > 1.0e-30_dp) then
      hvsr_tot(fi) = sqrt(abs(G_H_SW + 2.0_dp*G_H_BW) / abs(G_V_SW+G_V_BW))
    else
      hvsr_tot(fi) = 0.0_dp
    end if

    if (verbose_progress) then
      !$OMP CRITICAL
      write(*,'(A,F8.3,A,3F10.4)') 'f=', freqs(fi), &
        '  HVSR SW/BW/tot=', hvsr_sw(fi), hvsr_bw(fi), hvsr_tot(fi)
      !$OMP END CRITICAL
    end if
  end do
  !$OMP END DO NOWAIT
  !$OMP END PARALLEL

  call write_hvsr_output(trim(output_path), freqs, hvsr_sw, hvsr_bw, hvsr_tot, &
                         out_img11_pihalf, out_img33, out_g1r_pihalf, out_g2l_pihalf, out_g3r, &
                         out_imhpsv, out_imhsh, out_imvv)
  if (output_dispersion) then
    if (sep > 0) then
      write(swmode_path,'(A,"surface_mode_green",I0,".txt")') trim(output_path(:sep)), model%n_modecutoff
    else
      write(swmode_path,'("surface_mode_green",I0,".txt")') model%n_modecutoff
    end if
    call write_surface_mode_components(trim(swmode_path), freqs, rv, rvalid, mode_rh, mode_rv, mode_rr, mode_ri, &
                                       lv, lvalid, mode_lh)
    write(*,'(A)') 'Surface-mode Green components: ' // trim(swmode_path)
  end if
  open(newunit=paper_unit,file='greens.bin',access='stream',form='unformatted',status='replace')
  write(paper_unit)hvsr_sw,hvsr_bw,hvsr_tot,out_img11_pihalf,out_img33, &
    out_g1r_pihalf,out_g2l_pihalf,out_g3r,out_imhpsv,out_imhsh,out_imvv
  close(paper_unit)
  open(newunit=paper_unit,file='frequencies.bin',access='stream',form='unformatted',status='replace')
  write(paper_unit)freqs
  close(paper_unit)
  open(newunit=paper_unit,file='paper_parameters.txt',status='replace')
  write(paper_unit,*)model%n_bw_k,psv_damp,sh_damp,paper_modal_only
  close(paper_unit)
  write(*,'(A)') 'HVSR written to: ' // trim(output_path)
end program grtm_hvsr
