// -----------------------------------------------------------------------------------bl-
// BSD 3-Clause License
//
// Copyright (c) 2020-2022, The PECOS Development Team, University of Texas at Austin
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// -----------------------------------------------------------------------------------el-

#include "tomboulides.hpp"

#include <mfem/general/forall.hpp>

#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#if defined(__SSE__) || defined(__x86_64__)
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif

#include "algebraicSubgridModels.hpp"
#include "cases.hpp"
#include "externalData_base.hpp"
#include "io.hpp"
#include "loMach.hpp"
#include "thermo_chem_base.hpp"
#include "tps.hpp"
#include "utils.hpp"

using namespace mfem;

/// forward declarations
static double radius(const Vector& pos) { return pos[0]; }
FunctionCoefficient radius_coeff(radius);

static double negativeRadius(const Vector& pos) { return -pos[0]; }
FunctionCoefficient negative_radius_coeff(negativeRadius);

/**
 * @brief Helper function to remove mean from a vector
 */
void Orthogonalize(Vector& v, const ParFiniteElementSpace* sfes) {
  double loc_sum = v.Sum();
  double global_sum = 0.0;
  int loc_size = v.Size();
  int global_size = 0;

  MPI_Allreduce(&loc_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, sfes->GetComm());
  MPI_Allreduce(&loc_size, &global_size, 1, MPI_INT, MPI_SUM, sfes->GetComm());

  v -= global_sum / static_cast<double>(global_size);
}

// BEGIN HRZLumped
/**
 * @brief HRZ (Hinton-Rock-Zienkiewicz) diagonal lumping of any mass-type integrator.
 *
 * Element matrix -> diag(M_ii * sum_ij M_ij / sum_i M_ii).  The diagonal of a
 * consistent mass matrix is \int rho phi_i^2 > 0, so the lumped mass is
 * strictly positive for every element type and order, and the element mass is
 * preserved.  (Row-sum lumping, \int rho phi_i, is negative at the vertices of
 * P2 tetrahedra, and zero -- negative for variable rho -- at the vertices of P2
 * triangles.)  For constant rho on P1, Q1 and affine Q2 elements HRZ and
 * row-sum lumping coincide; for variable rho they differ by O(h grad rho).
 * For a vector mass integrator the component blocks are identical, so every
 * component of a node gets the same value.
 */
class HRZLumpedIntegrator : public BilinearFormIntegrator {
 public:
  explicit HRZLumpedIntegrator(BilinearFormIntegrator* mass) : mass_(mass) {}  // takes ownership
  ~HRZLumpedIntegrator() override { delete mass_; }

  using BilinearFormIntegrator::AssembleElementMatrix;
  void AssembleElementMatrix(const FiniteElement& el, ElementTransformation& Tr, DenseMatrix& elmat) override {
    mass_->AssembleElementMatrix(el, Tr, M_);
    const int n = M_.Height();
    double total = 0.0, trace = 0.0;
    for (int i = 0; i < n; i++) {
      trace += M_(i, i);
      for (int j = 0; j < n; j++) total += M_(i, j);
    }
    elmat.SetSize(n);
    elmat = 0.0;
    for (int i = 0; i < n; i++) elmat(i, i) = M_(i, i) * total / trace;
  }

 private:
  BilinearFormIntegrator* mass_;
  DenseMatrix M_;
};
// END HRZLumped

// BEGIN NavierSlipNitsche
/**
 * @brief Wall-normal element height h_n = |K| / |F| for the element owning a boundary face
 */
static double WallNormalHeight(FaceElementTransformations& Tr, int order) {
  const IntegrationRule& fir = IntRules.Get(Tr.GetGeometryType(), 2 * order + 2);
  double area = 0.0;
  for (int q = 0; q < fir.GetNPoints(); q++) {
    const IntegrationPoint& ip = fir.IntPoint(q);
    Tr.SetAllIntPoints(&ip);
    area += ip.weight * Tr.Weight();
  }
  const IntegrationRule& eir = IntRules.Get(Tr.Elem1->GetGeometryType(), 2 * order + 2);
  double vol = 0.0;
  for (int q = 0; q < eir.GetNPoints(); q++) {
    const IntegrationPoint& ip = eir.IntPoint(q);
    Tr.Elem1->SetIntPoint(&ip);
    vol += ip.weight * Tr.Elem1->Weight();
  }
  return vol / area;
}

/**
 * @brief Nitsche imposition of the Navier-slip condition for the implicit
 * viscous operator (mu grad u : grad v) of the velocity Helmholtz solve.
 *
 * On the wall, with outward unit normal n, P_n = n n^T, P_t = I - P_n and the
 * operator flux sigma(u) = mu du/dn:
 *
 *   u.n = 0                                (no penetration, symmetric Nitsche)
 *   lambda du_t/dn + u_t = 0               (Navier slip, Juntunen-Stenberg robust form)
 *
 *   a_w(u,v) = - <sigma_n(u), v.n> - <u.n, sigma_n(v)> + (eta mu / h_n) <u.n, v.n>
 *              - theta <sigma_t(u), v_t> - theta <u_t, sigma_t(v)>
 *              - (lambda theta / mu) <sigma_t(u), sigma_t(v)>
 *              + mu / (lambda + h_n/eta) <u_t, v_t>,
 *
 *   theta = (h_n/eta) / (lambda + h_n/eta)  in [0,1]
 *
 * lambda = 0 recovers Nitsche no-slip, lambda -> inf recovers free slip; the
 * form is consistent and symmetric for every lambda >= 0 (no switch, no
 * diverging penalty).  The slip length is
 *
 *   lambda = C h_eff^3 |S| / nu,  C = K nu / (U_ref h_ref)
 *          = K h_eff^3 |S| / (U_ref h_ref),        h_eff = h_n / p
 *
 * with |S| a lagged (previous-step, relaxed) nodal strain-rate magnitude.  The
 * normal is taken from each boundary face, so the wall orientation is general.
 * Stationary walls (u_wall = 0) only.
 */
class NavierSlipNitscheIntegrator : public BilinearFormIntegrator {
 public:
  NavierSlipNitscheIntegrator(Coefficient& mu, Coefficient& Smag, double kfac, double eta0, bool axisym)
      : mu_(mu), Smag_(Smag), kfac_(kfac), eta0_(eta0), axisym_(axisym) {}

  using BilinearFormIntegrator::AssembleFaceMatrix;
  void AssembleFaceMatrix(const FiniteElement& el1, const FiniteElement& el2, FaceElementTransformations& Tr,
                          DenseMatrix& elmat) override {
    const int dim = el1.GetDim();
    const int nd = el1.GetDof();
    elmat.SetSize(nd * dim);
    elmat = 0.0;
    if (Tr.Elem2No >= 0) return;  // boundary faces only

    const int p = std::max(el1.GetOrder(), 1);
    const double hn = WallNormalHeight(Tr, p);
    const double heff = hn / p;
    const double eta = eta0_ * p * p;
    const double hp = hn / eta;  // h_n / eta

    Vector shape(nd), dn(nd), nor(dim), n(dim), x(Tr.Elem1->GetSpaceDim());
    DenseMatrix dshape(nd, dim);
    const IntegrationRule* ir = IntRule ? IntRule : &IntRules.Get(Tr.GetGeometryType(), 2 * p + 2);

    for (int q = 0; q < ir->GetNPoints(); q++) {
      const IntegrationPoint& ip = ir->IntPoint(q);
      Tr.SetAllIntPoints(&ip);
      const IntegrationPoint& eip = Tr.GetElement1IntPoint();

      CalcOrtho(Tr.Jacobian(), nor);  // outward from Elem1
      n = nor;
      n /= nor.Norml2();

      el1.CalcShape(eip, shape);
      el1.CalcPhysDShape(*Tr.Elem1, dshape);
      dshape.Mult(n, dn);

      double w = ip.weight * Tr.Weight();
      if (axisym_) {
        Tr.Elem1->Transform(eip, x);
        w *= x(0);
      }
      const double mu = mu_.Eval(*Tr.Elem1, eip);
      const double S = std::max(Smag_.Eval(*Tr.Elem1, eip), 0.0);
      const double lam = kfac_ * heff * heff * heff * S;
      const double theta = hp / (lam + hp);
      const double cn = mu / hp;          // eta mu / h_n
      const double ct = mu / (lam + hp);  // tangential Robin/penalty

      for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
          const double Pn = n(i) * n(j);
          const double Pt = (i == j ? 1.0 : 0.0) - Pn;
          const double cflux = Pn + theta * Pt;
          for (int a = 0; a < nd; a++) {
            for (int b = 0; b < nd; b++) {
              const double val = -mu * (dn(b) * shape(a) + shape(b) * dn(a)) * cflux + cn * shape(a) * shape(b) * Pn -
                                 lam * theta * mu * dn(a) * dn(b) * Pt + ct * shape(a) * shape(b) * Pt;
              elmat(a + i * nd, b + j * nd) += w * val;
            }
          }
        }
      }
    }
  }

 private:
  Coefficient& mu_;
  Coefficient& Smag_;
  double kfac_;  // K / (U_ref h_ref)
  double eta0_;  // Nitsche penalty: eta = eta0 p^2
  bool axisym_;
};
// END NavierSlipNitsche

Tomboulides::Tomboulides(mfem::ParMesh* pmesh, int vorder, int porder, temporalSchemeCoefficients& coeff,
                         mfem::ParGridFunction* gridScale, TPS::Tps* tps)
    : gll_rules(0, Quadrature1D::GaussLobatto),
      tpsP_(tps),
      pmesh_(pmesh),
      vorder_(vorder),
      porder_(porder),
      dim_(pmesh->Dimension()),
      coeff_(coeff) {
  assert(pmesh_ != NULL);

  rank0_ = (pmesh_->GetMyRank() == 0);
  axisym_ = false;
  nvel_ = dim_;
  gridScale_gf_ = gridScale;

  // make sure there is room for BC attributes
  if (!(pmesh_->bdr_attributes.Size() == 0)) {
    vel_ess_attr_.SetSize(pmesh_->bdr_attributes.Max());
    vel_ess_attr_ = 0;

    pres_ess_attr_.SetSize(pmesh_->bdr_attributes.Max());
    pres_ess_attr_ = 0;
  }

  if (tps != nullptr) {
    // if we have Tps object, use it to set other options...

    // Axisymmetric simulation?
    tps->getInput("loMach/axisymmetric", axisym_, false);

    if (axisym_) {
      assert(dim_ == 2);
      nvel_ = 3;
    }

    if (axisym_) {
      swirl_ess_attr_.SetSize(pmesh_->bdr_attributes.Max());
      swirl_ess_attr_ = 0;
    }

    // Use "numerical integration" (i.e., under-integrate so that mass matrix is diagonal)
    // NOTE: this should default to false as it is generally not safe, but much of the
    // test results rely on it being true
    tps->getInput("loMach/tomboulides/numerical-integ", numerical_integ_, true);

    // Can't use numerical integration with axisymmetric b/c it
    // locates quadrature points on the axis, which can lead to
    // singular mass matrices and evaluations of 1/r = 1/0.
    if (axisym_) assert(!numerical_integ_);

    // exposing solver tolerance options to user
    tps->getInput("loMach/tomboulides/psolve-atol", pressure_solve_atol_, default_atol_);
    tps->getInput("loMach/tomboulides/hsolve-atol", hsolve_atol_, default_atol_);
    tps->getInput("loMach/tomboulides/msolve-atol", mass_inverse_atol_, default_atol_);

    tps->getInput("loMach/tomboulides/psolve-rtol", pressure_solve_rtol_, default_rtol_);
    tps->getInput("loMach/tomboulides/hsolve-rtol", hsolve_rtol_, default_rtol_);
    tps->getInput("loMach/tomboulides/msolve-rtol", mass_inverse_rtol_, default_rtol_);

    tps->getInput("loMach/tomboulides/psolve-maxIters", pressure_solve_max_iter_, default_max_iter_);
    tps->getInput("loMach/tomboulides/hsolve-maxIters", hsolve_max_iter_, default_max_iter_);
    tps->getInput("loMach/tomboulides/msolve-maxIters", mass_inverse_max_iter_, default_max_iter_);

    // artificial diffusion (SUPG) full-streamwise stab is fine for RANS, but not for LES
    tpsP_->getInput("loMach/tomboulides/streamwise-stabilization", sw_stab_, false);
    tpsP_->getInput("loMach/tomboulides/Reh_factor", Reh_factor_, 0.5);
    tpsP_->getInput("loMach/tomboulides/Reh_offset", Reh_offset_, 1.0);

    // option to disable Qt contributions to momentum equations for bad transients
    tpsP_->getInput("loMach/tomboulides/disable-qt", disable_qt_, false);

    tps->getInput("loMach/tomboulides/iorho_gf", use_iorho_gf_, false);

    // Diagnostic: flush denormals to zero (tests whether subnormal arithmetic causes slowdown)
    tps->getInput("loMach/tomboulides/flush-denormals", flush_denormals_, false);
    if (flush_denormals_) {
#if defined(__SSE__) || defined(__x86_64__)
      _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
      _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
      if (rank0_) std::cout << "Tomboulides: flush-denormals enabled (FTZ/DAZ)" << std::endl;
#else
      if (rank0_) std::cout << "Tomboulides: flush-denormals not supported on this architecture" << std::endl;
#endif
    }

    // pressure-Poisson rhs form and (debug-only) pressure filter
    tps->getInput("loMach/tomboulides/ibp-poisson-rhs", ibp_poisson_rhs_, true);
    tps->getInput("loMach/tomboulides/filter-pressure", filter_pressure_, false);

    // divu penalty, should be ~(0.1-1)mu
    tps->getInput("loMach/tomboulides/graddiv-gamma", gamma_gd_, 0.0);

    // to transition from tomboulides to taylor-hood, need to write pressure
    tps->getInput("loMach/tomboulides/write-pressure", pressure_write_, false);

    // Taylor-Hood (P_k / P_{k-1}) velocity-pressure pair
    tps->getInput("loMach/tomboulides/taylor-hood", taylor_hood_, false);
    if (taylor_hood_) {
      if (vorder_ < 2) {
        if (rank0_) std::cout << "ERROR: taylor-hood requires velocity order >= 2" << std::endl;
        exit(1);
      }
      // The old (div F, phi) + <F.n, phi> rhs path is built on sfes_; TH needs the IBP form.
      ibp_poisson_rhs_ = true;
      // Filtering is meaningless (and harmful) once p already lives in the lower-order space.
      filter_pressure_ = false;
      if (rank0_ && porder_ != vorder_ - 1) {
        std::cout << "Tomboulides: taylor-hood = true, ignoring porder = " << porder_ << ", using " << vorder_ - 1
                  << std::endl;
      }
    }

    // Time-splitting scheme: "tomboulides" (velocity correction, default) or "pressure-correction"
    std::string scheme;
    tps->getInput("loMach/tomboulides/scheme", scheme, std::string("tomboulides"));
    if (scheme == "tomboulides") {
      pressure_correction_ = false;
    } else if (scheme == "pressure-correction") {
      pressure_correction_ = true;
    } else {
      if (rank0_) {
        std::cout << "ERROR: unknown loMach/tomboulides/scheme = " << scheme
                  << " (valid: tomboulides, pressure-correction)" << std::endl;
      }
      exit(1);
    }

    // Projection operator for pressure-correction: "discrete" (default) or "laplacian"
    std::string projection;
    tps->getInput("loMach/tomboulides/projection", projection, std::string("discrete"));
    if (projection == "discrete") {
      pc_discrete_ = true;
    } else if (projection == "laplacian") {
      pc_discrete_ = false;
    } else {
      if (rank0_) {
        std::cout << "ERROR: unknown loMach/tomboulides/projection = " << projection
                  << " (valid: discrete, laplacian)" << std::endl;
      }
      exit(1);
    }
    tps->getInput("loMach/tomboulides/pc-rotational", pc_rotational_, true);

    // time relaxation of the lagged |S| used by navier-slip walls
    tps->getInput("loMach/tomboulides/slip-relax", slip_relax_, 0.5);
    if (slip_relax_ <= 0.0 || slip_relax_ > 1.0) {
      if (rank0_) std::cout << "ERROR: loMach/tomboulides/slip-relax must be in (0, 1]" << std::endl;
      exit(1);
    }

    if (pressure_correction_) {
      if (axisym_) {
        if (rank0_) {
          std::cout << "ERROR: scheme = pressure-correction is not implemented for axisymmetric runs "
                    << "(the projection needs the r-weighted divergence incl. u_r/r)." << std::endl;
        }
        exit(1);
      }
      if (pc_discrete_ && !taylor_hood_) {
        if (rank0_) {
          std::cout << "ERROR: scheme = pressure-correction with projection = discrete requires taylor-hood = true."
                    << std::endl
                    << "       With equal-order velocity/pressure the discrete projection operator"
                    << " B M_rho^{-1} B^T has spurious pressure modes (inf-sup failure)." << std::endl
                    << "       Set loMach/tomboulides/taylor-hood = true, or use projection = laplacian." << std::endl;
        }
        exit(1);
      }
      if (rank0_) {
        std::cout << "Tomboulides: scheme = pressure-correction, projection = " << projection
                  << ", rotational = " << (pc_rotational_ ? "true" : "false") << std::endl;
      }
    }
    
  }
}

Tomboulides::~Tomboulides() {
  // miscellaneous
  delete mass_lform_;

  // objects allocated by initializeOperators
  delete swirl_var_viscosity_form_;
  delete divu_axi_form_;
  delete Dp_form_;
  delete pc_rot_form_;
  delete pc_rot_coeff_;
  delete pc_divQ_coeff_;
  delete pc_div_coeff_;
  delete pc_inv_;
  delete pc_Ae_;
  delete pc_A_;
  delete pc_B0_;
  delete Mv_rho_hrz_form_;
  delete rho_ur_ut_form_;
  delete As_form_;
  delete Ms_rho_form_;
  delete Hs_form_;
  delete Hs_inv_;
  delete Hs_inv_pc_;
  delete ur_conv_axi_form_;
  delete Faxi_poisson_form_;
  delete S_mom_form_;
  delete S_poisson_form_;
  delete u_bdr_form_;
  delete pp_div_bdr_form_;
  delete Hv_inv_;
  delete Hv_inv_pc_;
  delete Hv_form_;
  delete Mv_rho_form_;
  delete G_form_;
  delete Gp_form_;
  delete Mqp_form_;
  delete D_form_;
  delete Mv_rho_inv_;
  delete Mv_rho_inv_pc_;
  delete Mv_inv_;
  delete Mv_inv_pc_;
  delete Mv_form_;
  delete Ms_form_;
  delete Nconv_form_;
  delete forcing_form_;
  delete L_iorho_inv_;
  delete L_iorho_inv_ortho_pc_;
  delete L_iorho_inv_pc_;
  delete L_iorho_lor_;
  delete L_iorho_form_;

  delete Mv_stab_form_;

  delete swirl_var_viscosity_coeff_;
  delete utheta_vec_coeff_;
  delete rho_ur_ut_coeff_;
  delete ur_ut_coeff_;
  delete u_next_rad_coeff_;
  delete rad_rhou_coeff_;
  delete u_next_coeff_;
  delete ur_conv_forcing_coeff_;

  for (size_t i = 0; i < rad_vel_coeff_.size(); i++) delete rad_vel_coeff_[i];

  delete rad_pp_div_coeff_;
  delete visc_forcing_coeff_;
  delete rad_mu_coeff_;
  delete rad_rho_over_dt_coeff_;
  delete rad_rho_coeff_;
  delete rad_S_mom_coeff_;
  delete rad_S_poisson_coeff_;
  delete S_mom_coeff_;
  delete S_poisson_coeff_;
  delete gradmu_Qt_coeff_;
  delete Qt_coeff_;
  delete twoS_gradmu_coeff_;
  delete graduT_gradmu_coeff_;
  delete gradu_gradmu_coeff_;
  delete grad_u_next_transp_coeff_;
  delete grad_u_next_coeff_;
  delete grad_mu_coeff_;
  delete pp_div_rad_comp_coeff_;
  delete pp_div_coeff_;
  delete mu_coeff_;
  delete rho_over_dt_coeff_;
  delete iorho_coeff_;
  delete rho_coeff_;

  delete graddiv_coeff_;
  delete graddiv_zero_coeff_;
  
  delete umag_coeff_;
  delete gscale_coeff_;
  delete visc_inv_coeff_;
  delete reh1_coeff_;
  delete reh2_coeff_;
  delete Reh_coeff_;
  delete csupg_coeff_;
  delete uw1_coeff_;
  delete uw2_coeff_;
  delete upwind_coeff_;
  delete swdiff_coeff_;
  delete supg_coeff_;
  delete visc_coeff_;

  // objects allocated by initalizeSelf
  if (axisym_) delete gravity_vec_;
  delete iorho_gf_;
  delete utheta_next_gf_;
  delete utheta_gf_;
  delete u_next_rad_comp_gf_;
  delete pp_div_rad_comp_gf_;
  delete mu_total_gf_;
  delete resp_gf_;
  delete sresp_gf_;
  delete p_gf_;
  delete pFilter_gf_;  
  delete pBig_gf_;
  delete resu_gf_;
  delete pp_div_gf_;
  delete curlcurl_gf_;
  delete curl_gf_;
  delete u_next_gf_;
  delete u_curr_gf_;
  delete gradU_gf_;
  delete gradV_gf_;
  delete gradW_gf_;
  delete gradS_gf_;
  delete epsi_gf_;
  delete divu_gf_;
  delete divp_gf_;
  delete phi_gf_;
  delete Smag_coeff_;
  delete Smag_gf_;
  // delete slip_gf_;
  
  delete vfes_;
  delete vfec_;
  delete sfes_;
  delete sfec_;
  delete pfes_;
  delete pfec_;  
}

void Tomboulides::initializeSelf() {
  // Initialize minimal state and interface
  vfec_ = new H1_FECollection(vorder_, dim_);
  vfes_ = new ParFiniteElementSpace(pmesh_, vfec_, dim_);
  u_curr_gf_ = new ParGridFunction(vfes_);
  u_next_gf_ = new ParGridFunction(vfes_);
  curl_gf_ = new ParGridFunction(vfes_);
  curlcurl_gf_ = new ParGridFunction(vfes_);
  resu_gf_ = new ParGridFunction(vfes_);
  pp_div_gf_ = new ParGridFunction(vfes_);
  gradU_gf_ = new ParGridFunction(vfes_);
  gradV_gf_ = new ParGridFunction(vfes_);
  gradW_gf_ = new ParGridFunction(vfes_);
  gradS_gf_ = new ParGridFunction(vfes_);
  sfec_ = new H1_FECollection(vorder_);
  sfes_ = new ParFiniteElementSpace(pmesh_, sfec_);

  // slip_gf_ = new ParGridFunction(vfes_);
  sDofInt_ = sfes_->GetTrueVSize();  

  // Pressure space: Taylor-Hood uses continuous P_{k-1}; otherwise equal order (sfes_)
  const int porder_set = taylor_hood_ ? (vorder_ - 1) : porder_;
  pfec_ = new H1_FECollection(porder_set, dim_);
  pfes_ = new ParFiniteElementSpace(pmesh_, pfec_);
  pFilter_gf_ = new ParGridFunction(pfes_);
  pres_fes_ = taylor_hood_ ? pfes_ : sfes_;

  p_gf_ = new ParGridFunction(pres_fes_);
  pBig_gf_ = new ParGridFunction(sfes_);
  iorho_gf_ = new ParGridFunction(sfes_);  // coefficient only, any H1 space works
  resp_gf_ = new ParGridFunction(pres_fes_);
  if (axisym_) sresp_gf_ = new ParGridFunction(sfes_);
  divp_gf_ = new ParGridFunction(pres_fes_);
  *divp_gf_ = 0.0;
  if (pressure_correction_) {
    phi_gf_ = new ParGridFunction(pres_fes_);
    *phi_gf_ = 0.0;
  }
  divu_gf_ = new ParGridFunction(sfes_);
  
  epsi_gf_ = new ParGridFunction(sfes_);
  mu_total_gf_ = new ParGridFunction(sfes_);

  // pp_div_rad_comp_gf_ = new ParGridFunction(pfes_, *pp_div_gf_);
  // u_next_rad_comp_gf_ = new ParGridFunction(pfes_, *u_next_gf_);

  if (axisym_) {
    pp_div_rad_comp_gf_ = new ParGridFunction(sfes_);
    u_next_rad_comp_gf_ = new ParGridFunction(sfes_);

    utheta_gf_ = new ParGridFunction(sfes_);
    utheta_next_gf_ = new ParGridFunction(sfes_);
  }

  *u_curr_gf_ = 0.0;
  *u_next_gf_ = 0.0;
  *curl_gf_ = 0.0;
  *curlcurl_gf_ = 0.0;
  *resu_gf_ = 0.0;
  // *slip_gf_ = 0.0;
  *divu_gf_ = 0.0;  

  *gradU_gf_ = 0.0;
  *gradV_gf_ = 0.0;
  *gradW_gf_ = 0.0;
  *gradS_gf_ = 0.0;

  *p_gf_ = 0.0;
  *pBig_gf_ = 0.0;
  *resp_gf_ = 0.0;
  *mu_total_gf_ = 0.0;

  *epsi_gf_ = 0.0;

  if (axisym_) {
    *utheta_gf_ = 0.0;
    *utheta_next_gf_ = 0.0;
  }

  toThermoChem_interface_.velocity = u_next_gf_;
  if (axisym_) {
    toThermoChem_interface_.swirl_supported = true;
    toThermoChem_interface_.swirl = utheta_next_gf_;
  }

  toTurbModel_interface_.velocity = u_next_gf_;
  if (axisym_) {
    toTurbModel_interface_.swirl_supported = true;
    toTurbModel_interface_.swirl = utheta_next_gf_;
    toTurbModel_interface_.gradS = gradS_gf_;
  }
  toTurbModel_interface_.gradU = gradU_gf_;
  toTurbModel_interface_.gradV = gradV_gf_;
  toTurbModel_interface_.gradW = gradW_gf_;

  // Allocate Vector storage
  const int vfes_truevsize = vfes_->GetTrueVSize();
  const int sfes_truevsize = sfes_->GetTrueVSize();
  const int pfes_truevsize = pfes_->GetTrueVSize();

  forcing_vec_.SetSize(vfes_truevsize);
  u_vec_.SetSize(vfes_truevsize);
  um1_vec_.SetSize(vfes_truevsize);
  um2_vec_.SetSize(vfes_truevsize);
  N_vec_.SetSize(vfes_truevsize);
  Nm1_vec_.SetSize(vfes_truevsize);
  Nm2_vec_.SetSize(vfes_truevsize);
  ustar_vec_.SetSize(vfes_truevsize);
  uext_vec_.SetSize(vfes_truevsize);
  pp_div_vec_.SetSize(vfes_truevsize);
  resu_vec_.SetSize(vfes_truevsize);
  grad_Qt_vec_.SetSize(vfes_truevsize);
  ress_vec_.SetSize(vfes_truevsize);
  S_poisson_vec_.SetSize(vfes_truevsize);
  if (axisym_) {
    ur_conv_forcing_vec_.SetSize(vfes_truevsize);
  }
  // slip_.SetSize(vfes_truevsize);  

  const int pres_truevsize = pres_fes_->GetTrueVSize();
  resp_vec_.SetSize(pres_truevsize);
  p_vec_.SetSize(pres_truevsize);
  pp_div_bdr_vec_.SetSize(sfes_truevsize);  // old (non-IBP, equal-order only) path
  u_bdr_vec_.SetSize(pres_truevsize);
  if (axisym_) sresp_vec_.SetSize(sfes_truevsize);
  divp_vec_.SetSize(pres_truevsize);
  tmpP_.SetSize(pres_truevsize);
  if (pressure_correction_) {
    phi_vec_.SetSize(pres_truevsize);
    phi_vec_ = 0.0;
    mrho_lumped_vec_.SetSize(vfes_truevsize);
  }
  Qt_vec_.SetSize(sfes_truevsize);
  rho_vec_.SetSize(sfes_truevsize);
  mu_vec_.SetSize(sfes_truevsize);
  Faxi_poisson_vec_.SetSize(sfes_truevsize);
  if (axisym_) {
    utheta_vec_.SetSize(sfes_truevsize);
    utheta_m1_vec_.SetSize(sfes_truevsize);
    utheta_m2_vec_.SetSize(sfes_truevsize);
    utheta_next_vec_.SetSize(sfes_truevsize);
  }

  tmpR0_.SetSize(sfes_truevsize);
  tmpR1_.SetSize(vfes_truevsize);
  swDiff_vec_.SetSize(vfes_truevsize);
  tmpR0b_.SetSize(sfes_truevsize);

  gradU_.SetSize(vfes_truevsize);
  gradV_.SetSize(vfes_truevsize);
  gradW_.SetSize(vfes_truevsize);
  gradS_.SetSize(vfes_truevsize);

  // zero vectors for now
  forcing_vec_ = 0.0;
  u_vec_ = 0.0;
  um1_vec_ = 0.0;
  um2_vec_ = 0.0;
  N_vec_ = 0.0;
  Nm1_vec_ = 0.0;
  Nm2_vec_ = 0.0;
  ustar_vec_ = 0.0;
  uext_vec_ = 0.0;
  pp_div_vec_ = 0.0;
  resu_vec_ = 0.0;
  grad_Qt_vec_ = 0.0;
  ress_vec_ = 0.0;
  S_poisson_vec_ = 0.0;
  // slip_ = 0.0;

  resp_vec_ = 0.0;
  p_vec_ = 0.0;
  pp_div_bdr_vec_ = 0.0;
  u_bdr_vec_ = 0.0;
  Qt_vec_ = 0.0;
  rho_vec_ = 0.0;
  mu_vec_ = 0.0;

  if (axisym_) {
    utheta_vec_ = 0.0;
    utheta_m1_vec_ = 0.0;
    utheta_m2_vec_ = 0.0;
    utheta_next_vec_ = 0.0;
  }

  // Gravity
  assert(dim_ >= 2);
  Vector zerog(dim_);
  zerog = 0.0;
  gravity_.SetSize(dim_);
  tpsP_->getVec("loMach/gravity", gravity_, dim_, zerog);
  gravity_vec_ = new VectorConstantCoefficient(gravity_);
  Array<int> domain_attr(pmesh_->attributes.Max());
  domain_attr = 1;

  if (axisym_) {
    rad_gravity_vec_ = new ScalarVectorProductCoefficient(radius_coeff, *gravity_vec_);
    forcing_terms_.emplace_back(domain_attr, rad_gravity_vec_);
  } else {
    forcing_terms_.emplace_back(domain_attr, gravity_vec_);
  }

  // Initial condition function.  For options, see cases.cpp
  tpsP_->getInput("loMach/tomboulides/ic", ic_string_, std::string(""));

  // set IC if we have one at this point
  if (ic_string_ == "uniform") {
    Vector zero(dim_);
    zero = 0.0;
    velocity_ic_.SetSize(dim_);
    std::string basepath("loMach/tomboulides");
    tpsP_->getVec("loMach/tomboulides/velocity", velocity_ic_, dim_, zero);
    VectorConstantCoefficient u_excoeff(velocity_ic_);
    u_curr_gf_->ProjectCoefficient(u_excoeff);
  } else if (!ic_string_.empty()) {
    vfptr user_func = vel_ic(ic_string_);
    VectorFunctionCoefficient u_excoeff(nvel_, user_func);
    u_excoeff.SetTime(0.0);
    u_curr_gf_->ProjectCoefficient(u_excoeff);
  }

  // Boundary conditions
  // number of BC regions defined
  int numWalls, numInlets, numOutlets;
  tpsP_->getInput("boundaryConditions/numWalls", numWalls, 0);
  tpsP_->getInput("boundaryConditions/numInlets", numInlets, 0);
  tpsP_->getInput("boundaryConditions/numOutlets", numOutlets, 0);

  // Inlet BCs (Dirichlet on velocity)
  for (int i = 1; i <= numInlets; i++) {
    int patch;
    std::string type;
    std::string basepath("boundaryConditions/inlet" + std::to_string(i));

    tpsP_->getRequiredInput((basepath + "/patch").c_str(), patch);
    tpsP_->getRequiredInput((basepath + "/type").c_str(), type);

    MPI_Barrier(vfes_->GetComm());
    if (type == "uniform") {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting uniform Dirichlet velocity on patch = " << patch << std::endl;
      }
      Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
      inlet_attr = 0;
      inlet_attr[patch - 1] = 1;

      Vector zero(dim_);
      zero = 0.0;

      Vector velocity_value(dim_);
      tpsP_->getVec((basepath + "/velocity").c_str(), velocity_value, dim_, zero);

      addVelDirichletBC(velocity_value, inlet_attr);

      if (axisym_) {
        double swirl;
        tpsP_->getInput((basepath + "/swirl").c_str(), swirl, 0.0);
        addSwirlDirichletBC(swirl, inlet_attr);
      }

      // Prescribe inlet velocity bc of face in face-coordinate system
      // NOTE: Original intent is to allow multiple inlet faces of different
      // orientation to be included in a single patch number.  There appears
      // to be an issue with the dof list output from GetFaceDofs(iFace, dofs).
      // These sections of code are commented (but retained for future reference)
      // in favor of a simpler approach which requires a different patch tag for
      // every inlet face. This simple method does not account for curvature
      // over the contiguous patch.
    } else if (type == "normal") {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting face-normal Dirichlet velocity on patch = " << patch << std::endl;
      }

      // only support 3d mesh for now
      assert(dim_ == 3);

      Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
      inlet_attr = 0;
      inlet_attr[patch - 1] = 1;

      Vector velocity_value(dim_);
      Vector zero(dim_);
      zero = 0.0;
      tpsP_->getVec((basepath + "/velocity").c_str(), velocity_value, dim_, zero);

      // face coord system
      Vector normal;
      Vector nTmp;
      Vector tangent1;
      Vector tangent2;
      normal.SetSize(dim_);
      nTmp.SetSize(dim_);
      tangent1.SetSize(dim_);
      tangent2.SetSize(dim_);
      normal = 0.0;
      nTmp = 0.0;
      tangent1 = 0.0;
      tangent2 = 0.0;

      Vector one(dim_);
      one = 0.0;
      one[0] = 1.0;

      tpsP_->getVec((basepath + "/tangent").c_str(), tangent2, dim_, one);
      double nMag = 0.0;
      for (int ii = 0; ii < dim_; ii++) nMag += tangent2[ii] * tangent2[ii];
      tangent2 /= sqrt(nMag);

      // stores actual boundary conditions
      // uface_gf_ = new ParGridFunction(vfes_);
      // *uface_gf_ = 0.0;

      // gets passed to dirichlet bc
      // uface_coeff_ = new VectorGridFunctionCoefficient(uface_gf_);

      // loop over all boundary elements
      // tmpR1_ = 0.0;
      // double *data = tmpR1_.HostWrite();
      int nCount = 0;
      Vector uSingleInlet;
      uSingleInlet.SetSize(dim_);
      uSingleInlet = 0.0;

      for (int bel = 0; bel < vfes_->GetNBE(); bel++) {
        // bel face tag
        int attr = vfes_->GetBdrAttribute(bel);

        // bndry eles with patch tag
        if (attr == patch) {
          // std::cout << patch << ") attr: " << attr << endl;
          nCount++;

          // int iFace = vfes_->GetMesh()->GetBdrFace(bel);
          int iFace = vfes_->GetMesh()->GetBdrElementFaceIndex(bel);
          // FaceElementTransformations *Tr = vfes_->GetMesh()->GetBdrFaceTransformations(bel);
          // ElementTransformation *Tr = vfes_->GetMesh()->GetBdrElementTransformation(bel);
          ElementTransformation* Tr = vfes_->GetMesh()->GetFaceTransformation(iFace);

          // changing order from 1
	  // 2 * fespace.GetOrder(0) + mesh.GetElementTransformation(0)->OrderW();
          // const IntegrationRule ir = gll_rules.Get(Tr->GetGeometryType(), 2 * vorder_ - 1);
	  const IntegrationRule ir = gll_rules.Get(Tr->GetGeometryType(), 2 * vorder_ + pmesh_->GetElementTransformation(0)->OrderW());

          // face normal
          for (int i = 0; i < ir.GetNPoints(); i++) {
            IntegrationPoint ip = ir.IntPoint(i);
            // Tr->SetAllIntPoints(&ip);
            Tr->SetIntPoint(&ip);
            CalcOrtho(Tr->Jacobian(), nTmp);
            // std::cout << patch << "/" << bel << ") normal: (" << nTmp[0] << ", " << nTmp[1] << ", " << nTmp[2] << ")"
            // << endl;
            for (int ii = 0; ii < dim_; ii++) normal[ii] -= nTmp[ii];  // minus to be inward facing normal
            // std::cout << patch << "/" << i << ") normal: (" << normal[0] << ", " << normal[1] << ", " << normal[2] <<
            // ")" << endl;
          }
        }  // attr patch check
      }  // bel loop

      // Sum the partial (area-weighted) normals over all ranks so that every
      // rank imposes the same inlet velocity, independent of the partition.
      {
        Vector normal_loc(normal);
        MPI_Allreduce(normal_loc.GetData(), normal.GetData(), dim_, MPI_DOUBLE, MPI_SUM, vfes_->GetComm());
        int nCount_loc = nCount;
        MPI_Allreduce(&nCount_loc, &nCount, 1, MPI_INT, MPI_SUM, vfes_->GetComm());
      }

      Vector uGlobal;
      uGlobal.SetSize(dim_);
      uGlobal = 0.0;
      if (nCount > 0) {
        nMag = 0.0;
        for (int ii = 0; ii < dim_; ii++) nMag += normal[ii] * normal[ii];
        normal /= sqrt(nMag);

        // ensure normal is orthogonal to specified tangent
        // std::cout << patch << ") inlet orig normal: (" << normal[0] << ", " << normal[1] << ", " << normal[2] << ")"
        // << endl;
        {
          Vector projt2(dim_);
          double tmag, tn;
          tmag = 0.0;
          tn = 0.0;
          for (int d = 0; d < dim_; d++) tmag += tangent2[d] * tangent2[d];
          for (int d = 0; d < dim_; d++) tn += tangent2[d] * normal[d];
          for (int d = 0; d < dim_; d++) projt2[d] = (tn / tmag) * tangent2[d];
          for (int d = 0; d < dim_; d++) normal[d] -= projt2[d];
        }
        // std::cout << patch << ") inlet fixed normal: (" << normal[0] << ", " << normal[1] << ", " << normal[2] << ")"
        // << endl;

        // unspecified tangent
        tangent1[0] = normal[1] * tangent2[2] - normal[2] * tangent2[1];
        tangent1[1] = normal[2] * tangent2[0] - normal[0] * tangent2[2];
        tangent1[2] = normal[0] * tangent2[1] - normal[1] * tangent2[0];
        nMag = 0.0;
        for (int ii = 0; ii < dim_; ii++) nMag += tangent1[ii] * tangent1[ii];
        tangent1 /= sqrt(nMag);
        // std::cout << patch << ") inlet patch tangent: (" << tangent1[0] << ", " << tangent1[1] << ", " << tangent1[2]
        // << ")" << endl;

        // transform to global
        DenseMatrix M(dim_, dim_);
        for (int d = 0; d < dim_; d++) {
          M(0, d) = normal[d];
          M(1, d) = tangent1[d];
          M(2, d) = tangent2[d];
        }
        for (int ii = 0; ii < dim_; ii++) {
          for (int jj = 0; jj < dim_; jj++) {
            uGlobal[ii] = uGlobal[ii] + M(jj, ii) * velocity_value[jj];
            // uGlobal[ii] = uGlobal[ii] + M(ii,jj) * velocity_value[jj];
          }
        }
        // std::cout << patch << ") Ugbl: " << uGlobal[0] << ", " << uGlobal[1] << ", " << uGlobal[2] << endl;

        // with simple form of bc, just take mean of all ip
        // for (int ii = 0; ii < dim_; ii++) uSingleInlet[ii] += uGlobal[ii];
        // std::cout << patch << ") Usingle: " << uSingleInlet[0] << ", " << uSingleInlet[1] << ", " << uSingleInlet[2]
        // << endl;

        // dofs of element
        // Array<int> dofs;
        // sfes_->GetElementDofs(Tr->Elem1No, dofs);
        // sfes_->GetBdrElementDofs(bel, dofs);
        // sfes_->GetFaceDofs(iFace, dofs);
        // int nDofs = dofs.Size();

        // std::cout << bel << ") dofs: ";
        // for (int ii = 0; ii < nDofs ; ii++) {
        //   std::cout << dofs[ii] << " ";
        // }
        // std::cout << endl;

        // for (int eq = 0; eq < dim_; eq++) {
        //   for (int ii = 0; ii < nDofs ; ii++) {
        //     int idof = dofs[ii];
        //     data[idof + eq*sDofInt] = uGlobal[eq];
        //   }
        // }

        //} // attr patch check
        //} // bel loop

        // uface_gf_->SetFromTrueDofs(tmpR1_);
        // addVelDirichletBC(uface_coeff_, inlet_attr);

        // if (nCount > 0) {
        // for (int ii = 0; ii < dim_; ii++) uSingleInlet[ii] /= (double)nCount;
        // std::cout <<  patch << ") Inlet BC: " << uSingleInlet[0] << ", " << uSingleInlet[1] << ", " <<
        // uSingleInlet[2] << " cnt: " << nCount << endl;
        // }
        // addVelDirichletBC(uSingleInlet, inlet_attr);
        if (rank0_) {
          std::cout << patch << ") Inlet BC: " << uGlobal[0] << ", " << uGlobal[1] << ", " << uGlobal[2]
                    << " cnt: " << nCount << endl;
        }
      }
      addVelDirichletBC(uGlobal, inlet_attr);
      
    } else if (type == "interpolate") {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting interpolated Dirichlet velocity on patch = " << patch << std::endl;
      }
      Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
      inlet_attr = 0;
      inlet_attr[patch - 1] = 1;

      velocity_field_ = new VectorGridFunctionCoefficient(extData_interface_->Udata);
      addVelDirichletBC(velocity_field_, inlet_attr);
      if (axisym_) {
        swirl_field_ = new GridFunctionCoefficient(extData_interface_->Thdata);
        addSwirlDirichletBC(swirl_field_, inlet_attr);  // takes ownership
      }
    } else if (type == "fully-developed-pipe-swirl") {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting uniform inlet velocity on patch = " << patch << std::endl;
      }
      Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
      inlet_attr = 0;
      inlet_attr[patch - 1] = 1;

      addVelDirichletBC(vel_exact_pipe, inlet_attr);
      if (axisym_) {
        addSwirlDirichletBC(swirl_pipe, inlet_attr);
      }

    } else {
      Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
      inlet_attr = 0;
      inlet_attr[patch - 1] = 1;

      vfptr user_func = vel_bc(type);
      addVelDirichletBC(user_func, inlet_attr);

      if (axisym_) {
        addSwirlDirichletBC(0.0, inlet_attr);
      }
    }

    /*
    } else if (type == "fully-developed-pipe") {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting uniform inlet velocity on patch = " << patch << std::endl;
      }
      Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
      inlet_attr = 0;
      inlet_attr[patch - 1] = 1;

      addVelDirichletBC(vel_exact_pipe, inlet_attr);
      if (axisym_) {
        addSwirlDirichletBC(0.0, inlet_attr);
      }
    } else {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: When reading " << basepath << ", encountered inlet type = " << type << std::endl;
        std::cout << "Tomboulides: Tomboulides flow solver does not support this type." << std::endl;
      }
      assert(false);
      exit(1);
    }
    */
  }

  // Wall Bcs
  for (int i = 1; i <= numWalls; i++) {
    int patch;
    std::string type;
    std::string basepath("boundaryConditions/wall" + std::to_string(i));

    tpsP_->getRequiredInput((basepath + "/patch").c_str(), patch);
    tpsP_->getRequiredInput((basepath + "/type").c_str(), type);

    if (type == "viscous_isothermal" || type == "viscous_adiabatic" || type == "viscous" || type == "no-slip") {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting Dirichlet velocity on patch = " << patch << std::endl;
      }

      Array<int> wall_attr(pmesh_->bdr_attributes.Max());
      wall_attr = 0;
      wall_attr[patch - 1] = 1;

      Vector zero(dim_);
      zero = 0.0;

      Vector velocity_value(dim_);
      tpsP_->getVec((basepath + "/velocity").c_str(), velocity_value, dim_, zero);

      addVelDirichletBC(velocity_value, wall_attr);

      if (axisym_) {
        double swirl;
        tpsP_->getInput((basepath + "/swirl").c_str(), swirl, 0.0);
        addSwirlDirichletBC(swirl, wall_attr);
      }

      /*  
    } else if (type == "slip2D") {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting slip-wall Dirichlet velocity on patch = " << patch << std::endl;
      }


      
    // 2. Mark the boundary attributes where you want no-penetration (u . n = 0)
    Array<int> no_pen_bdr(mesh.bdr_attributes.Max());
    no_pen_bdr = 0;
    no_pen_bdr[patch-1] = 1; // Enforce on boundary attribute 1

    // 3. Identify true degrees of freedom (DOFs) on the designated boundary
    Array<int> bdr_true_dofs;
    vfes_->GetBoundaryTrueDofs(bdr_true_dofs, no_pen_bdr);

    // 5. Construct a constraint matrix to isolate the normal components
    // We create a sparse matrix P that zeroes out the normal projection.
    SparseMatrix *P = new SparseMatrix(fespace.GetTrueVSize());
    for (int i = 0; i < fespace.GetTrueVSize(); i++)
    {
        P->Set(i, i, 1.0); // Identity default
    }
    
    // Compute normals at boundary integration points to modify boundary DOFs
    Vector nor(dim);
    Array<int> vdofs;
    
    for (int i = 0; i < mesh.GetNBE(); i++)
    {
        if (no_pen_bdr[mesh.GetBdrAttribute(i) - 1] == 0) continue;

        ElementTransformation *T = mesh.GetBdrElementTransformation(i);
        const FiniteElement *fe = fespace.GetBE(i);
        int ndof = fe->GetDof();
        
        fespace.GetBdrElementVDofs(i, vdofs);
	
        // Loop over the nodes of the boundary element
        for (int j = 0; j < ndof; j++)
        {
            IntegrationPoint ip = fe->GetNodes().IntPoint(j);
            T->SetSelection(j);
            
            // Get the physical unit normal vector at this boundary node
            CalcOrtho(T->Jacobian(), nor);
            nor /= nor.Norml2();

            // Extract the vector component DOF indices for this specific node
            // This mapping depends on your chosen fespace Ordering
            int dof_x = vdofs[j];
            int dof_y = vdofs[j + ndof]; 
            int dof_z = (dim == 3) ? vdofs[j + 2 * ndof] : -1;

            // Clear the diagonal defaults for these spatial components
            P->Set(dof_x, dof_x, 1.0 - nor(0) * nor(0));
            P->Set(dof_y, dof_y, 1.0 - nor(1) * nor(1));
            
            // Cross-coupling entries to project out the normal direction
            P->Set(dof_x, dof_y, -nor(0) * nor(1));
            P->Set(dof_y, dof_x, -nor(1) * nor(0));

            if (dim == 3)
            {
                P->Set(dof_z, dof_z, 1.0 - nor(2) * nor(2));
                P->Set(dof_x, dof_z, -nor(0) * nor(2));
                P->Set(dof_z, dof_x, -nor(2) * nor(0));
                P->Set(dof_y, dof_z, -nor(1) * nor(2));
                P->Set(dof_z, dof_y, -nor(2) * nor(1));
            }
        }
    }
    P->Finalize();


    
      slip_exist_ = true;
      
      // only support 2d mesh for now
      assert(dim_ == 2);

      Array<int> wall_attr(pmesh_->bdr_attributes.Max());
      wall_attr = 0;
      wall_attr[patch - 1] = 1;

      // note this procedure must be performed at every timestep
      slip_field_ = new VectorGridFunctionCoefficient(slip_gf_);      
      updateSlipBC(); // -> takes next loop, dont have to even do this here, just set to zero
      addVelDirichletBC(slip_field_, wall_attr);
      */
      
    } else if (type == "navier-slip") {
      // Navier slip (u.n = 0, lambda du_t/dn + u_t = 0) imposed weakly by Nitsche's method,
      // with lambda = K h_eff^3 |S| / (U_ref h_ref) from the lagged strain rate.
      // Not an essential BC: these wall dofs stay free in the Helmholtz solve.
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting Navier-slip (Nitsche) wall on patch = " << patch << std::endl;
      }
      NavierSlipWall_T w;
      w.attr.SetSize(pmesh_->bdr_attributes.Max());
      w.attr = 0;
      w.attr[patch - 1] = 1;
      tpsP_->getInput((basepath + "/K").c_str(), w.K, 0.4);
      tpsP_->getRequiredInput((basepath + "/reference-velocity").c_str(), w.Uref);
      tpsP_->getInput((basepath + "/reference-length").c_str(), w.href, -1.0);
      tpsP_->getInput((basepath + "/nitsche-penalty").c_str(), w.eta0, 10.0);
      if (w.K < 0.0 || w.Uref <= 0.0 || w.eta0 <= 0.0) {
        if (pmesh_->GetMyRank() == 0) {
          std::cout << "ERROR: " << basepath << ": need K >= 0, reference-velocity > 0, nitsche-penalty > 0"
                    << std::endl;
        }
        exit(1);
      }
      nslip_walls_.push_back(std::move(w));

      if (axisym_) {
        // swirl is not slip-treated: keep it a Dirichlet value as for no-slip walls
        Array<int> wall_attr(pmesh_->bdr_attributes.Max());
        wall_attr = 0;
        wall_attr[patch - 1] = 1;
        double swirl;
        tpsP_->getInput((basepath + "/swirl").c_str(), swirl, 0.0);
        addSwirlDirichletBC(swirl, wall_attr);
      }

    } else {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: When reading " << basepath << ", encountered wall type = " << type << std::endl;
        std::cout << "Tomboulides: Tomboulides flow solver does not support this type." << std::endl;
      }
      assert(false);
      exit(1);
    }
  }

  // Outlet BCs
  for (int i = 1; i <= numOutlets; i++) {
    if (rank0_) std::cout << "Caught outlet" << std::endl;
    int patch;
    std::string type;
    std::string basepath("boundaryConditions/outlet" + std::to_string(i));

    tpsP_->getRequiredInput((basepath + "/patch").c_str(), patch);
    tpsP_->getRequiredInput((basepath + "/type").c_str(), type);

    if (type == "uniform") {
      if (rank0_) std::cout << "attempting to apply uniform pressure outlet" << patch << std::endl;
      Array<int> outlet_attr(pmesh_->bdr_attributes.Max());
      outlet_attr = 0;
      outlet_attr[patch - 1] = 1;

      double pback;
      tpsP_->getInput((basepath + "/pressure").c_str(), pback, 0.0);

      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: Setting uniform outlet pressure on patch = " << patch << std::endl;
      }
      addPresDirichletBC(pback, outlet_attr);
    } else {
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: When reading " << basepath << ", encountered outlet type = " << type << std::endl;
        std::cout << "Tomboulides: Tomboulides flow solver does not support this type." << std::endl;
      }
      assert(false);
      exit(1);
    }
  }
}

void Tomboulides::initializeOperators() {
  assert(thermo_interface_ != NULL);

  // polynomial order for smoother of precons
  smoother_poly_order_ = vorder_ + 1;

  // AMG strength threshold
  if (dim_ == 2) {
    pressure_strength_thres_ = 0.25;
  } else {
    pressure_strength_thres_ = 0.6;
  }

  // Create all the Coefficient objects we need
  rho_coeff_ = new GridFunctionCoefficient(thermo_interface_->density);

  (*iorho_gf_) = 1.0;
  (*iorho_gf_) /= (*thermo_interface_->density);

  if (axisym_) {
    if (use_iorho_gf_) {
      // TODO(trevilo): Extend this option to axisymmetric
      if (pmesh_->GetMyRank() == 0) {
        std::cout << "Tomboulides: use_iorho_gf not supported for axisymmetric" << std::endl;
      }
      assert(false);
    }
    iorho_coeff_ = new RatioCoefficient(radius_coeff, *rho_coeff_);
  } else {
    if (use_iorho_gf_) {
      iorho_coeff_ = new GridFunctionCoefficient(iorho_gf_);
    } else {
      iorho_coeff_ = new RatioCoefficient(1.0, *rho_coeff_);
    }
  }

  Hv_bdfcoeff_.constant = 1.0 / coeff_.dt;
  rho_over_dt_coeff_ = new ProductCoefficient(Hv_bdfcoeff_, *rho_coeff_);

  updateTotalViscosity();

  mu_coeff_ = new GridFunctionCoefficient(mu_total_gf_);
  pp_div_coeff_ = new VectorGridFunctionCoefficient(pp_div_gf_);
  pp_div_rad_comp_coeff_ = new GridFunctionCoefficient(pp_div_rad_comp_gf_);

  // coefficients used in the variable viscosity terms
  grad_mu_coeff_ = new GradientGridFunctionCoefficient(mu_total_gf_);
  grad_u_next_coeff_ = new GradientVectorGridFunctionCoefficient(u_next_gf_);
  grad_u_next_transp_coeff_ = new TransposeMatrixCoefficient(*grad_u_next_coeff_);

  gradu_gradmu_coeff_ = new MatrixVectorProductCoefficient(*grad_u_next_coeff_, *grad_mu_coeff_);
  graduT_gradmu_coeff_ = new MatrixVectorProductCoefficient(*grad_u_next_transp_coeff_, *grad_mu_coeff_);
  twoS_gradmu_coeff_ = new VectorSumCoefficient(*gradu_gradmu_coeff_, *graduT_gradmu_coeff_);

  Qt_coeff_ = new GridFunctionCoefficient(thermo_interface_->thermal_divergence);
  gradmu_Qt_coeff_ = new ScalarVectorProductCoefficient(*Qt_coeff_, *grad_mu_coeff_);

  S_poisson_coeff_ = new VectorSumCoefficient(*twoS_gradmu_coeff_, *gradmu_Qt_coeff_, 1.0, -2. / 3);
  S_mom_coeff_ = new VectorSumCoefficient(*graduT_gradmu_coeff_, *gradmu_Qt_coeff_, 1.0, -1.0);

  u_next_coeff_ = new VectorGridFunctionCoefficient(u_next_gf_);

  // Coefficients for axisymmetric
  if (axisym_) {
    rad_rho_coeff_ = new ProductCoefficient(radius_coeff, *rho_coeff_);
    rad_rho_over_dt_coeff_ = new ProductCoefficient(Hv_bdfcoeff_, *rad_rho_coeff_);
    rad_mu_coeff_ = new ProductCoefficient(radius_coeff, *mu_coeff_);
    mu_over_rad_coeff_ = new RatioCoefficient(*mu_coeff_, radius_coeff);
    rad_S_poisson_coeff_ = new ScalarVectorProductCoefficient(radius_coeff, *S_poisson_coeff_);
    rad_S_mom_coeff_ = new ScalarVectorProductCoefficient(radius_coeff, *S_mom_coeff_);

    // NB: Takes ownership of mu_over_rad_coeff_
    visc_forcing_coeff_ = new VectorArrayCoefficient(2);
    visc_forcing_coeff_->Set(0, mu_over_rad_coeff_);

    utheta_coeff_ = new GridFunctionCoefficient(utheta_next_gf_);
    utheta2_coeff_ = new ProductCoefficient(*utheta_coeff_, *utheta_coeff_);

    // NB: Takes ownership of utheta2_coeff_
    ur_conv_forcing_coeff_ = new VectorArrayCoefficient(2);
    ur_conv_forcing_coeff_->Set(0, utheta2_coeff_);

    rad_rhou_coeff_ = new ScalarVectorProductCoefficient(*rad_rho_coeff_, *u_next_coeff_);

    u_next_rad_coeff_ = new GridFunctionCoefficient(u_next_rad_comp_gf_);
    ur_ut_coeff_ = new ProductCoefficient(*u_next_rad_coeff_, *utheta_coeff_);
    rho_ur_ut_coeff_ = new ProductCoefficient(*rho_coeff_, *ur_ut_coeff_);

    // NB: This is a sort of hacky/sneaky way to form the variable
    // viscosity contribution to the swirl equation.  Should find a
    // better way.
    utheta_vec_coeff_ = new VectorArrayCoefficient(2);
    utheta_vec_coeff_->Set(0, utheta_coeff_);
    swirl_var_viscosity_coeff_ = new InnerProductCoefficient(*grad_mu_coeff_, *utheta_vec_coeff_);
  }

  // artifical diffusion coefficients
  if (sw_stab_) {
    visc_coeff_ = new GridFunctionCoefficient(thermo_interface_->viscosity);
    umag_coeff_ = new VectorMagnitudeCoefficient(*u_next_coeff_);
    gscale_coeff_ = new GridFunctionCoefficient(gridScale_gf_);

    visc_inv_coeff_ = new PowerCoefficient(*visc_coeff_, -1.0);
    // visc_inv_coeff_ = new PowerCoefficient(*mu_coeff_, -1.0);

    // compute Reh
    reh1_coeff_ = new ProductCoefficient(*rho_coeff_, *visc_inv_coeff_);
    reh2_coeff_ = new ProductCoefficient(*reh1_coeff_, *gscale_coeff_);
    Reh_coeff_ = new ProductCoefficient(*reh2_coeff_, *umag_coeff_);

    // Csupg
    std::function<double(double)> csupgLambda = std::bind(csupgFactor, std::placeholders::_1, Reh_factor_, Reh_offset_);
    csupg_coeff_ = new ExtTransformedCoefficient(Reh_coeff_, csupgLambda);

    if (axisym_) {
      // compute upwind magnitude
      uw1_coeff_ = new ProductCoefficient(*rad_rho_coeff_, *csupg_coeff_);
      uw2_coeff_ = new ProductCoefficient(*uw1_coeff_, *gscale_coeff_);
      upwind_coeff_ = new ProductCoefficient(*uw2_coeff_, *umag_coeff_);

      // streamwise diffusion direction
      swdiff_coeff_ = new TransformedMatrixVectorCoefficient(u_next_coeff_, &streamwiseTensor);

      supg_coeff_ = new ScalarMatrixProductCoefficient(*upwind_coeff_, *swdiff_coeff_);
    } else {
      // compute upwind magnitude
      // dividing by rho anyway
      uw1_coeff_ = new ProductCoefficient(*rho_coeff_, *csupg_coeff_);
      uw2_coeff_ = new ProductCoefficient(*uw1_coeff_, *gscale_coeff_);
      upwind_coeff_ = new ProductCoefficient(*uw2_coeff_, *umag_coeff_);

      // streamwise diffusion direction
      swdiff_coeff_ = new TransformedMatrixVectorCoefficient(u_next_coeff_, &streamwiseTensor);

      supg_coeff_ = new ScalarMatrixProductCoefficient(*upwind_coeff_, *swdiff_coeff_);
    }
  }

  // Integration rules (only used if numerical_integ_ is true).
  // NOTE: with degrees 3p (velocity) and 2p+1 (scalar) the GLL points no
  // longer coincide with the GLL nodes, so the mass matrices are NOT
  // diagonal.  The collocated (diagonal-mass) choice is degree 2p-1.
  // const IntegrationRule& ir_ni_v = gll_rules.Get(vfes_->GetFE(0)->GetGeomType(), 2 * vorder_ - 1);
  // const IntegrationRule& ir_ni_s = gll_rules.Get(sfes_->GetFE(0)->GetGeomType(), 2 * vorder_ - 1);
  //const IntegrationRule& ir_ni_v = gll_rules.Get(vfes_->GetFE(0)->GetGeomType(), 2 * vorder_ + pmesh_->GetElementTransformation(0)->OrderW());
  //const IntegrationRule& ir_ni_s = gll_rules.Get(sfes_->GetFE(0)->GetGeomType(), 2 * vorder_ + pmesh_->GetElementTransformation(0)->OrderW());

  const IntegrationRule& ir_ni_v = gll_rules.Get(vfes_->GetFE(0)->GetGeomType(), 3 * vorder_);
  const IntegrationRule& ir_ni_s = gll_rules.Get(sfes_->GetFE(0)->GetGeomType(), 2 * vorder_ + 1);

  // Boundary (face) integrators need a rule on the FACE geometry, not the element geometry
  const IntegrationRule& ir_ni_f = gll_rules.Get(pmesh_->GetFaceGeometry(0), 2 * vorder_ + 1);
  
  const int pres_order = pres_fes_->GetMaxElementOrder();
  const IntegrationRule& ir_ni_p = gll_rules.Get(pres_fes_->GetFE(0)->GetGeomType(), 2 * pres_order + 1);

  // Empty array, use where we want operators without BCs
  Array<int> empty;

  // Get Dirichlet dofs
  vfes_->GetEssentialTrueDofs(vel_ess_attr_, vel_ess_tdof_);

  // Navier-slip wall markers
  nslip_attr_.SetSize(pmesh_->bdr_attributes.Max());
  nslip_attr_ = 0;
  for (auto& w : nslip_walls_) {
    for (int i = 0; i < nslip_attr_.Size(); i++) nslip_attr_[i] |= w.attr[i];
  }
  vel_flux_attr_.SetSize(pmesh_->bdr_attributes.Max());
  for (int i = 0; i < vel_flux_attr_.Size(); i++) {
    if (vel_ess_attr_[i] && nslip_attr_[i]) {
      if (rank0_) std::cout << "ERROR: boundary attribute " << i + 1 << " is both Dirichlet and navier-slip" << std::endl;
      exit(1);
    }
    vel_flux_attr_[i] = (vel_ess_attr_[i] || nslip_attr_[i]) ? 1 : 0;
  }
  pres_fes_->GetEssentialTrueDofs(pres_ess_attr_, pres_ess_tdof_);
  if (axisym_) {
    sfes_->GetEssentialTrueDofs(swirl_ess_attr_, swirl_ess_tdof_);
  }

  // Create the operators

  // Variable coefficient Laplacian: \nabla \cdot ( (1/\rho) \nabla )
  L_iorho_form_ = new ParBilinearForm(pres_fes_);
  auto* L_iorho_blfi = new DiffusionIntegrator(*iorho_coeff_);
  if (numerical_integ_) {
    L_iorho_blfi->SetIntRule(&ir_ni_p);
  }
  L_iorho_form_->AddDomainIntegrator(L_iorho_blfi);

  // DiffusionIntegrator *slio_blfi;
  // if (sw_stab_) {
  //   // auto *slio_blfi = new DiffusionIntegrator(*supg_coeff_);
  //   slio_blfi = new DiffusionIntegrator(*supg_coeff_);
  //   // SUPG diffusion
  //   // if (numerical_integ_) {
  //   //   slio_blfi->SetIntRule(&ir_di);
  //   // }
  //   L_iorho_form_->AddDomainIntegrator(slio_blfi);
  // }

  L_iorho_form_->Assemble();
  L_iorho_form_->FormSystemMatrix(pres_ess_tdof_, L_iorho_op_);
  // L_iorho_form_->FormRectangularSystemMatrix(pres_ess_tdof_, empty, L_iorho_op_);  

  // Variable coefficient Laplacian inverse (gets destoryed and rebuilt every step)
  L_iorho_lor_ = new ParLORDiscretization(*L_iorho_form_, pres_ess_tdof_);
  L_iorho_inv_pc_ = new HypreBoomerAMG(L_iorho_lor_->GetAssembledMatrix());
  L_iorho_inv_pc_->SetPrintLevel(pressure_solve_pl_);
  L_iorho_inv_ortho_pc_ = new OrthoSolver(sfes_->GetComm());
  L_iorho_inv_ortho_pc_->SetSolver(*L_iorho_inv_pc_);

  L_iorho_inv_ = new CGSolver(sfes_->GetComm());
  L_iorho_inv_->iterative_mode = true;
  L_iorho_inv_->SetOperator(*L_iorho_op_);
  if (pres_dbcs_.empty()) {
    L_iorho_inv_->SetPreconditioner(*L_iorho_inv_ortho_pc_);
  } else {
    L_iorho_inv_->SetPreconditioner(*L_iorho_inv_pc_);
  }
  L_iorho_inv_->SetPrintLevel(pressure_solve_pl_);
  L_iorho_inv_->SetRelTol(pressure_solve_rtol_);
  L_iorho_inv_->SetAbsTol(pressure_solve_atol_);
  L_iorho_inv_->SetMaxIter(pressure_solve_max_iter_);

  // Forcing term in the velocity equation: du/dt + ... = ... + f
  forcing_form_ = new ParLinearForm(vfes_);
  for (auto& force : forcing_terms_) {
    auto* fdlfi = new VectorDomainLFIntegrator(*force.coeff);
    if (numerical_integ_) {
      fdlfi->SetIntRule(&ir_ni_v);
    }
    forcing_form_->AddDomainIntegrator(fdlfi);
  }

  // The nonlinear (i.e., convection) term
  // Coefficient is -1 so we can just add to rhs
  nlcoeff_.constant = -1.0;
  Nconv_form_ = new ParNonlinearForm(vfes_);
  VectorConvectionNLFIntegrator* nlc_nlfi;
  if (axisym_) {
    nlc_nlfi = new VectorConvectionNLFIntegrator(negative_radius_coeff);
  } else {
    nlc_nlfi = new VectorConvectionNLFIntegrator(nlcoeff_);
  }
  if (numerical_integ_) {
    nlc_nlfi->SetIntRule(&ir_ni_v);
  }
  Nconv_form_->AddDomainIntegrator(nlc_nlfi);
  if (partial_assembly_) {
    Nconv_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
    Nconv_form_->Setup();
  }

  // Mass matrix for the scalar space
  // NB: this is used to add the Q contribution to the RHS of the
  // pressure Poisson equation.  In doing so, we ASSUME that the
  // pressure space and the Q space are the same.  Need to assert this
  // somehow.
  Ms_form_ = new ParBilinearForm(sfes_);
  MassIntegrator* ms_blfi;
  if (axisym_) {
    ms_blfi = new MassIntegrator(radius_coeff);
  } else {
    ms_blfi = new MassIntegrator();
  }
  if (numerical_integ_) {
    ms_blfi->SetIntRule(&ir_ni_s);
  }
  Ms_form_->AddDomainIntegrator(ms_blfi);
  if (partial_assembly_) {
    Ms_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Ms_form_->Assemble();
  Ms_form_->FormSystemMatrix(empty, Ms_op_);

  Ms_rho_form_ = new ParBilinearForm(sfes_);
  MassIntegrator* msr_blfi;
  if (axisym_) {
    msr_blfi = new MassIntegrator(*rad_rho_coeff_);
  } else {
    msr_blfi = new MassIntegrator(*rho_coeff_);
  }
  if (numerical_integ_) {
    msr_blfi->SetIntRule(&ir_ni_s);
  }
  Ms_rho_form_->AddDomainIntegrator(msr_blfi);
  Ms_rho_form_->Assemble();
  Ms_rho_form_->FormSystemMatrix(empty, Ms_rho_op_);

  // Mass matrix for the velocity
  Mv_form_ = new ParBilinearForm(vfes_);
  VectorMassIntegrator* mv_blfi;
  if (axisym_) {
    mv_blfi = new VectorMassIntegrator(radius_coeff);
  } else {
    mv_blfi = new VectorMassIntegrator();
  }
  if (numerical_integ_) {
    mv_blfi->SetIntRule(&ir_ni_v);
  }
  Mv_form_->AddDomainIntegrator(mv_blfi);
  if (partial_assembly_) {
    Mv_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Mv_form_->Assemble();
  Mv_form_->FormSystemMatrix(empty, Mv_op_);

  // Mass matrix (density weighted) for the velocity
  Mv_rho_form_ = new ParBilinearForm(vfes_);
  VectorMassIntegrator* mvr_blfi;
  if (axisym_) {
    mvr_blfi = new VectorMassIntegrator(*rad_rho_coeff_);
  } else {
    mvr_blfi = new VectorMassIntegrator(*rho_coeff_);
  }
  if (numerical_integ_) {
    mvr_blfi->SetIntRule(&ir_ni_v);
  }
  Mv_rho_form_->AddDomainIntegrator(mvr_blfi);
  Mv_rho_form_->Assemble();
  Mv_rho_form_->FormSystemMatrix(empty, Mv_rho_op_);

  // Vector mass matrix for streamwise stability of the velocity gradients
  if (sw_stab_) {
    Mv_stab_form_ = new ParBilinearForm(vfes_);
    VectorMassIntegrator* mvs_blfi;
    mvs_blfi = new VectorMassIntegrator(*supg_coeff_);
    if (numerical_integ_) {
      mvs_blfi->SetIntRule(&ir_ni_v);
    }
    Mv_stab_form_->AddDomainIntegrator(mvs_blfi);
    Mv_stab_form_->Assemble();
    Mv_stab_form_->FormSystemMatrix(empty, Mv_stab_op_);
  }

  // Inverse (unweighted) mass operator (velocity space)
  if (partial_assembly_) {
    Vector diag_pa(vfes_->GetTrueVSize());
    Mv_form_->AssembleDiagonal(diag_pa);
    Mv_inv_pc_ = new OperatorJacobiSmoother(diag_pa, empty);
  } else {
    Mv_inv_pc_ = new HypreSmoother(*Mv_op_.As<HypreParMatrix>());
    dynamic_cast<HypreSmoother*>(Mv_inv_pc_)->SetType(smoother_type_, smoother_passes_);
    dynamic_cast<HypreSmoother*>(Mv_inv_pc_)->SetSOROptions(smoother_relax_weight_, smoother_relax_omega_);
    dynamic_cast<HypreSmoother*>(Mv_inv_pc_)
        ->SetPolyOptions(smoother_poly_order_, smoother_poly_fraction_, smoother_eig_est_);
  }
  Mv_inv_ = new CGSolver(vfes_->GetComm());
  Mv_inv_->iterative_mode = false;
  Mv_inv_->SetOperator(*Mv_op_);
  Mv_inv_->SetPreconditioner(*Mv_inv_pc_);
  Mv_inv_->SetPrintLevel(mass_inverse_pl_);
  Mv_inv_->SetAbsTol(mass_inverse_atol_);
  Mv_inv_->SetRelTol(mass_inverse_rtol_);
  Mv_inv_->SetMaxIter(mass_inverse_max_iter_);

  Mv_rho_inv_pc_ = new HypreSmoother(*Mv_rho_op_.As<HypreParMatrix>());
  dynamic_cast<HypreSmoother*>(Mv_rho_inv_pc_)->SetType(smoother_type_, smoother_passes_);
  dynamic_cast<HypreSmoother*>(Mv_rho_inv_pc_)->SetSOROptions(smoother_relax_weight_, smoother_relax_omega_);
  dynamic_cast<HypreSmoother*>(Mv_rho_inv_pc_)
      ->SetPolyOptions(smoother_poly_order_, smoother_poly_fraction_, smoother_eig_est_);

  Mv_rho_inv_ = new CGSolver(vfes_->GetComm());
  Mv_rho_inv_->iterative_mode = false;
  Mv_rho_inv_->SetOperator(*Mv_rho_op_);
  Mv_rho_inv_->SetPreconditioner(*Mv_rho_inv_pc_);
  Mv_rho_inv_->SetPrintLevel(mass_inverse_pl_);
  Mv_rho_inv_->SetAbsTol(mass_inverse_atol_);
  Mv_rho_inv_->SetRelTol(mass_inverse_rtol_);
  Mv_rho_inv_->SetMaxIter(mass_inverse_max_iter_);

  // Divergence operator
  D_form_ = new ParMixedBilinearForm(vfes_, sfes_);
  VectorDivergenceIntegrator* vd_mblfi;
  if (axisym_) {
    vd_mblfi = new VectorDivergenceIntegrator(radius_coeff);
  } else {
    vd_mblfi = new VectorDivergenceIntegrator();
  }
  if (numerical_integ_) {
    vd_mblfi->SetIntRule(&ir_ni_v);
  }
  D_form_->AddDomainIntegrator(vd_mblfi);
  if (partial_assembly_) {
    D_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  D_form_->Assemble();
  D_form_->FormRectangularSystemMatrix(empty, empty, D_op_);

  // Gradient
  G_form_ = new ParMixedBilinearForm(sfes_, vfes_);
  // auto *g_mblfi = new GradientIntegrator();
  GradientIntegrator* g_mblfi;
  if (axisym_) {
    g_mblfi = new GradientIntegrator(radius_coeff);
  } else {
    g_mblfi = new GradientIntegrator();
  }
  if (numerical_integ_) {
    g_mblfi->SetIntRule(&ir_ni_v);
  }
  G_form_->AddDomainIntegrator(g_mblfi);
  if (partial_assembly_) {
    G_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  G_form_->Assemble();
  G_form_->FormRectangularSystemMatrix(empty, empty, G_op_);

  
  // Gradient from pressure space to velocity space: \int \vphi_i \cdot \nabla \psi_j
  // (identical to G_op_ in equal-order mode)
  Gp_form_ = new ParMixedBilinearForm(pres_fes_, vfes_);
  GradientIntegrator* gp_mblfi;
  if (axisym_) {
    gp_mblfi = new GradientIntegrator(radius_coeff);
  } else {
    gp_mblfi = new GradientIntegrator();
  }
  if (numerical_integ_) {
    gp_mblfi->SetIntRule(&ir_ni_v);
  }
  Gp_form_->AddDomainIntegrator(gp_mblfi);
  if (partial_assembly_) {
    Gp_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Gp_form_->Assemble();
  Gp_form_->FormRectangularSystemMatrix(empty, empty, Gp_op_);

  // Mixed mass: Q (sfes_) tested with pressure functions: \int \psi_i \phi_j
  // (identical to Ms_op_ in equal-order mode)
  Mqp_form_ = new ParMixedBilinearForm(sfes_, pres_fes_);
  MixedScalarMassIntegrator* mqp_mblfi;
  if (axisym_) {
    mqp_mblfi = new MixedScalarMassIntegrator(radius_coeff);
  } else {
    mqp_mblfi = new MixedScalarMassIntegrator();
  }
  if (numerical_integ_) {
    mqp_mblfi->SetIntRule(&ir_ni_s);
  }
  Mqp_form_->AddDomainIntegrator(mqp_mblfi);
  Mqp_form_->Assemble();
  Mqp_form_->FormRectangularSystemMatrix(empty, empty, Mqp_op_);

  // Lumped pressure-space mass (HRZ, strictly positive for every element type).
  // Turns weak divergence into a nodal field; also used by the rotational update.
  Mp_lumped_vec_.SetSize(pres_fes_->GetTrueVSize());
  {
    ParBilinearForm mp_form(pres_fes_);
    MassIntegrator* mp_mi = axisym_ ? new MassIntegrator(radius_coeff) : new MassIntegrator();
    if (numerical_integ_) {
      mp_mi->SetIntRule(&ir_ni_s);
    }
    mp_form.AddDomainIntegrator(new HRZLumpedIntegrator(mp_mi));
    mp_form.Assemble();
    OperatorHandle mp_op;
    mp_form.FormSystemMatrix(empty, mp_op);
    Vector ones(pres_fes_->GetTrueVSize());
    ones = 1.0;
    mp_op->Mult(ones, Mp_lumped_vec_);
  }

  // Divergence tested with pressure functions (what the projection actually enforces)
  Dp_form_ = new ParMixedBilinearForm(vfes_, pres_fes_);
  VectorDivergenceIntegrator* dp_mblfi;
  if (axisym_) {
    dp_mblfi = new VectorDivergenceIntegrator(radius_coeff);
  } else {
    dp_mblfi = new VectorDivergenceIntegrator();
  }
  if (numerical_integ_) {
    dp_mblfi->SetIntRule(&ir_ni_v);
  }
  Dp_form_->AddDomainIntegrator(dp_mblfi);
  Dp_form_->Assemble();
  Dp_form_->FormRectangularSystemMatrix(empty, empty, Dp_op_);

  // Pressure-correction operators
  if (pressure_correction_) {
    // HRZ-lumped rho-weighted velocity mass for the projection (reassembled each step)
    Mv_rho_hrz_form_ = new ParBilinearForm(vfes_);
    {
      VectorMassIntegrator* mi = axisym_ ? new VectorMassIntegrator(*rad_rho_coeff_)
                                         : new VectorMassIntegrator(*rho_coeff_);
      if (numerical_integ_) {
        mi->SetIntRule(&ir_ni_v);
      }
      Mv_rho_hrz_form_->AddDomainIntegrator(new HRZLumpedIntegrator(mi));
    }

    // B0: divergence with the Dirichlet-velocity columns eliminated, so B0^T
    // (the velocity correction) is identically zero at Dirichlet dofs.
    // Deep copy of the assembled Dp_op_ (Dp_op_ itself stays intact for the
    // diagnostic).  NB: do NOT call Dp_form_->ParallelAssemble() here --
    // FormRectangularSystemMatrix() has already freed the form's local matrix.
    pc_B0_ = new HypreParMatrix(*Dp_op_.As<HypreParMatrix>());
    HypreParMatrix* B0e = pc_B0_->EliminateCols(vel_ess_tdof_);
    delete B0e;

    // Navier-slip walls: the correction must not add wall-normal velocity.
    // B0 <- B0 P with the nodal projector P = I - n n^T at slip-wall nodes.
    // Lumped M_rho is the same for every component of a node, so P commutes
    // with it and A = B0 M^{-1} B0^T still gives B u = M_qp Q exactly.
    if (!nslip_walls_.empty()) {
      HypreParMatrix* P = buildNavierSlipProjector();
      HypreParMatrix* B0P = ParMult(pc_B0_, P, true);
      delete P;
      delete pc_B0_;
      pc_B0_ = B0P;
    }

    // pc_inv_ (CG on A) is created in step(): see the note there.

    // Rotational pressure update:  \int psi mu (div u* - Q)
    if (pc_rotational_) {
      pc_div_coeff_ = new DivergenceGridFunctionCoefficient(u_next_gf_);
      if (disable_qt_) {
        pc_rot_coeff_ = new ProductCoefficient(*mu_coeff_, *pc_div_coeff_);
      } else {
        pc_divQ_coeff_ = new SumCoefficient(*pc_div_coeff_, *Qt_coeff_, 1.0, -1.0);
        pc_rot_coeff_ = new ProductCoefficient(*mu_coeff_, *pc_divQ_coeff_);
      }
      pc_rot_form_ = new ParLinearForm(pres_fes_);
      auto* rot_dlfi = new DomainLFIntegrator(*pc_rot_coeff_);
      if (numerical_integ_) {
        rot_dlfi->SetIntRule(&ir_ni_p);
      }
      pc_rot_form_->AddDomainIntegrator(rot_dlfi);
    }
  }
  
  // Helmholtz
  Hv_form_ = new ParBilinearForm(vfes_);
  VectorMassIntegrator* hmv_blfi;
  VectorDiffusionIntegrator* hdv_blfi;

  if (axisym_) {
    hmv_blfi = new VectorMassIntegrator(*rad_rho_over_dt_coeff_);
    hdv_blfi = new VectorDiffusionIntegrator(*rad_mu_coeff_);
  } else {
    hmv_blfi = new VectorMassIntegrator(*rho_over_dt_coeff_);
    hdv_blfi = new VectorDiffusionIntegrator(*mu_coeff_);
  }
  if (numerical_integ_) {
    hmv_blfi->SetIntRule(&ir_ni_v);
    hdv_blfi->SetIntRule(&ir_ni_v);
  }
  Hv_form_->AddDomainIntegrator(hmv_blfi);
  Hv_form_->AddDomainIntegrator(hdv_blfi);
  
  VectorDiffusionIntegrator* shdv_blfi;
  if (sw_stab_) {
    // auto *shdv_blfi = new VectorDiffusionIntegrator(*supg_coeff_);
    shdv_blfi = new VectorDiffusionIntegrator(*supg_coeff_);
    // if (numerical_integ_) {
    //   shdv_blfi->SetIntRule(&ir_di);
    // }
    Hv_form_->AddDomainIntegrator(shdv_blfi);
  }

  if (axisym_) {
    auto* hfv_blfi = new VectorMassIntegrator(*visc_forcing_coeff_);
    Hv_form_->AddDomainIntegrator(hfv_blfi);
  }

  // grad-div stabilization: + gamma (div u, div v).  ElasticityIntegrator(lambda, mu=0)
  if (gamma_gd_ > 0.0) {
    // r-weighted axisymmetric divergence (with u_r/r) needs a custom integrator.
    // NB: runtime check, assert() is compiled out in release (-DNDEBUG) builds.
    if (axisym_) {
      if (rank0_) std::cout << "ERROR: graddiv-gamma > 0 is not supported for axisymmetric runs" << std::endl;
      exit(1);
    }
    graddiv_coeff_ = new ConstantCoefficient(gamma_gd_);
    graddiv_zero_coeff_ = new ConstantCoefficient(0.0);
    auto* gd_blfi = new ElasticityIntegrator(*graddiv_coeff_, *graddiv_zero_coeff_);
    if (numerical_integ_) {
      gd_blfi->SetIntRule(&ir_ni_v);
    }
    Hv_form_->AddDomainIntegrator(gd_blfi);
  }

  // Navier-slip walls: Nitsche boundary-face terms on the Helmholtz operator
  if (!nslip_walls_.empty()) {
    Smag_gf_ = new ParGridFunction(sfes_);
    *Smag_gf_ = 0.0;
    Smag_vec_.SetSize(sfes_->GetTrueVSize());
    Smag_vec_ = 0.0;
    Smag_coeff_ = new GridFunctionCoefficient(Smag_gf_);

    for (auto& w : nslip_walls_) {
      if (w.href <= 0.0) {
        // default reference resolution: min h_n/p over this wall
        double hmin = 1.0e300;
        for (int be = 0; be < pmesh_->GetNBE(); be++) {
          if (!w.attr[pmesh_->GetBdrAttribute(be) - 1]) continue;
          FaceElementTransformations* tr = pmesh_->GetBdrFaceTransformations(be);
          const int p = std::max(vfes_->GetFE(tr->Elem1No)->GetOrder(), 1);
          hmin = std::min(hmin, WallNormalHeight(*tr, p) / p);
        }
        MPI_Allreduce(&hmin, &w.href, 1, MPI_DOUBLE, MPI_MIN, vfes_->GetComm());
      }
      const double kfac = w.K / (w.Uref * w.href);
      Hv_form_->AddBdrFaceIntegrator(new NavierSlipNitscheIntegrator(*mu_coeff_, *Smag_coeff_, kfac, w.eta0, axisym_),
                                     w.attr);
      if (rank0_) {
        std::cout << "Tomboulides: navier-slip wall: K = " << w.K << ", U_ref = " << w.Uref << ", h_ref = " << w.href
                  << ", eta = " << w.eta0 << "*p^2;  lambda = K h_eff^3 |S| / (U_ref h_ref)"
                  << "  (= C h^3|S|/nu with C = K nu/(U_ref h_ref))" << std::endl;
      }
    }
  }

  Hv_form_->Assemble();
  Hv_form_->FormSystemMatrix(vel_ess_tdof_, Hv_op_);

  // Helmholtz solver
  Hv_inv_pc_ = new HypreSmoother(*Hv_op_.As<HypreParMatrix>());
  dynamic_cast<HypreSmoother*>(Hv_inv_pc_)->SetType(smoother_type_, smoother_passes_);
  dynamic_cast<HypreSmoother*>(Hv_inv_pc_)->SetSOROptions(hsmoother_relax_weight_, hsmoother_relax_omega_);
  dynamic_cast<HypreSmoother*>(Hv_inv_pc_)
      ->SetPolyOptions(smoother_poly_order_, smoother_poly_fraction_, smoother_eig_est_);

  Hv_inv_ = new CGSolver(vfes_->GetComm());
  Hv_inv_->iterative_mode = true;
  Hv_inv_->SetOperator(*Hv_op_);
  Hv_inv_->SetPreconditioner(*Hv_inv_pc_);
  Hv_inv_->SetPrintLevel(hsolve_pl_);
  Hv_inv_->SetAbsTol(hsolve_atol_);
  Hv_inv_->SetRelTol(hsolve_rtol_);
  Hv_inv_->SetMaxIter(hsolve_max_iter_);

  //
  pp_div_bdr_form_ = new ParLinearForm(sfes_);
  BoundaryNormalLFIntegrator* ppd_bnlfi;
  if (axisym_) {
    rad_pp_div_coeff_ = new ScalarVectorProductCoefficient(radius_coeff, *pp_div_coeff_);
    ppd_bnlfi = new BoundaryNormalLFIntegrator(*rad_pp_div_coeff_);
  } else {
    ppd_bnlfi = new BoundaryNormalLFIntegrator(*pp_div_coeff_);
  }
  if (numerical_integ_) {
    ppd_bnlfi->SetIntRule(&ir_ni_f);
  }
  pp_div_bdr_form_->AddBoundaryIntegrator(ppd_bnlfi, vel_flux_attr_);  // u.n given on Dirichlet AND navier-slip walls

  // <u_D.n, psi>: tested with PRESSURE functions (Neumann data of the Poisson problem)
  u_bdr_form_ = new ParLinearForm(pres_fes_);
  for (auto& vel_dbc : vel_dbcs_) {
    BoundaryNormalLFIntegrator* ubdr_bnlfi;
    if (axisym_) {
      rad_vel_coeff_.push_back(new ScalarVectorProductCoefficient(radius_coeff, *vel_dbc.coeff));
      ubdr_bnlfi = new BoundaryNormalLFIntegrator(*rad_vel_coeff_[rad_vel_coeff_.size() - 1]);
    } else {
      ubdr_bnlfi = new BoundaryNormalLFIntegrator(*vel_dbc.coeff);
    }
    if (numerical_integ_) {
      ubdr_bnlfi->SetIntRule(&ir_ni_f);
    }
    u_bdr_form_->AddBoundaryIntegrator(ubdr_bnlfi, vel_dbc.attr);
  }
  // for slip, can we just add another boundary integrator with vel_ess_attr? (u*n=0 at slip walls)
  //    u_bdr_form_->AddBoundaryIntegrator(ubdr_bnlfi, vel_ess_attr_);  

  
  S_poisson_form_ = new ParLinearForm(vfes_);
  VectorDomainLFIntegrator* s_rhs_dlfi;
  if (axisym_) {
    s_rhs_dlfi = new VectorDomainLFIntegrator(*rad_S_poisson_coeff_);
  } else {
    s_rhs_dlfi = new VectorDomainLFIntegrator(*S_poisson_coeff_);
  }
  if (numerical_integ_) {
    s_rhs_dlfi->SetIntRule(&ir_ni_v);
  }
  S_poisson_form_->AddDomainIntegrator(s_rhs_dlfi);

  S_mom_form_ = new ParLinearForm(vfes_);
  VectorDomainLFIntegrator* s_mom_dlfi;
  if (axisym_) {
    s_mom_dlfi = new VectorDomainLFIntegrator(*rad_S_mom_coeff_);
  } else {
    s_mom_dlfi = new VectorDomainLFIntegrator(*S_mom_coeff_);
  }
  if (numerical_integ_) {
    s_mom_dlfi->SetIntRule(&ir_ni_v);
  }
  S_mom_form_->AddDomainIntegrator(s_mom_dlfi);

  if (axisym_) {
    Faxi_poisson_form_ = new ParLinearForm(sfes_);
    auto* f_rhs_dlfi = new DomainLFIntegrator(*pp_div_rad_comp_coeff_);
    if (numerical_integ_) {
      f_rhs_dlfi->SetIntRule(&ir_ni_s);
    }
    Faxi_poisson_form_->AddDomainIntegrator(f_rhs_dlfi);

    ur_conv_axi_form_ = new ParLinearForm(vfes_);
    auto* urca_dlfi = new VectorDomainLFIntegrator(*ur_conv_forcing_coeff_);
    if (numerical_integ_) {
      urca_dlfi->SetIntRule(&ir_ni_v);
    }
    ur_conv_axi_form_->AddDomainIntegrator(urca_dlfi);

    // Helmholtz
    Hs_form_ = new ParBilinearForm(sfes_);
    auto* hms_blfi = new MassIntegrator(*rad_rho_over_dt_coeff_);
    auto* hds_blfi = new DiffusionIntegrator(*rad_mu_coeff_);
    auto* hfs_blfi = new MassIntegrator(*mu_over_rad_coeff_);

    DiffusionIntegrator* shds_blfi;
    if (sw_stab_) {
      // auto *shds_blfi = new DiffusionIntegrator(*supg_coeff_);
      shds_blfi = new DiffusionIntegrator(*supg_coeff_);
      Hs_form_->AddDomainIntegrator(shds_blfi);
    }

    Hs_form_->AddDomainIntegrator(hms_blfi);
    Hs_form_->AddDomainIntegrator(hds_blfi);
    Hs_form_->AddDomainIntegrator(hfs_blfi);

    Hs_form_->Assemble();
    Hs_form_->FormSystemMatrix(swirl_ess_tdof_, Hs_op_);

    Hs_inv_pc_ = new HypreSmoother(*Hs_op_.As<HypreParMatrix>());
    dynamic_cast<HypreSmoother*>(Hs_inv_pc_)->SetType(smoother_type_, smoother_passes_);
    dynamic_cast<HypreSmoother*>(Hs_inv_pc_)->SetSOROptions(hsmoother_relax_weight_, hsmoother_relax_omega_);
    dynamic_cast<HypreSmoother*>(Hs_inv_pc_)
        ->SetPolyOptions(smoother_poly_order_, smoother_poly_fraction_, smoother_eig_est_);

    Hs_inv_ = new CGSolver(sfes_->GetComm());
    Hs_inv_->iterative_mode = true;
    Hs_inv_->SetOperator(*Hs_op_);
    Hs_inv_->SetPreconditioner(*Hs_inv_pc_);
    Hs_inv_->SetPrintLevel(hsolve_pl_);
    Hs_inv_->SetAbsTol(hsolve_atol_);
    Hs_inv_->SetRelTol(hsolve_rtol_);
    Hs_inv_->SetMaxIter(hsolve_max_iter_);

    // Convection terms
    As_form_ = new ParBilinearForm(sfes_);

    // NB: -1 so that sign is correct on rhs
    auto* as_blfi = new ConvectionIntegrator(*rad_rhou_coeff_, -1.0);

    As_form_->AddDomainIntegrator(as_blfi);
    As_form_->Assemble();
    As_form_->FormSystemMatrix(empty, As_op_);

    rho_ur_ut_form_ = new ParLinearForm(sfes_);
    auto* rurut_dlfi = new DomainLFIntegrator(*rho_ur_ut_coeff_);
    rho_ur_ut_form_->AddDomainIntegrator(rurut_dlfi);

    swirl_var_viscosity_form_ = new ParLinearForm(sfes_);
    auto* svv_dlfi = new DomainLFIntegrator(*swirl_var_viscosity_coeff_);
    swirl_var_viscosity_form_->AddDomainIntegrator(svv_dlfi);

    // \int phi u_r : the extra axisymmetric divergence term (D carries the r weight)
    divu_axi_form_ = new ParLinearForm(pres_fes_);
    divu_axi_form_->AddDomainIntegrator(new DomainLFIntegrator(*u_next_rad_coeff_));
  }

  // Ensure u_vec_ consistent with u_curr_gf_
  u_curr_gf_->GetTrueDofs(u_vec_);
  if (axisym_) {
    utheta_gf_->GetTrueDofs(utheta_vec_);
  }

  *u_next_gf_ = *u_curr_gf_;
  u_next_gf_->GetTrueDofs(u_next_vec_);

  evaluateVelocityGradient();

  // for taylor-hood compatability with to,boulides
  p_gf_->ProjectGridFunction(*pBig_gf_);

}

void Tomboulides::initializeIO(IODataOrganizer& io) const {
  io.registerIOFamily("Velocity", "/velocity", u_curr_gf_, true, true, vfec_);
  io.registerIOVar("/velocity", "x-comp", 0);
  if (dim_ >= 2) io.registerIOVar("/velocity", "y-comp", 1);
  if (dim_ == 3) io.registerIOVar("/velocity", "z-comp", 2);

  if (axisym_) {
    io.registerIOFamily("Velocity azimuthal", "/swirl", utheta_gf_, true, true, sfec_);
    io.registerIOVar("/swirl", "swirl", 0);
  }

  // if (taylor_hood_) {
  //   io.registerIOFamily("Pressure", "/pressure", p_gf_, true, true, pfec_);
  //   io.registerIOVar("/pressure", "pressure", 0);
  // }

  // For compatability with tomb-restarts: must project this read-in pBig to p (sfes->pfes)
  if (taylor_hood_) {
    io.registerIOFamily("Pressure", "/pressure", pBig_gf_, true, true, sfec_);
    io.registerIOVar("/pressure", "pressure", 0);
  }

  if (pressure_write_ && !taylor_hood_) {
    io.registerIOFamily("Pressure", "/pressure", p_gf_, true, false, pfec_);
    io.registerIOVar("/pressure", "pressure", 0);
  }

}

void Tomboulides::initializeViz(mfem::ParaViewDataCollection& pvdc) const {
  pvdc.RegisterField("velocity", u_curr_gf_);
  pvdc.RegisterField("pressure", p_gf_);
  pvdc.RegisterField("divergence", divu_gf_);    
  if (axisym_) {
    pvdc.RegisterField("swirl", utheta_gf_);
  }
  // if (slip_exist_) {
  //   pvdc.RegisterField("slip", slip_gf_);    
  // }
}

void Tomboulides::initializeStats(Averaging& average, IODataOrganizer& io, bool continuation) const {
  if (average.ComputeMean()) {
    // fields for averaging
    average.registerField(std::string("velocity"), u_curr_gf_, true, 0, dim_);
    average.registerField(std::string("pressure"), p_gf_, false, 0, 1);
    average.registerField(std::string("dissipation"), epsi_gf_, false, 0, 1);

    // io init
    io.registerIOFamily("Time-averaged velocity", "/meanVel", average.GetMeanField(std::string("velocity")), false,
                        continuation, vfec_);
    io.registerIOVar("/meanVel", "<u>", 0, true);
    if (dim_ >= 2) io.registerIOVar("/meanVel", "<v>", 1, true);
    if (dim_ == 3) io.registerIOVar("/meanVel", "<w>", 2, true);

    io.registerIOFamily("Time-averaged pressure", "/meanPres", average.GetMeanField(std::string("pressure")), false,
                        continuation, taylor_hood_ ? pfec_ : sfec_);
    io.registerIOVar("/meanPres", "<P>", 0, true);

    io.registerIOFamily("Time-averaged dissipation", "/meanEpsi", average.GetMeanField(std::string("dissipation")),
                        false, continuation, sfec_);
    io.registerIOVar("/meanEpsi", "<e>", 0, true);

    // rms
    io.registerIOFamily("RMS velocity fluctuation", "/rmsData", average.GetVariField(std::string("velocity")), false,
                        continuation, vfec_);
    if (nvel_ == 3) {
      io.registerIOVar("/rmsData", "uu", 0, true);
      io.registerIOVar("/rmsData", "vv", 1, true);
      io.registerIOVar("/rmsData", "ww", 2, true);
      io.registerIOVar("/rmsData", "uv", 3, true);
      io.registerIOVar("/rmsData", "uw", 4, true);
      io.registerIOVar("/rmsData", "vw", 5, true);
    } else if (nvel_ == 2) {
      io.registerIOVar("/rmsData", "uu", 0, true);
      io.registerIOVar("/rmsData", "vv", 1, true);
      io.registerIOVar("/rmsData", "uv", 2, true);
    } else {
      // only nvel = 2 or 3 supported
      assert(false);
    }
  }
}

void Tomboulides::computeDissipation(Averaging& average, const int iter) {
  if (average.ComputeMean()) {
    int sample_interval = average.GetSamplesInterval();
    int sample_start = average.GetStartMean();
    if (iter % sample_interval == 0 && iter >= sample_start) {
      // fluctuating velocity u' = u - <u>   (local storage only: gradU_, gradV_,
      // gradW_ and their grid functions feed the turbulence model and SUPG and
      // must keep holding gradients of the full velocity)
      const int vsize = vfes_->GetTrueVSize();
      Vector up(vsize), umean(vsize), dup(vsize), tmpv(vsize);
      u_curr_gf_->GetTrueDofs(up);
      average.GetMeanField("velocity")->GetTrueDofs(umean);
      up.Add(-1.0, umean);

      // Galerkin projection of grad(u'_i), one component at a time
      ParGridFunction gup_gf(vfes_), gvp_gf(vfes_), gwp_gf(vfes_);
      gwp_gf = 0.0;
      ParGridFunction* grad_gf[3] = {&gup_gf, &gvp_gf, &gwp_gf};
      for (int c = 0; c < dim_; c++) {
        setScalarFromVector(up, c, &tmpR0_);
        G_op_->Mult(tmpR0_, tmpv);
        Mv_inv_->Mult(tmpv, dup);
        grad_gf[c]->SetFromTrueDofs(dup);
      }

      const double* dmu = mu_total_gf_->HostRead();
      const double* drho = (*thermo_interface_->density).HostRead();
      const double* dG[3] = {gup_gf.HostRead(), gvp_gf.HostRead(), gwp_gf.HostRead()};
      double* depsi = epsi_gf_->HostReadWrite();

      // epsilon = 2 nu s'_ij s'_ij,  s'_ij = (du'_i/dx_j + du'_j/dx_i) / 2
      const int Sdof = epsi_gf_->Size();
      for (int dof = 0; dof < Sdof; dof++) {
        double sum = 0.0;
        for (int i = 0; i < dim_; i++) {
          for (int j = 0; j < dim_; j++) {
            const double sij = 0.5 * (dG[i][dof + j * Sdof] + dG[j][dof + i * Sdof]);
            sum += sij * sij;
          }
        }
        depsi[dof] = 2.0 * (dmu[dof] / drho[dof]) * sum;
      }
    }
  }
}

void Tomboulides::step() {
  //------------------------------------------------------------------------
  // The time step is split into 4 large chunks:
  //
  // 1) Update all operators that may have been invalidated by updates
  // outside of this class (e.g., changes to the density b/c the
  // thermochemistry model took a step
  //
  // 2) Compute vstar/dt according to eqn (2.3) from Tomboulides
  //
  // 3) Solve the Poisson equation for the pressure.  This is a
  // generalized (for variable dynamic viscosity) version of eqn (2.6)
  // from Tomboulides.
  //
  // 4) Solve the Helmholtz equation for the velocity.  This is a
  // generalized version of eqns (2.8) and (2.9) from Tomboulides.
  //
  // With scheme = pressure-correction, step 3 is skipped (the Helmholtz
  // solve uses p^n) and
  //
  // 5) Project u* so that div u = Q, and update p (incremental, optionally
  // rotational).
  //------------------------------------------------------------------------

  // For convenience, get time and dt
  const double time = coeff_.time;
  const double dt = coeff_.dt;

  const double t_step0 = MPI_Wtime();

  // Ensure u_vec_ consistent with u_curr_gf_
  u_curr_gf_->GetTrueDofs(u_vec_);

  //------------------------------------------------------------------------
  // Step 1: Update any operators invalidated by changing data
  // external to this class
  // ------------------------------------------------------------------------

  // Update total viscosity field
  updateTotalViscosity();

  // update vel-state dependent slip BC, can add flag to skip if no slip bc's present
  // if (slip_exist_) updateSlipBC();   

  // Update 1/rho field
  (*iorho_gf_) = 1.0;
  (*iorho_gf_) /= (*thermo_interface_->density);

  // Update the variable coefficient Laplacian to account for change
  // in density
  const double t_rebuild0 = MPI_Wtime();
  Array<int> empty;  
  sw_press_.Start();
  L_iorho_form_->Update();
  L_iorho_form_->Assemble();
  L_iorho_form_->FormSystemMatrix(pres_ess_tdof_, L_iorho_op_);
  // L_iorho_form_->FormRectangularSystemMatrix(pres_ess_tdof_, empty, L_iorho_op_);    

  // Update inverse for the variable coefficient Laplacian
  // TODO(trevilo): Really need to delete and recreate???
  delete L_iorho_inv_;
  delete L_iorho_inv_ortho_pc_;
  delete L_iorho_inv_pc_;
  delete L_iorho_lor_;

  L_iorho_lor_ = new ParLORDiscretization(*L_iorho_form_, pres_ess_tdof_);
  L_iorho_inv_pc_ = new HypreBoomerAMG(L_iorho_lor_->GetAssembledMatrix());
  L_iorho_inv_pc_->SetPrintLevel(pressure_solve_pl_);
  L_iorho_inv_pc_->SetCoarsening(amg_coarsening_);
  L_iorho_inv_pc_->SetAggressiveCoarsening(amg_aggresive_);
  L_iorho_inv_pc_->SetInterpolation(amg_interpolation_);
  L_iorho_inv_pc_->SetStrengthThresh(pressure_strength_thres_);
  L_iorho_inv_pc_->SetRelaxType(amg_relax_);
  L_iorho_inv_pc_->SetMaxLevels(amg_max_levels_);
  L_iorho_inv_pc_->SetMaxIter(amg_max_iters_);
  L_iorho_inv_pc_->SetTol(0);
  L_iorho_inv_pc_->SetErrorMode(HypreSolver::IGNORE_HYPRE_ERRORS);
  // NOTE: other cycle types (i.e. not V-cycle) do not scale well in parallel, so option removed for now
  // L_iorho_inv_pc_->SetCycleType(1);
  L_iorho_inv_ortho_pc_ = new OrthoSolver(sfes_->GetComm());
  L_iorho_inv_ortho_pc_->SetSolver(*L_iorho_inv_pc_);

  L_iorho_inv_ = new CGSolver(sfes_->GetComm());
  L_iorho_inv_->iterative_mode = true;
  L_iorho_inv_->SetOperator(*L_iorho_op_);
  if (pres_dbcs_.empty()) {
    L_iorho_inv_->SetPreconditioner(*L_iorho_inv_ortho_pc_);
  } else {
    L_iorho_inv_->SetPreconditioner(*L_iorho_inv_pc_);
  }
  L_iorho_inv_->SetPrintLevel(pressure_solve_pl_);
  L_iorho_inv_->SetRelTol(pressure_solve_rtol_);
  L_iorho_inv_->SetAbsTol(pressure_solve_atol_);
  L_iorho_inv_->SetMaxIter(pressure_solve_max_iter_);
  sw_press_.Stop();

  // Update density weighted mass
  // Array<int> empty;
  Mv_rho_form_->Update();
  Mv_rho_form_->Assemble();
  Mv_rho_form_->FormSystemMatrix(empty, Mv_rho_op_);

  Mv_rho_inv_->SetOperator(*Mv_rho_op_);

  // Update the Helmholtz operator and inverse
  sw_helm_.Start();
  Hv_bdfcoeff_.constant = coeff_.bd0 / dt;
  Hv_form_->Update();
  Hv_form_->Assemble();
  Hv_form_->FormSystemMatrix(vel_ess_tdof_, Hv_op_);

  Hv_inv_->SetOperator(*Hv_op_);

  sw_helm_.Stop();
  stats_.t_rebuild += MPI_Wtime() - t_rebuild0;

  //------------------------------------------------------------------------
  // Step 2: Compute vstar / dt (as in eqn 2.3 from Tomboulides)
  // ------------------------------------------------------------------------

  // Evaluate the forcing at the end of the time step
  for (auto& force : forcing_terms_) {
    force.coeff->SetTime(time + dt);
  }

  // Boundary data at the new time level (used by strong projection AND by the
  // u_D.n Neumann data for the pressure, which then carries d(u_D.n)/dt)
  for (auto& vel_dbc : vel_dbcs_) vel_dbc.coeff->SetTime(time + dt);
  for (auto& pres_dbc : pres_dbcs_) pres_dbc.coeff->SetTime(time + dt);
  for (auto& swirl_dbc : swirl_dbcs_) swirl_dbc.coeff->SetTime(time + dt);
  forcing_form_->Assemble();
  forcing_form_->ParallelAssemble(forcing_vec_);

  // Evaluate the nonlinear---i.e. convection---term in the velocity eqn
  Nconv_form_->Mult(u_vec_, N_vec_);
  Nconv_form_->Mult(um1_vec_, Nm1_vec_);
  Nconv_form_->Mult(um2_vec_, Nm2_vec_);

  {
    const auto d_N = N_vec_.Read();
    const auto d_Nm1 = Nm1_vec_.Read();
    const auto d_Nm2 = Nm2_vec_.Read();
    auto d_force = forcing_vec_.ReadWrite();
    const auto ab1 = coeff_.ab1;
    const auto ab2 = coeff_.ab2;
    const auto ab3 = coeff_.ab3;
    MFEM_FORALL(i, forcing_vec_.Size(), { d_force[i] += (ab1 * d_N[i] + ab2 * d_Nm1[i] + ab3 * d_Nm2[i]); });
  }

  if (axisym_) {
    // Extrapolate the swirl velocity
    {
      const auto d_u = utheta_vec_.Read();
      const auto d_um1 = utheta_m1_vec_.Read();
      const auto d_um2 = utheta_m2_vec_.Read();
      auto d_uext = utheta_next_vec_.Write();
      const auto ab1 = coeff_.ab1;
      const auto ab2 = coeff_.ab2;
      const auto ab3 = coeff_.ab3;
      MFEM_FORALL(i, utheta_next_vec_.Size(), { d_uext[i] = ab1 * d_u[i] + ab2 * d_um1[i] + ab3 * d_um2[i]; });
    }
    utheta_next_gf_->SetFromTrueDofs(utheta_next_vec_);

    // evaluate the rho u_{\theta}^2 term (from convection)
    ur_conv_axi_form_->Assemble();
    ur_conv_axi_form_->ParallelAssemble(ur_conv_forcing_vec_);
    forcing_vec_ += ur_conv_forcing_vec_;
  }

  // vstar / dt = M^{-1} (extrapolated nonlinear + forcing) --- eqn.
  Mv_inv_->Mult(forcing_vec_, ustar_vec_);
  stats_.n_mv += Mv_inv_->GetNumIterations();
  stats_.c_mv++;
  if (!Mv_inv_->GetConverged()) {
    if (rank0_) std::cout << "ERROR: Mv inverse did not converge." << std::endl;
    exit(1);
  }
  // TODO(trevilo): track linear solve
  // iter_mvsolve = MvInv->GetNumIterations();
  // res_mvsolve = MvInv->GetFinalNorm();

  // vstar / dt += BDF contribution
  {
    const double bd1idt = -coeff_.bd1 / dt;
    const double bd2idt = -coeff_.bd2 / dt;
    const double bd3idt = -coeff_.bd3 / dt;
    const auto d_u = u_vec_.Read();
    const auto d_um1 = um1_vec_.Read();
    const auto d_um2 = um2_vec_.Read();
    auto d_ustar = ustar_vec_.ReadWrite();
    MFEM_FORALL(i, ustar_vec_.Size(), { d_ustar[i] += bd1idt * d_u[i] + bd2idt * d_um1[i] + bd3idt * d_um2[i]; });
  }

  // At this point ustar_vec_ holds vstar/dt!

  // NB: axisymmetric (no swirl!) implemented to here

  //------------------------------------------------------------------------
  // Step 3: Poisson
  // ------------------------------------------------------------------------

  // note: rather than rely on curl-curl magic, we can just have pressure live
  // in p-1 space and define pressure laplacian to map H1(p-1) -> H1(p)
  // and the grad operator used in velocity would also take H1(p-1) -> H1(p)
  // this should further remove any oscillations (or H1 and L2 spaces)
  
  // Extrapolate the velocity field (and store in u_next_gf_)
  {
    const auto d_u = u_vec_.Read();
    const auto d_um1 = um1_vec_.Read();
    const auto d_um2 = um2_vec_.Read();
    auto d_uext = uext_vec_.Write();
    const auto ab1 = coeff_.ab1;
    const auto ab2 = coeff_.ab2;
    const auto ab3 = coeff_.ab3;
    MFEM_FORALL(i, uext_vec_.Size(), { d_uext[i] = ab1 * d_u[i] + ab2 * d_um1[i] + ab3 * d_um2[i]; });
  }
  u_next_gf_->SetFromTrueDofs(uext_vec_);

  if (pressure_correction_) {
    // Pressure correction: no pressure solve before the Helmholtz step.  The
    // Helmholtz solve uses p^n (already in p_gf_), and the projection after it
    // enforces div u = Q.  Load the fields the Helmholtz rhs needs.
    assert(thermo_interface_->thermal_divergence != nullptr);
    thermo_interface_->thermal_divergence->GetTrueDofs(Qt_vec_);
    thermo_interface_->density->GetTrueDofs(rho_vec_);
    mu_total_gf_->GetTrueDofs(mu_vec_);
    p_gf_->GetTrueDofs(p_vec_);
  } else {
    // Evaluate the double curl of the extrapolated velocity field
    if (axisym_) {
      ComputeCurlAxi(*u_next_gf_, *curl_gf_, false);
      ComputeCurlAxi(*curl_gf_, *curlcurl_gf_, true);
    } else {
      if (dim_ == 2) {
        ComputeCurl2D(*u_next_gf_, *curl_gf_, false);
        ComputeCurl2D(*curl_gf_, *curlcurl_gf_, true);
      } else {
        ComputeCurl3D(*u_next_gf_, *curl_gf_);
        ComputeCurl3D(*curl_gf_, *curlcurl_gf_);
      }
    }
    curlcurl_gf_->GetTrueDofs(pp_div_vec_);

    // Negate b/c term that appears in residual is -curl curl u
    pp_div_vec_.Neg();

    // TODO(trevilo): This calculation of the pressure Poisson RHS
    // assumes that mu is constant (i.e., there are terms that are
    // proportional to grad(mu) that are not included below).  Relax
    // this assumption by adding the necessary terms!

    // Compute and add grad(Qt) contribution
    assert(thermo_interface_->thermal_divergence != nullptr);
    thermo_interface_->thermal_divergence->GetTrueDofs(Qt_vec_);
    G_op_->Mult(Qt_vec_, resu_vec_);
    Mv_inv_->Mult(resu_vec_, grad_Qt_vec_);
    stats_.n_mv += Mv_inv_->GetNumIterations();
    stats_.c_mv++;
    if (!Mv_inv_->GetConverged()) {
      if (rank0_) std::cout << "ERROR: Mv inverse did not converge (grad Qt calc)." << std::endl;
      exit(1);
    }
    grad_Qt_vec_ *= (4. / 3);

    // disable Qt 1
    if (!disable_qt_) {
      pp_div_vec_ += grad_Qt_vec_;
    }

    // Multiply pp_div_vec_ by nu
    // TODO(trevilo): This is ugly.  Find a better way.
    thermo_interface_->density->GetTrueDofs(rho_vec_);
    mu_total_gf_->GetTrueDofs(mu_vec_);
    if (dim_ == 2) {
      auto d_pp_div_vec = pp_div_vec_.ReadWrite();
      auto d_rho = rho_vec_.Read();
      auto d_mu = mu_vec_.Read();
      auto nnode = rho_vec_.Size();
      MFEM_FORALL(i, nnode, {
        d_pp_div_vec[i] *= (d_mu[i] / d_rho[i]);
        d_pp_div_vec[nnode + i] *= (d_mu[i] / d_rho[i]);
      });
    } else {
      auto d_pp_div_vec = pp_div_vec_.ReadWrite();
      auto d_rho = rho_vec_.Read();
      auto d_mu = mu_vec_.Read();
      auto nnode = rho_vec_.Size();
      MFEM_FORALL(i, nnode, {
        d_pp_div_vec[i] *= (d_mu[i] / d_rho[i]);
        d_pp_div_vec[nnode + i] *= (d_mu[i] / d_rho[i]);
        d_pp_div_vec[2 * nnode + i] *= (d_mu[i] / d_rho[i]);
      });
    }

    if (sw_stab_) {
      // Update matrix
      Array<int> empty;
      Mv_stab_form_->Update();
      Mv_stab_form_->Assemble();
      Mv_stab_form_->FormSystemMatrix(empty, Mv_stab_op_);

      // For each component i:  (1/rho) div( K grad u_i ).
      // Mv_stab * grad u_i is a DUAL vector; map it back to primal coefficients
      // with Mv^{-1} before applying the divergence operator.  resu_vec_ is
      // free scratch here (it is reset at the start of step 4).
      Vector* grads[3] = {&gradU_, &gradV_, &gradW_};
      for (int c = 0; c < dim_; c++) {
        Mv_stab_op_->Mult(*grads[c], tmpR1_);  // dual:   \int K grad(u_c) . vphi
        Mv_inv_->Mult(tmpR1_, resu_vec_);      // primal: K grad(u_c)
        D_op_->Mult(resu_vec_, tmpR0b_);       // dual:   \int phi div(K grad u_c)
        setVectorFromScalar(tmpR0b_, c, &swDiff_vec_);
      }
      Mv_rho_inv_->Mult(swDiff_vec_, tmpR1_);  // primal: (1/rho) div(K grad u)
      pp_div_vec_ += tmpR1_;
    }

    // printf("%f\n", tmpR1_.Norml2());
    // Add ustar/dt contribution
    pp_div_vec_ += ustar_vec_;

    // Evaluate and add variable viscosity terms -> change spaces for this guy
    S_poisson_form_->Assemble();
    S_poisson_form_->ParallelAssemble(ress_vec_);
    Mv_rho_inv_->Mult(ress_vec_, S_poisson_vec_);
    pp_div_vec_ += S_poisson_vec_;

    pp_div_gf_->SetFromTrueDofs(pp_div_vec_);

    // Pressure-Poisson rhs.  With F = pp_div_vec_ and the Neumann data on
    // Dirichlet-velocity boundaries  (1/rho) dp/dn = F.n - (bd0/dt) u_D.n,
    //
    //   (1/rho grad p, grad phi) = (F, grad phi) + (bd0/dt)(Q, phi) - (bd0/dt) <u_D.n, phi>
    //
    // The u_D.n term is the d(u.n)/dt part of the Neumann condition (NOT a Qt
    // term); for steady u_D it cancels the BDF history terms inside F.n.
    // In axisymmetric mode the r-weight lives in G, Ms and u_bdr, and
    // (r F, grad phi) already contains the extra  \int phi F_r  term, so
    // Faxi_poisson_form_ is not needed on this path.
    if (ibp_poisson_rhs_) {
      Gp_op_->MultTranspose(pp_div_vec_, resp_vec_);  // (F, grad psi)

      if (!disable_qt_) {
        Mqp_op_->AddMult(Qt_vec_, resp_vec_, coeff_.bd0 / dt);  // (Q, psi)
      }

      u_bdr_form_->Assemble();
      u_bdr_form_->ParallelAssemble(u_bdr_vec_);
      resp_vec_.Add(-coeff_.bd0 / dt, u_bdr_vec_);
    } else {
      // rhs = div(pp_div_vec_)
      D_op_->Mult(pp_div_vec_, resp_vec_);

      // Add Qt term (rhs += -bd0 * Qt / dt)
      // disable Qt 2
      if (!disable_qt_) {
        Ms_op_->AddMult(Qt_vec_, resp_vec_, -coeff_.bd0 / dt);
      }

      // Add axisymmetric "forcing" term to rhs
      if (axisym_) {
        pp_div_gf_->HostRead();
        {
          // Copy radial components of pp_div_gf_.  We should be able to
          // just make pp_div_rad_comp_gf_ wrap pp_div_gf_, but that is
          // causing problems (that aren't understood) on some gpu
          // systems.  As a workaround, we copy instead.
          auto d_pp_div_rad = pp_div_rad_comp_gf_->Write();
          auto d_pp_div = pp_div_gf_->Read();
          MFEM_FORALL(i, pp_div_rad_comp_gf_->Size(), { d_pp_div_rad[i] = d_pp_div[i]; });
        }
        pp_div_rad_comp_gf_->HostRead();

        Faxi_poisson_form_->Update();
        Faxi_poisson_form_->Assemble();
        Faxi_poisson_form_->ParallelAssemble(Faxi_poisson_vec_);
        resp_vec_ += Faxi_poisson_vec_;
      }

      // Negate residual s.t. sign is consistent with -\nabla ( (1/\rho) \cdot \nabla p ) on LHS
      resp_vec_.Neg();

      // Add boundary terms to residual
      pp_div_bdr_form_->Assemble();
      pp_div_bdr_form_->ParallelAssemble(pp_div_bdr_vec_);
      resp_vec_.Add(1.0, pp_div_bdr_vec_);

      // 1 oct 2026: why is this added? there is no ibp on this term, and if there is, it is zero \int_bdr{phi*u}dn
      // OH, this is the term from Qt (div(n[n+1]))! BUT, there is still no ibp on Qt -> it is complete...
      // is this effectively allowing divergence at dirichlet bc's by subtracting this from the rhs source to
      // project out?
      u_bdr_form_->Assemble();
      u_bdr_form_->ParallelAssemble(u_bdr_vec_);
      resp_vec_.Add(-coeff_.bd0 / dt, u_bdr_vec_);
    }

    // Orthogonalize rhs if no Dirichlet BCs on pressure
    sw_press_.Start();
    if (pres_dbcs_.empty()) {
      Orthogonalize(resp_vec_, pres_fes_);
    }

    for (auto& pres_dbc : pres_dbcs_) {
      p_gf_->ProjectBdrCoefficient(*pres_dbc.coeff, pres_dbc.attr);
    }

    // resp_vec_ is a DUAL vector: R^T is correct here (SetFromTrueDofs applies P and would be wrong)
    pres_fes_->GetRestrictionMatrix()->MultTranspose(resp_vec_, *resp_gf_);

    Vector X1, B1;
    L_iorho_form_->FormLinearSystem(pres_ess_tdof_, *p_gf_, *resp_gf_, L_iorho_op_, X1, B1, 1);
    // L_iorho_form_->FormRectangularLinearSystem(pres_ess_tdof_, empty, *p_gf_, *resp_gf_, L_iorho_op_, X1, B1, 1);
    const double t_p0 = MPI_Wtime();
    L_iorho_inv_->Mult(B1, X1);
    stats_.t_poisson += MPI_Wtime() - t_p0;
    stats_.n_p += L_iorho_inv_->GetNumIterations();
    stats_.c_p++;
    stats_.max_it_p = std::max(stats_.max_it_p, L_iorho_inv_->GetNumIterations());
    if (!L_iorho_inv_->GetConverged()) {
      if (rank0_) std::cout << "ERROR: Poisson solve did not converge." << std::endl;
      exit(1);
    }
    sw_press_.Stop();

    // iter_spsolve = SpInv->GetNumIterations();
    // res_spsolve = SpInv->GetFinalNorm();
    L_iorho_form_->RecoverFEMSolution(X1, *resp_gf_, *p_gf_);

    // If the boundary conditions on the pressure are pure Neumann remove the
    // nullspace by removing the mean of the pressure solution. This is also
    // ensured by the OrthoSolver wrapper for the preconditioner which removes
    // the nullspace after every application.
    if (pres_dbcs_.empty()) {
      meanZero(*p_gf_);
    }
    p_gf_->GetTrueDofs(p_vec_);
  }  // end velocity-correction (Tomboulides) pressure Poisson

  //------------------------------------------------------------------------
  // Step 4: Helmholtz solve for the velocity
  //------------------------------------------------------------------------
  resu_vec_ = 0.0;

  // Variable viscosity term
  S_mom_form_->Assemble();
  S_mom_form_->ParallelAssemble(resu_vec_);

  // -grad(p).  p MUST be the Poisson solution itself: the projection only
  // gives div(u) = Q for that p.  Interpolating p to a lower order and back
  // (the old "filter") destroys this, worst where grad p is steep (inlets,
  // corners).  For a genuinely lower-order pressure, solve the Poisson
  // problem in pfes_ and use Gp_op_ instead.
  if (filter_pressure_ && !taylor_hood_ && porder_ < vorder_) {
    pFilter_gf_->ProjectGridFunction(*p_gf_);
    p_gf_->ProjectGridFunction(*pFilter_gf_);
  }
  p_gf_->GetTrueDofs(p_vec_);
  Gp_op_->AddMult(p_vec_, resu_vec_, -1.0);

  // Add grad(mu * Qt) term
  Qt_vec_ *= mu_vec_;  // NB: pointwise multiply
  // disable Qt 3
  if (!disable_qt_) {
    G_op_->AddMult(Qt_vec_, resu_vec_, 1.0 / 3.0);
  }

  // rho * vstar / dt term
  Mv_rho_op_->AddMult(ustar_vec_, resu_vec_);

  // grad-div consistency term: + gamma (Q, div v) = gamma D^T Q.
  // Reload Q: Qt_vec_ was overwritten with mu*Q a few lines above.
  if (gamma_gd_ > 0.0 && !disable_qt_) {
    thermo_interface_->thermal_divergence->GetTrueDofs(tmpR0_);
    tmpR0_ *= gamma_gd_;
    D_op_->AddMultTranspose(tmpR0_, resu_vec_);
  }
  
  for (auto& vel_dbc : vel_dbcs_) {
    u_next_gf_->ProjectBdrCoefficient(*vel_dbc.coeff, vel_dbc.attr);
  }

  vfes_->GetRestrictionMatrix()->MultTranspose(resu_vec_, *resu_gf_);

  Vector X2, B2;
  Hv_form_->FormLinearSystem(vel_ess_tdof_, *u_next_gf_, *resu_gf_, Hv_op_, X2, B2, 1);
  const double t_h0 = MPI_Wtime();
  Hv_inv_->Mult(B2, X2);
  stats_.t_helm += MPI_Wtime() - t_h0;
  stats_.n_hv += Hv_inv_->GetNumIterations();
  stats_.c_hv++;
  stats_.max_it_hv = std::max(stats_.max_it_hv, Hv_inv_->GetNumIterations());
  if (!Hv_inv_->GetConverged()) {
    if (rank0_) std::cout << "ERROR: Helmholtz solve did not converge." << std::endl;
    exit(1);
  }
  // iter_hsolve = HInv->GetNumIterations();
  // res_hsolve = HInv->GetFinalNorm();
  Hv_form_->RecoverFEMSolution(X2, *resu_gf_, *u_next_gf_);
  u_next_gf_->GetTrueDofs(u_next_vec_);

  //------------------------------------------------------------------------
  // Step 5 (pressure correction only): projection
  //
  //   (bd0/dt) M_rho (u - u*) = B0^T phi,         B u = M_qp Q
  //   =>  A phi = (bd0/dt) (M_qp Q - B u*),        A = B0 M_rho^{-1} B0^T
  //       u    = u* + (dt/bd0) M_rho^{-1} B0^T phi
  //       p    = p^n + phi  [- mu (div u* - Q)]   (rotational form)
  //
  // M_rho is lumped.  B0^T has zero rows at Dirichlet-velocity dofs, so the
  // inlet/wall values u_D are left exactly as imposed by the Helmholtz solve.
  // projection = discrete : A as above, so B u^{n+1} = M_qp Q to solver tol.
  // projection = laplacian: A replaced by the variable-density Laplacian
  //                         (approximate projection, any element pair).
  //------------------------------------------------------------------------
  if (pressure_correction_) {
    sw_press_.Start();
    const double bd0idt = coeff_.bd0 / dt;

    // HRZ-lumped rho-weighted velocity mass (positive for every element type)
    {
      Array<int> no_ess;
      Mv_rho_hrz_form_->Update();
      Mv_rho_hrz_form_->Assemble();
      OperatorHandle mhrz;
      Mv_rho_hrz_form_->FormSystemMatrix(no_ess, mhrz);
      Vector ones(u_next_vec_.Size());
      ones = 1.0;
      mhrz->Mult(ones, mrho_lumped_vec_);
      double loc_min = (mrho_lumped_vec_.Size() > 0) ? mrho_lumped_vec_.Min() : 1.0;
      double glob_min = 0.0;
      MPI_Allreduce(&loc_min, &glob_min, 1, MPI_DOUBLE, MPI_MIN, vfes_->GetComm());
      if (glob_min <= 0.0) {
        if (rank0_) {
          std::cout << "ERROR: pressure-correction: non-positive lumped velocity mass (min = " << glob_min
                    << "). HRZ lumping is positive for rho > 0, so check the density field and for"
                    << " inverted elements." << std::endl;
        }
        exit(1);
      }
    }

    // rhs = (bd0/dt) (M_qp Q - B u*)
    Dp_op_->Mult(u_next_vec_, resp_vec_);
    resp_vec_.Neg();
    if (!disable_qt_) {
      thermo_interface_->thermal_divergence->GetTrueDofs(tmpR0_);
      Mqp_op_->AddMult(tmpR0_, resp_vec_, 1.0);
    }
    resp_vec_ *= bd0idt;

    // Dirichlet data for the increment: phi_D = p_D^{n+1} - p^n (zero elsewhere)
    *phi_gf_ = *p_gf_;
    for (auto& pres_dbc : pres_dbcs_) {
      phi_gf_->ProjectBdrCoefficient(*pres_dbc.coeff, pres_dbc.attr);
    }
    *phi_gf_ -= *p_gf_;
    phi_gf_->GetTrueDofs(phi_vec_);

    if (pc_discrete_) {
      // A = B0 diag(1/m_rho) B0^T, rebuilt each step (rho changes)
      delete pc_Ae_;
      delete pc_A_;
      {
        HypreParMatrix* Bt = pc_B0_->Transpose();
        Vector minv(mrho_lumped_vec_.Size());
        const double* d_m = mrho_lumped_vec_.HostRead();
        double* d_minv = minv.HostWrite();
        for (int i = 0; i < minv.Size(); i++) d_minv[i] = 1.0 / d_m[i];
        Bt->ScaleRows(minv);
        pc_A_ = ParMult(pc_B0_, Bt, true);
        delete Bt;
      }
      pc_Ae_ = pc_A_->EliminateRowsCols(pres_ess_tdof_);
      pc_A_->EliminateBC(*pc_Ae_, pres_ess_tdof_, phi_vec_, resp_vec_);

      if (pres_dbcs_.empty()) {
        Orthogonalize(resp_vec_, pres_fes_);  // requires \int Q = \oint u_D.n
      }

      // CG on A = B0 M_rho^{-1} B0^T, preconditioned by the (spectrally
      // equivalent) LOR/AMG of the variable-density Laplacian.  The solver is
      // recreated every step, as L_iorho_inv_ is: Step 1 deletes and rebuilds
      // the AMG/OrthoSolver, and IterativeSolver::SetOperator() forwards to the
      // previously set preconditioner, so a persistent solver would call into
      // the deleted object ("HypreSolvers do not support SetOperator!").
      delete pc_inv_;
      pc_inv_ = new CGSolver(pres_fes_->GetComm());
      pc_inv_->iterative_mode = false;
      pc_inv_->SetPrintLevel(pressure_solve_pl_);
      pc_inv_->SetRelTol(pressure_solve_rtol_);
      pc_inv_->SetAbsTol(pressure_solve_atol_);
      pc_inv_->SetMaxIter(pressure_solve_max_iter_);

      // SetOperator BEFORE SetPreconditioner: keeps the AMG built on the LOR
      // Laplacian instead of re-setting it up on A.
      pc_inv_->SetOperator(*pc_A_);
      if (pres_dbcs_.empty()) {
        pc_inv_->SetPreconditioner(*L_iorho_inv_ortho_pc_);
      } else {
        pc_inv_->SetPreconditioner(*L_iorho_inv_pc_);
      }
      pc_inv_->Mult(resp_vec_, phi_vec_);
      stats_.n_p += pc_inv_->GetNumIterations();
      stats_.c_p++;
      stats_.max_it_p = std::max(stats_.max_it_p, pc_inv_->GetNumIterations());
      if (!pc_inv_->GetConverged()) {
        if (rank0_) std::cout << "ERROR: pressure-correction projection solve did not converge." << std::endl;
        exit(1);
      }
    } else {
      if (pres_dbcs_.empty()) {
        Orthogonalize(resp_vec_, pres_fes_);
      }
      pres_fes_->GetRestrictionMatrix()->MultTranspose(resp_vec_, *resp_gf_);
      Vector X3, B3;
      L_iorho_form_->FormLinearSystem(pres_ess_tdof_, *phi_gf_, *resp_gf_, L_iorho_op_, X3, B3, 1);
      L_iorho_inv_->Mult(B3, X3);
      stats_.n_p += L_iorho_inv_->GetNumIterations();
      stats_.c_p++;
      stats_.max_it_p = std::max(stats_.max_it_p, L_iorho_inv_->GetNumIterations());
      if (!L_iorho_inv_->GetConverged()) {
        if (rank0_) std::cout << "ERROR: pressure-correction Laplacian solve did not converge." << std::endl;
        exit(1);
      }
      L_iorho_form_->RecoverFEMSolution(X3, *resp_gf_, *phi_gf_);
      phi_gf_->GetTrueDofs(phi_vec_);
    }

    // Pressure update (rotational term uses u*, still held in u_next_gf_)
    p_vec_ += phi_vec_;
    if (pc_rotational_) {
      pc_rot_form_->Assemble();
      pc_rot_form_->ParallelAssemble(tmpP_);
      double* d_r = tmpP_.HostReadWrite();
      const double* d_ml = Mp_lumped_vec_.HostRead();
      for (int i = 0; i < tmpP_.Size(); i++) d_r[i] /= d_ml[i];
      for (int i = 0; i < pres_ess_tdof_.Size(); i++) d_r[pres_ess_tdof_[i]] = 0.0;  // keep p = p_D
      p_vec_.Add(-1.0, tmpP_);
    }
    p_gf_->SetFromTrueDofs(p_vec_);
    if (pres_dbcs_.empty()) {
      meanZero(*p_gf_);
      p_gf_->GetTrueDofs(p_vec_);
    }

    // Velocity correction: u = u* + (dt/bd0) M_rho^{-1} B0^T phi
    pc_B0_->MultTranspose(phi_vec_, tmpR1_);
    {
      double* d_c = tmpR1_.HostReadWrite();
      const double* d_m = mrho_lumped_vec_.HostRead();
      for (int i = 0; i < tmpR1_.Size(); i++) d_c[i] /= d_m[i];
    }
    u_next_vec_.Add(1.0 / bd0idt, tmpR1_);
    u_next_gf_->SetFromTrueDofs(u_next_vec_);

    sw_press_.Stop();
  }

  // Rotate values in solution history
  um2_vec_ = um1_vec_;
  um1_vec_ = u_vec_;

  // Update the current solution and corresponding GridFunction
  u_next_gf_->GetTrueDofs(u_next_vec_);
  u_vec_ = u_next_vec_;
  u_curr_gf_->SetFromTrueDofs(u_vec_);

  // update gradients for turbulence model
  const double t_g0 = MPI_Wtime();
  evaluateVelocityGradient();
  stats_.t_grad += MPI_Wtime() - t_g0;

  if (axisym_) {
    u_next_gf_->HostRead();
    {
      // Copy radial components of u_next_gf_.  Same comments here
      // about pp_div_rad_comp_gf_ above.
      auto d_u_next_rad = u_next_rad_comp_gf_->Write();
      auto d_u_next = u_next_gf_->Read();
      MFEM_FORALL(i, u_next_rad_comp_gf_->Size(), { d_u_next_rad[i] = d_u_next[i]; });
    }
    u_next_rad_comp_gf_->HostRead();

    // Update the Helmholtz operator and inverse
    Hv_bdfcoeff_.constant = coeff_.bd0 / dt;
    Hs_form_->Update();
    Hs_form_->Assemble();
    Hs_form_->FormSystemMatrix(swirl_ess_tdof_, Hs_op_);
    Hs_inv_->SetOperator(*Hs_op_);

    // Update scalar, density weighted mass matrix
    Ms_rho_form_->Update();
    Ms_rho_form_->Assemble();
    Ms_rho_form_->FormSystemMatrix(empty, Ms_rho_op_);

    // Update convection operator
    As_form_->Update();
    As_form_->Assemble();
    As_form_->FormSystemMatrix(empty, As_op_);

    rho_ur_ut_form_->Update();
    rho_ur_ut_form_->Assemble();

    swirl_var_viscosity_form_->Update();
    swirl_var_viscosity_form_->Assemble();

    // Form variable viscosity contribution (d(mu)/dr * utheta)
    swirl_var_viscosity_form_->ParallelAssemble(Faxi_poisson_vec_);

    // Form convection contribution, starting with -rho*ur*utheta
    rho_ur_ut_form_->ParallelAssemble(sresp_vec_);
    sresp_vec_ += Faxi_poisson_vec_;

    // res -> -d(mu)/dr * utheta - rho*ur*utheta
    sresp_vec_.Neg();

    // Convection contribution to the rhs (NB: utheta_next_vec_ contains extrapolated utheta at this point)
    As_op_->AddMult(utheta_next_vec_, sresp_vec_);

    // Unsteady contribution to RHS (overwrites extrapolated utheta b/c no longer necessary)
    {
      const double bd1idt = -coeff_.bd1 / dt;
      const double bd2idt = -coeff_.bd2 / dt;
      const double bd3idt = -coeff_.bd3 / dt;
      const auto d_u = utheta_vec_.Read();
      const auto d_um1 = utheta_m1_vec_.Read();
      const auto d_um2 = utheta_m2_vec_.Read();
      auto d_ut_next = utheta_next_vec_.Write();
      MFEM_FORALL(i, utheta_next_vec_.Size(),
                  { d_ut_next[i] = bd1idt * d_u[i] + bd2idt * d_um1[i] + bd3idt * d_um2[i]; });
    }

    Ms_rho_op_->AddMult(utheta_next_vec_, sresp_vec_);

    // Apply swirl Dirichlet BC
    for (auto& swirl_dbc : swirl_dbcs_) {
      utheta_next_gf_->ProjectBdrCoefficient(*swirl_dbc.coeff, swirl_dbc.attr);
    }

    sfes_->GetRestrictionMatrix()->MultTranspose(sresp_vec_, *sresp_gf_);

    Vector Xs, Bs;
    Hs_form_->FormLinearSystem(swirl_ess_tdof_, *utheta_next_gf_, *sresp_gf_, Hs_op_, Xs, Bs, 1);

    Hs_inv_->Mult(Bs, Xs);
    if (!Hs_inv_->GetConverged()) {
      if (rank0_) std::cout << "ERROR: Helmholtz solve did not converge." << std::endl;
      exit(1);
    }
    Hs_form_->RecoverFEMSolution(Xs, *sresp_gf_, *utheta_next_gf_);
    utheta_next_gf_->GetTrueDofs(utheta_next_vec_);

    // Rotate values in solution history
    utheta_m2_vec_ = utheta_m1_vec_;
    utheta_m1_vec_ = utheta_vec_;

    // Update the current solution and corresponding GridFunction
    utheta_next_gf_->GetTrueDofs(utheta_next_vec_);
    utheta_vec_ = utheta_next_vec_;
    utheta_gf_->SetFromTrueDofs(utheta_vec_);
  }
  
  // for taylor-hood compatability with to,boulides
  pBig_gf_->ProjectGridFunction(*p_gf_);

  stats_.t_total += MPI_Wtime() - t_step0;
  stats_.nsteps++;
}

/// Resident set size of this process in MB (Linux only; -1 elsewhere)
static double currentRssMB() {
  std::ifstream f("/proc/self/statm");
  long total_pages = 0, rss_pages = 0;
  if (!(f >> total_pages >> rss_pages)) return -1.0;
  return rss_pages * (sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0));
}

void Tomboulides::reportStepStats() {
  const MPI_Comm comm = vfes_->GetComm();
  const int n = std::max(stats_.nsteps, 1);

  // max over ranks of timings, rss; local max of divergence residual
  double tl[5] = {stats_.t_rebuild / n, stats_.t_poisson / n, stats_.t_helm / n, stats_.t_grad / n,
                  stats_.t_total / n};
  double tmax[5];
  MPI_Reduce(tl, tmax, 5, MPI_DOUBLE, MPI_MAX, 0, comm);

  double rss_loc = currentRssMB(), rss_max = 0.0;
  MPI_Reduce(&rss_loc, &rss_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

  // Weak divergence residual (div u - Q) from the last evaluateVelocityGradient()
  double div_loc = 0.0;
  {
    const double* d = divp_vec_.HostRead();
    for (int i = 0; i < divp_vec_.Size(); i++) div_loc = std::max(div_loc, std::abs(d[i]));
  }
  double div_max = 0.0;
  MPI_Reduce(&div_loc, &div_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

  // Per-rank spread: which rank/host is slowest and fastest (flow time per step), and which holds the most memory.
  // All ranks participate (collectives); only rank 0 prints.
  {
    int myrank = 0, nprocs = 1;
    MPI_Comm_rank(comm, &myrank);
    MPI_Comm_size(comm, &nprocs);

    struct ValRank {
      double v;
      int r;
    };
    ValRank t_in = {tl[4], myrank}, t_max, t_min, m_in = {rss_loc, myrank}, m_max;
    MPI_Allreduce(&t_in, &t_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm);
    MPI_Allreduce(&t_in, &t_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);
    MPI_Allreduce(&m_in, &m_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm);
    double t_sum = 0.0;
    MPI_Allreduce(&tl[4], &t_sum, 1, MPI_DOUBLE, MPI_SUM, comm);

    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int hlen = 0;
    MPI_Get_processor_name(host, &hlen);
    char host_slow[MPI_MAX_PROCESSOR_NAME], host_fast[MPI_MAX_PROCESSOR_NAME], host_mem[MPI_MAX_PROCESSOR_NAME];
    std::copy(host, host + MPI_MAX_PROCESSOR_NAME, host_slow);
    std::copy(host, host + MPI_MAX_PROCESSOR_NAME, host_fast);
    std::copy(host, host + MPI_MAX_PROCESSOR_NAME, host_mem);
    MPI_Bcast(host_slow, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, t_max.r, comm);
    MPI_Bcast(host_fast, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, t_min.r, comm);
    MPI_Bcast(host_mem, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, m_max.r, comm);

    // component breakdown on the slowest rank: rebuild, poisson, helm, grad
    double slow_parts[4] = {tl[0], tl[1], tl[2], tl[3]};
    MPI_Bcast(slow_parts, 4, MPI_DOUBLE, t_max.r, comm);

    if (rank0_) {
      std::cout << "[rank-stats] flow s/step: min=" << std::scientific << std::setprecision(3) << t_min.v << " (rank "
                << t_min.r << " " << host_fast << ") mean=" << t_sum / nprocs << " max=" << t_max.v << " (rank "
                << t_max.r << " " << host_slow << ") imbalance(max/mean)=" << std::fixed << std::setprecision(2)
                << (t_sum > 0.0 ? t_max.v / (t_sum / nprocs) : 1.0) << " | slowest rank parts [s/step]: rebuild="
                << std::scientific << std::setprecision(3) << slow_parts[0] << " poisson=" << slow_parts[1]
                << " helm=" << slow_parts[2] << " grad=" << slow_parts[3] << " | max RSS=" << std::fixed
                << std::setprecision(1) << m_max.v << "MB (rank " << m_max.r << " " << host_mem << ")" << std::endl;
    }
  }

  if (rank0_) {
    auto avg = [](long s, long c) { return c > 0 ? static_cast<double>(s) / c : 0.0; };
    std::cout << "[flow-stats] steps=" << stats_.nsteps << std::scientific << std::setprecision(3)
              << " | avg its: Mv=" << avg(stats_.n_mv, stats_.c_mv) << " P=" << avg(stats_.n_p, stats_.c_p)
              << " Hv=" << avg(stats_.n_hv, stats_.c_hv) << " | max its: P=" << stats_.max_it_p
              << " Hv=" << stats_.max_it_hv << " | s/step: rebuild=" << tmax[0] << " poisson=" << tmax[1]
              << " helm=" << tmax[2] << " grad=" << tmax[3] << " flow=" << tmax[4] << " | max|divp|=" << div_max
              << " | RSS(MB, max rank)=" << std::fixed << std::setprecision(1) << rss_max << std::endl;
  }
  stats_ = StepStats_T();
}

double Tomboulides::computeL2Error() const {
  double err = -1.0;
  if (ic_string_ == "tgv2d") {
    std::cout << "Evaluating TGV2D error..." << std::endl;
    vfptr user_func = vel_ic(ic_string_);
    VectorFunctionCoefficient u_excoeff(nvel_, user_func);
    u_excoeff.SetTime(coeff_.time);
    err = u_curr_gf_->ComputeL2Error(u_excoeff);
  }
  return err;
}

void Tomboulides::meanZero(ParGridFunction& v) {
  // Make sure not to recompute the inner product linear form every
  // application.
  if (mass_lform_ == nullptr) {
    one_coeff_.constant = 1.0;
    mass_lform_ = new ParLinearForm(v.ParFESpace());
    auto* dlfi = new DomainLFIntegrator(one_coeff_);
    if (numerical_integ_) {
      const IntegrationRule& ir_ni = gll_rules.Get(sfes_->GetFE(0)->GetGeomType(), 2 * vorder_ + 1);
      dlfi->SetIntRule(&ir_ni);
    }
    mass_lform_->AddDomainIntegrator(dlfi);
    mass_lform_->Assemble();

    ParGridFunction one_gf(v.ParFESpace());
    one_gf.ProjectCoefficient(one_coeff_);

    volume_ = mass_lform_->operator()(one_gf);
  }

  double integ = mass_lform_->operator()(v);

  v -= integ / volume_;
}

void Tomboulides::updateTotalViscosity() {
  *mu_total_gf_ = (*thermo_interface_->viscosity);
  *mu_total_gf_ += (*turbModel_interface_->eddy_viscosity);
  *mu_total_gf_ *= (*sponge_interface_->visc_multiplier);
}

/// Add a Dirichlet boundary condition to the velocity field
void Tomboulides::addVelDirichletBC(const Vector& u, Array<int>& attr) {
  assert(u.Size() == dim_);
  vel_dbcs_.emplace_back(attr, new VectorConstantCoefficient(u));
  for (int i = 0; i < attr.Size(); ++i) {
    if (attr[i] == 1) {
      assert(!vel_ess_attr_[i]);  // if vel_ess_attr[i] already set, fail b/c duplicate
      vel_ess_attr_[i] = 1;
    }
  }
}

void Tomboulides::addVelDirichletBC(VectorCoefficient* coeff, Array<int>& attr) {
  vel_dbcs_.emplace_back(attr, coeff);
  for (int i = 0; i < attr.Size(); ++i) {
    if (attr[i] == 1) {
      assert(!vel_ess_attr_[i]);
      vel_ess_attr_[i] = 1;
    }
  }
}

void Tomboulides::addVelDirichletBC(void (*f)(const Vector&, double, Vector&), Array<int>& attr) {
  addVelDirichletBC(new VectorFunctionCoefficient(dim_, f), attr);
}

void Tomboulides::addVelDirichletBC(std::function<void(const Vector&, double, Vector&)> f, Array<int>& attr) {
  addVelDirichletBC(new VectorFunctionCoefficient(dim_, f), attr);
}

/// Add a Dirichlet boundary condition to the pressure field.
void Tomboulides::addPresDirichletBC(double p, Array<int>& attr) {
  pres_dbcs_.emplace_back(attr, new ConstantCoefficient(p));
  for (int i = 0; i < attr.Size(); ++i) {
    if (attr[i] == 1) {
      assert(!pres_ess_attr_[i]);  // if pres_ess_attr[i] already set, fail b/c duplicate
      pres_ess_attr_[i] = 1;
    }
  }
}

void Tomboulides::addSwirlDirichletBC(double ut, mfem::Array<int>& attr) {
  assert(axisym_);
  swirl_dbcs_.emplace_back(attr, new ConstantCoefficient(ut));
  for (int i = 0; i < attr.Size(); ++i) {
    if (attr[i] == 1) {
      assert(!swirl_ess_attr_[i]);  // if swirl_ess_attr[i] already set, fail b/c duplicate
      swirl_ess_attr_[i] = 1;
    }
  }
}

void Tomboulides::addSwirlDirichletBC(Coefficient* coeff, Array<int>& attr) {
  swirl_dbcs_.emplace_back(attr, coeff);
  for (int i = 0; i < attr.Size(); ++i) {
    if (attr[i] == 1) {
      assert(!swirl_ess_attr_[i]);
      swirl_ess_attr_[i] = 1;
    }
  }
}

void Tomboulides::addSwirlDirichletBC(double (*f)(const Vector&, double), Array<int>& attr) {
  addSwirlDirichletBC(new FunctionCoefficient(f), attr);
}

double Tomboulides::maxVelocityMagnitude() {
  double local_max_vel_magnitude = 0.0;
  double global_max_vel_magnitude = 0.0;

  u_curr_gf_->GetTrueDofs(u_vec_);

  int n_scalar_dof = u_vec_.Size() / dim_;

  const double* vel = u_vec_.HostRead();

  for (int i = 0; i < n_scalar_dof; i++) {
    const double ux = vel[i];
    const double uy = vel[n_scalar_dof + i];
    double uz = 0.0;
    if (dim_ == 3) {
      uz = vel[2 * n_scalar_dof + i];
    }
    const double vmag = sqrt(ux * ux + uy * uy + uz * uz);
    if (vmag > local_max_vel_magnitude) {
      local_max_vel_magnitude = vmag;
    }
  }

  MPI_Reduce(&local_max_vel_magnitude, &global_max_vel_magnitude, 1, MPI_DOUBLE, MPI_MAX, 0, sfes_->GetComm());

  return global_max_vel_magnitude;
}

void Tomboulides::setup() { evaluateVelocityGradient(); }

HypreParMatrix* Tomboulides::buildNavierSlipProjector() {
  // Weighted nodal normals:  n_k = sum_F \int_F phi_k^2 n dA,  w_k = sum_F \int_F phi_k^2 dA
  ParGridFunction nsum(vfes_), wsum(sfes_);
  nsum = 0.0;
  wsum = 0.0;
  Array<int> sdofs;
  Vector shape, nor(dim_);
  for (int be = 0; be < pmesh_->GetNBE(); be++) {
    if (!nslip_attr_[pmesh_->GetBdrAttribute(be) - 1]) continue;
    FaceElementTransformations* tr = pmesh_->GetBdrFaceTransformations(be);
    const FiniteElement* fe = sfes_->GetFE(tr->Elem1No);
    sfes_->GetElementDofs(tr->Elem1No, sdofs);
    shape.SetSize(fe->GetDof());
    const IntegrationRule& ir = IntRules.Get(tr->GetGeometryType(), 2 * fe->GetOrder() + 2);
    for (int q = 0; q < ir.GetNPoints(); q++) {
      const IntegrationPoint& ip = ir.IntPoint(q);
      tr->SetAllIntPoints(&ip);
      CalcOrtho(tr->Jacobian(), nor);  // outward, |nor| = face Jacobian
      fe->CalcShape(tr->GetElement1IntPoint(), shape);
      const double area = nor.Norml2();
      for (int a = 0; a < sdofs.Size(); a++) {
        const double c = ip.weight * shape(a) * shape(a);  // phi^2 weight: > 0 on every face node
        if (c == 0.0) continue;
        for (int i = 0; i < dim_; i++) nsum(vfes_->DofToVDof(sdofs[a], i)) += c * nor(i);
        wsum(sdofs[a]) += c * area;
      }
    }
  }
  Vector nT(vfes_->GetTrueVSize()), wT(sfes_->GetTrueVSize());
  nsum.ParallelAssemble(nT);  // sums contributions from all ranks sharing a node
  wsum.ParallelAssemble(wT);

  // Block-diagonal P on velocity true dofs (tdof = comp*ns + node, as elsewhere here)
  const int ns = sfes_->GetTrueVSize();
  SparseMatrix Pd(vfes_->GetTrueVSize());
  int nwall = 0, ncorner = 0;
  for (int k = 0; k < ns; k++) {
    const double wk = wT(k);
    if (std::abs(wk) < 1e-14) {
      for (int i = 0; i < dim_; i++) Pd.Add(k + i * ns, k + i * ns, 1.0);
      continue;
    }
    double mag = 0.0;
    for (int i = 0; i < dim_; i++) mag += nT(k + i * ns) * nT(k + i * ns);
    mag = std::sqrt(mag);
    if (mag < 0.95 * std::abs(wk)) {
      // node shared by differently oriented slip faces (corner/edge): the
      // correction is fully suppressed there (u.n = 0 on all adjacent faces)
      ncorner++;
      for (int i = 0; i < dim_; i++) Pd.Add(k + i * ns, k + i * ns, 0.0);
      continue;
    }
    nwall++;
    for (int i = 0; i < dim_; i++) {
      for (int j = 0; j < dim_; j++) {
        const double nij = nT(k + i * ns) * nT(k + j * ns) / (mag * mag);
        Pd.Add(k + i * ns, k + j * ns, (i == j ? 1.0 : 0.0) - nij);
      }
    }
  }
  Pd.Finalize();
  HypreParMatrix Ploc(vfes_->GetComm(), vfes_->GlobalTrueVSize(), vfes_->GetTrueDofOffsets(), &Pd);
  HypreParMatrix* P = new HypreParMatrix(Ploc);  // deep copy: Ploc references Pd's arrays

  int loc[2] = {nwall, ncorner}, glob[2];
  MPI_Allreduce(loc, glob, 2, MPI_INT, MPI_SUM, vfes_->GetComm());
  if (rank0_) {
    std::cout << "Tomboulides: navier-slip projector: " << glob[0] << " wall nodes, " << glob[1]
              << " multi-normal (corner) nodes" << std::endl;
  }
  return P;
}

void Tomboulides::evaluateVelocityGradient() {
  
  setScalarFromVector(u_next_vec_, 0, &tmpR0_);
  G_op_->Mult(tmpR0_, tmpR1_);
  Mv_inv_->Mult(tmpR1_, gradU_); stats_.n_mv += Mv_inv_->GetNumIterations(); stats_.c_mv++;
  gradU_gf_->SetFromTrueDofs(gradU_);
  
  setScalarFromVector(u_next_vec_, 1, &tmpR0_);
  G_op_->Mult(tmpR0_, tmpR1_);
  Mv_inv_->Mult(tmpR1_, gradV_); stats_.n_mv += Mv_inv_->GetNumIterations(); stats_.c_mv++;
  gradV_gf_->SetFromTrueDofs(gradV_);
  
  if (dim_ == 3) {
    setScalarFromVector(u_next_vec_, 2, &tmpR0_);
    G_op_->Mult(tmpR0_, tmpR1_);
    Mv_inv_->Mult(tmpR1_, gradW_); stats_.n_mv += Mv_inv_->GetNumIterations(); stats_.c_mv++;
    gradW_gf_->SetFromTrueDofs(gradW_);    
  }

  if (axisym_) {
    G_op_->Mult(utheta_next_vec_, tmpR1_);
    Mv_inv_->Mult(tmpR1_, gradS_); stats_.n_mv += Mv_inv_->GetNumIterations(); stats_.c_mv++;
    gradS_gf_->SetFromTrueDofs(gradS_);  // was never updated -> turb model saw zero
  }

  // Lagged, time-relaxed strain-rate magnitude |S| = sqrt(2 S:S) for navier-slip walls
  // (evaluated here from u^n, used when Hv is assembled at the next step)
  if (Smag_gf_ != nullptr) {
    const int n = sDofInt_;
    const double* g[3] = {gradU_.HostRead(), gradV_.HostRead(), (dim_ == 3) ? gradW_.HostRead() : nullptr};
    const double w = Smag_init_ ? slip_relax_ : 1.0;
    double* d_S = Smag_vec_.HostReadWrite();
    for (int k = 0; k < n; k++) {
      double SS = 0.0;
      for (int i = 0; i < dim_; i++) {
        for (int j = 0; j < dim_; j++) {
          const double sij = 0.5 * (g[i][k + j * n] + g[j][k + i * n]);  // g[i][k + j n] = du_i/dx_j
          SS += sij * sij;
        }
      }
      d_S[k] = (1.0 - w) * d_S[k] + w * std::sqrt(2.0 * SS);
    }
    Smag_init_ = true;
    Smag_gf_->SetFromTrueDofs(Smag_vec_);
  }

  // Divergence diagnostic for viz: the WEAK residual the projection controls,
  //    divu ~ M_L^{-1} [ (div u, psi) - (Q, psi) ],  psi in the PRESSURE space
  // (with Taylor-Hood the projection only enforces div u = Q against P_{k-1}).
  Dp_op_->Mult(u_next_vec_, divp_vec_);
  if (axisym_) {
    // Dp carries r: (r psi, du_r/dr + du_z/dz); add (psi, u_r) for (1/r) d(r u_r)/dr
    setScalarFromVector(u_next_vec_, 0, &tmpR0b_);
    u_next_rad_comp_gf_->SetFromTrueDofs(tmpR0b_);
    divu_axi_form_->Assemble();
    divu_axi_form_->ParallelAssemble(tmpP_);
    divp_vec_ += tmpP_;
  }
  if (thermo_interface_ != nullptr && thermo_interface_->thermal_divergence != nullptr) {
    thermo_interface_->thermal_divergence->GetTrueDofs(tmpR0b_);
    Mqp_op_->AddMult(tmpR0b_, divp_vec_, -1.0);
  }
  {
    double* d_divu = divp_vec_.HostReadWrite();
    const double* d_ml = Mp_lumped_vec_.HostRead();
    for (int ii = 0; ii < divp_vec_.Size(); ii++) d_divu[ii] /= d_ml[ii];
  }
  divp_gf_->SetFromTrueDofs(divp_vec_);
  divu_gf_->ProjectGridFunction(*divp_gf_);  // P_{k-1} -> P_k interpolation is exact
  
}

/*
void Tomboulides::updateSlipBC() {

  // face coord system
  double nMag;
  Vector vel(dim_);
  Vector uSlip(dim_);      
  Vector normal;
  Vector nTmp;
  Vector tangent;
  normal.SetSize(dim_);
  tangent.SetSize(dim_);
  normal = 0.0;
  tangent = 0.0;

  u_next_gf_->GetTrueDofs(u_vec_);
  const auto du = u_vec_.Read();
  auto ds = slip_.ReadWrite();  
  
  // do for all boundaries
  // for (int bel = 0; bel < vfes_->GetNBE(); bel++) {
  for (int bel = 0; bel < sfes_->GetNFbyType(mfem::FaceType::Boundary); bel++) {
    
    int iFace = sfes_->GetMesh()->GetBdrElementFaceIndex(bel);
    int iEdge = sfes_->GetMesh()->GetBdrElementEdgeIndex(bel);    

    // const int bdr_attr = mesh->GetBdrAttribute(iFace);
    // if (bdr_attr_marker[bdr_attr-1] == 0) { continue; }
    
    // 1. Get the face transformation
    ElementTransformation* TrFace = pmesh_->GetFaceTransformation(iFace);
    //  doesnt exist... ElementTransformation* TrEdge = pmesh_->GetEdgeTransformation(iEdge);    

    // 2. Set integration point at the center of the face geometry
    TrFace->SetIntPoint(&mfem::Geometries.GetCenter(pmesh_->GetFaceBaseGeometry(iFace)));
    // TrEdge->SetIntPoint(&mfem::Geometries.GetCenter(pmesh_->GetEdgeBaseGeometry(iEdge)));    

    // 3. Compute orthogonal/normal vector (scaled by face area)
    CalcOrtho(TrFace->Jacobian(), normal);
    // CalcOrtho(TrEdge->Jacobian(), normal);    
    nMag = 0.0;
    for (int ii = 0; ii < dim_; ii++) nMag += normal[ii] * normal[ii];
    normal /= sqrt(nMag);
	  
    // tangent
    tangent[0] = normal[1];
    tangent[1] = -normal[0];

    // coord transformation matrix
    DenseMatrix M(dim_, dim_);
    for (int d = 0; d < dim_; d++) {
      M(0, d) = normal[d];
      M(1, d) = tangent[d];
    }

    // dofs of element
    Array<int> dofs;
    // sfes_->GetFaceDofs(iFace, dofs);
    sfes_->GetEdgeDofs(iEdge, dofs);
    int nDofs = dofs.Size();

    // testing
    // Call the function on your mfem::Mesh object
    int elem_id, face_info;    
    pmesh_->GetBdrElementAdjacentElement(bel, elem_id, face_info);
    Array<int> edofs;
    sfes_->GetElementDofs(elem_id,edofs);
    int neDofs = edofs.Size();
    
    
    for (int iDof = 0; iDof < nDofs; iDof++) {
    // for (int iDof = 0; iDof < neDofs; iDof++) {      

      // global dof index
      int igDof = dofs[iDof];
      // int igDof = edofs[iDof];      
      
      // slip determination
      for (int ic = 0; ic < dim_; ic++) vel[ic] = du[igDof + ic*sDofInt_];
      // if (normal[0] != 0.0) {
      //   std::cout << "PRE " << iDof << ") " << vel[0] << " " << vel[1] << endl;	
      //   std::cout << "normal: " << normal[0] << " " << normal[1] << endl;
      //   std::cout << "tangent: " << tangent[0] << " " << tangent[1] << endl;		
      // }

      // transform local velocity to slip-plane-normal coords
      uSlip = 0.0;
      for (int ii = 0; ii < dim_; ii++) {
        for (int jj = 0; jj < dim_; jj++) {
          uSlip[ii] = uSlip[ii] + M(ii,jj) * vel[jj];
        }
      }

      // zero the wall-normal part (normal is 0-dir)
      uSlip[0] = 0.0;

      // transform back to global
      vel = 0.0;
      for (int ii = 0; ii < dim_; ii++) {
        for (int jj = 0; jj < dim_; jj++) {
          vel[ii] = vel[ii] + M(jj,ii) * uSlip[jj];
        }
      }
      // if (normal[0] != 0.0) {
      //   std::cout << "POST " << iDof << ") " << vel[0] << " " << vel[1] << endl;
      // }      

      // testing
      vel[1] = 0.0;
      vel[0] = 34.6;        
      
      // assign to vector      
      for (int ic = 0; ic < dim_; ic++) ds[igDof + ic*sDofInt_] = vel[ic];
      
    } // face dof loop
  }  // bel loop

  // testing...
  // vel[1] = 0.0;
  // vel[0] = 34.6;        
  // for (int d = 0; d < dim_; d++) {
  //   for (int ii = 0; ii < sDofInt_; ii++) {
  //     ds[ii + d*sDofInt_] = vel[d];      
  //   }
  // }  
  
  slip_gf_->SetFromTrueDofs(slip_);  
}
*/

/*  should be okay?
void Tomboulides::updateSlipBC() {

  // face coord system
  Vector vel(dim_);
  Vector uSlip(dim_);      
  Vector normal(dim_);
  Vector tangent(dim_);
  normal = 0.0;
  tangent = 0.0;

  u_next_gf_->GetTrueDofs(u_vec_);
  const auto du = u_vec_.Read();
  auto ds = slip_.ReadWrite();  

  // element-average velocity field
  u_next_gf_->GetElementAverages(u_avg_gf_);   

  // loop over all boundary elements
  for (int bel = 0; bel < pmesh_.GetNBE(); bel++) {

    // would need to make no_pen_bdr no_pen_bdr_, but can just do this for all boundaries
    // if (no_pen_bdr[pmesh_.GetBdrAttribute(bel) - 1] == 0) continue;

    ElementTransformation *Tr = pmesh_.GetBdrElementTransformation(bel);
    const FiniteElement *feBE = vfes_.GetBE(bel); // just GetBE()?
    int ndof = feBE->GetDof(); // need Size?
    vfes_.GetBdrElementVDofs(bel, vdofs); // could be GetBdrElementDofs?

    // Loop over the nodes of the boundary element
    for (int inode = 0; inode < ndof; inode++) {

      int iDof = vdofs(inode);
      IntegrationPoint ip = feBE->GetNodes().IntPoint(iDof); // why is this needed?
      Tr->SetSelection(iDof);

      // Get the physical unit normal vector at this boundary node
      CalcOrtho(Tr->Jacobian(), normal);
      normal /= normal.Norml2();

      // tangent
      tangent[0] = normal[1];
      tangent[1] = -normal[0];

      // coord transformation matrix
      DenseMatrix M(dim_, dim_);
      for (int d = 0; d < dim_; d++) {
        M(0, d) = normal[d];
        M(1, d) = tangent[d];
      }

      // transform local velocity to slip-plane-normal coords
      uSlip = 0.0;
      for (int ii = 0; ii < dim_; ii++) {
        for (int jj = 0; jj < dim_; jj++) {
          uSlip[ii] = uSlip[ii] + M(ii,jj) * du[iDof + jj*sDofInt_];
        }
      }

      // zero the wall-normal part (normal is 0-dir)
      uSlip[0] = 0.0;

      // transform back to global
      vel = 0.0;
      for (int ii = 0; ii < dim_; ii++) {
        for (int jj = 0; jj < dim_; jj++) {
          vel[ii] = vel[ii] + M(jj,ii) * uSlip[jj];
        }
      }
      
      // assign to vector      
      for (int ic = 0; ic < dim_; ic++) {
	ds[iDof + ic*sDofInt_] = vel[ic];
      }
    
    }
  }
  
  slip_gf_->SetFromTrueDofs(slip_);  
}
*/
