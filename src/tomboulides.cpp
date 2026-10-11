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
  }
}

Tomboulides::~Tomboulides() {
  // miscellaneous
  delete mass_lform_;

  // objects allocated by initializeOperators
  delete swirl_var_viscosity_form_;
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
  delete p_gf_;
  delete pFilter_gf_;  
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

  // without using L2-space, the porder field is just k-1 for filtering
  int porder_set;
  porder_set = porder_;
  // if (vorder_ > 1) {
  //  porder_set = vorder_ - 1;    
  // }
  pfec_ = new H1_FECollection(porder_set);
  // pfec_ = new L2_FECollection(porder_,dim_);  
  pfes_ = new ParFiniteElementSpace(pmesh_, pfec_);
  pFilter_gf_ = new ParGridFunction(pfes_);
  
  p_gf_ = new ParGridFunction(sfes_);
  iorho_gf_ = new ParGridFunction(sfes_); // not sure is l2 or h1...
  resp_gf_ = new ParGridFunction(sfes_);  // not sure is l2 or h1, if it does need to be in p-space, must channge all places which use this as a container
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

  resp_vec_.SetSize(sfes_truevsize); // what space?
  p_vec_.SetSize(sfes_truevsize);
  pp_div_bdr_vec_.SetSize(sfes_truevsize);
  u_bdr_vec_.SetSize(sfes_truevsize);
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
        std::cout << patch << ") Inlet BC: " << uGlobal[0] << ", " << uGlobal[1] << ", " << uGlobal[2]
                  << " cnt: " << nCount << endl;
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
      swirl_field_ = new GridFunctionCoefficient(extData_interface_->Thdata);
      if (axisym_) {
        addSwirlDirichletBC(swirl_field_, inlet_attr);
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

  // Integration rules (only used if numerical_integ_ is true).  When
  // this is the case, the quadrature degree set such that the
  // Gauss-Lobatto quad pts correspond to the Gauss-Lobatto nodes.
  // For most terms this will result in an under-integration, but it
  // has the nice consequence that the mass matrix is diagonal.
  // const IntegrationRule& ir_ni_v = gll_rules.Get(vfes_->GetFE(0)->GetGeomType(), 2 * vorder_ - 1);
  // const IntegrationRule& ir_ni_s = gll_rules.Get(sfes_->GetFE(0)->GetGeomType(), 2 * vorder_ - 1);
  //const IntegrationRule& ir_ni_v = gll_rules.Get(vfes_->GetFE(0)->GetGeomType(), 2 * vorder_ + pmesh_->GetElementTransformation(0)->OrderW());
  //const IntegrationRule& ir_ni_s = gll_rules.Get(sfes_->GetFE(0)->GetGeomType(), 2 * vorder_ + pmesh_->GetElementTransformation(0)->OrderW());

  const IntegrationRule& ir_ni_v = gll_rules.Get(vfes_->GetFE(0)->GetGeomType(), 3 * vorder_);
  const IntegrationRule& ir_ni_s = gll_rules.Get(sfes_->GetFE(0)->GetGeomType(), 2 * vorder_ + 1);  
  
  // const IntegrationRule& ir_ni_p = gll_rules.Get(pfes_->GetFE(0)->GetGeomType(), 2 * porder_ - 1);

  // Empty array, use where we want operators without BCs
  Array<int> empty;

  // Get Dirichlet dofs
  vfes_->GetEssentialTrueDofs(vel_ess_attr_, vel_ess_tdof_);
  sfes_->GetEssentialTrueDofs(pres_ess_attr_, pres_ess_tdof_);
  if (axisym_) {
    sfes_->GetEssentialTrueDofs(swirl_ess_attr_, swirl_ess_tdof_);
  }

  // Create the operators

  // Variable coefficient Laplacian: \nabla \cdot ( (1/\rho) \nabla )
  L_iorho_form_ = new ParBilinearForm(sfes_);
  // L_iorho_form_ = new ParMixedBilinearForm(pfes_,sfes_); // (L2,H1)  
  auto* L_iorho_blfi = new DiffusionIntegrator(*iorho_coeff_);
  if (numerical_integ_) {
    L_iorho_blfi->SetIntRule(&ir_ni_s);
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

  
  // Gradient for pressure space to vel space
  /*
  Gp_form_ = new ParMixedBilinearForm(pfes_, vfes_);
  GradientIntegrator* gp_mblfi;
  if (axisym_) {
    gp_mblfi = new GradientIntegrator(radius_coeff);
  } else {
    gp_mblfi = new GradientIntegrator();
  }
  if (numerical_integ_) {
    gp_mblfi->SetIntRule(&ir_ni_p);
  }
  Gp_form_->AddDomainIntegrator(gp_mblfi);
  if (partial_assembly_) {
    Gp_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Gp_form_->Assemble();
  Gp_form_->FormRectangularSystemMatrix(empty, empty, Gp_op_);
  */
  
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
    ppd_bnlfi->SetIntRule(&ir_ni_s);
  }
  pp_div_bdr_form_->AddBoundaryIntegrator(ppd_bnlfi, vel_ess_attr_);

  u_bdr_form_ = new ParLinearForm(sfes_); // why is this in scalar space?
  for (auto& vel_dbc : vel_dbcs_) {
    BoundaryNormalLFIntegrator* ubdr_bnlfi;
    if (axisym_) {
      rad_vel_coeff_.push_back(new ScalarVectorProductCoefficient(radius_coeff, *vel_dbc.coeff));
      ubdr_bnlfi = new BoundaryNormalLFIntegrator(*rad_vel_coeff_[rad_vel_coeff_.size() - 1]);
    } else {
      ubdr_bnlfi = new BoundaryNormalLFIntegrator(*vel_dbc.coeff);
    }
    if (numerical_integ_) {
      ubdr_bnlfi->SetIntRule(&ir_ni_s);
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
  }

  // Ensure u_vec_ consistent with u_curr_gf_
  u_curr_gf_->GetTrueDofs(u_vec_);
  if (axisym_) {
    utheta_gf_->GetTrueDofs(utheta_vec_);
  }

  *u_next_gf_ = *u_curr_gf_;
  u_next_gf_->GetTrueDofs(u_next_vec_);

  evaluateVelocityGradient();
}

void Tomboulides::initializeIO(IODataOrganizer& io) const {
  io.registerIOFamily("Velocity", "/velocity", u_curr_gf_, true, true, vfec_);
  io.registerIOVar("/velocity", "x-comp", 0);
  if (dim_ >= 2) io.registerIOVar("/velocity", "y-comp", 1);
  if (dim_ == 3) io.registerIOVar("/velocity", "z-comp", 2);

  if (axisym_) {
    io.registerIOFamily("Velocity azimuthal", "/swirl", utheta_gf_, true, true, pfec_);
    io.registerIOVar("/swirl", "swirl", 0);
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
                        continuation, pfec_);
    io.registerIOVar("/meanPres", "<P>", 0, true);

    io.registerIOFamily("Time-averaged dissipation", "/meanEpsi", average.GetMeanField(std::string("dissipation")),
                        false, continuation, pfec_);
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
      // fluctuating velocity
      u_curr_gf_->GetTrueDofs(tmpR1_);
      average.GetMeanField("velocity")->GetTrueDofs(u_vec_);
      tmpR1_.Add(-1.0, u_vec_);

      // gradient of u'
      setScalarFromVector(tmpR1_, 0, &tmpR0_);
      G_op_->Mult(tmpR0_, gradU_);
      setScalarFromVector(tmpR1_, 1, &tmpR0_);
      G_op_->Mult(tmpR0_, gradV_);
      if (dim_ == 3) {
        setScalarFromVector(tmpR1_, 2, &tmpR0_);
        G_op_->Mult(tmpR0_, gradW_);
      }

      Mv_inv_->Mult(gradU_, tmpR1_);
      gradU_ = tmpR1_;
      Mv_inv_->Mult(gradV_, tmpR1_);
      gradV_ = tmpR1_;
      if (dim_ == 3) {
        Mv_inv_->Mult(gradW_, tmpR1_);
        gradW_ = tmpR1_;
      }

      gradU_gf_->SetFromTrueDofs(gradU_);
      gradV_gf_->SetFromTrueDofs(gradV_);
      if (dim_ == 3) gradW_gf_->SetFromTrueDofs(gradW_);

      // const double *dmu = (*thermo_interface_->viscosity).HostRead();
      const double* dmu = mu_total_gf_->HostRead();
      const double* drho = (*thermo_interface_->density).HostRead();
      const double* dGradU = gradU_gf_->HostRead();
      const double* dGradV = gradV_gf_->HostRead();
      const double* dGradW = gradW_gf_->HostRead();
      double* depsi = epsi_gf_->HostReadWrite();

      int Sdof = epsi_gf_->Size();
      for (int dof = 0; dof < Sdof; dof++) {
        depsi[dof] = 0.0;

        DenseMatrix gradUp;
        gradUp.SetSize(nvel_, dim_);
        for (int dir = 0; dir < dim_; dir++) {
          gradUp(0, dir) = dGradU[dof + dir * Sdof];
        }
        for (int dir = 0; dir < dim_; dir++) {
          gradUp(1, dir) = dGradV[dof + dir * Sdof];
        }
        if (dim_ == 3) {
          for (int dir = 0; dir < dim_; dir++) {
            gradUp(2, dir) = dGradW[dof + dir * Sdof];
          }
        }

        for (int i = 0; i < dim_; i++) {
          for (int j = 0; j < dim_; j++) {
            depsi[dof] += gradUp(i, j) * gradUp(i, j);
          }
        }
        depsi[dof] *= 2.0 * dmu[dof] / drho[dof];
      }

      // probably not necessary but just to be extra safe
      u_curr_gf_->GetTrueDofs(u_vec_);
      gradU_gf_->GetTrueDofs(gradU_);
      gradV_gf_->GetTrueDofs(gradV_);
      gradW_gf_->GetTrueDofs(gradW_);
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
  //------------------------------------------------------------------------

  // For convenience, get time and dt
  const double time = coeff_.time;
  const double dt = coeff_.dt;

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

  //------------------------------------------------------------------------
  // Step 2: Compute vstar / dt (as in eqn 2.3 from Tomboulides)
  // ------------------------------------------------------------------------

  // Evaluate the forcing at the end of the time step
  for (auto& force : forcing_terms_) {
    force.coeff->SetTime(time + dt);
  }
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

    Mv_stab_op_->Mult(gradU_, tmpR1_);
    D_op_->Mult(tmpR1_, tmpR0b_);
    setVectorFromScalar(tmpR0b_, 0, &swDiff_vec_);
    Mv_stab_op_->Mult(gradV_, tmpR1_);
    D_op_->Mult(tmpR1_, tmpR0b_);
    setVectorFromScalar(tmpR0b_, 1, &swDiff_vec_);
    if (dim_ == 3) {
      Mv_stab_op_->Mult(gradW_, tmpR1_);
      D_op_->Mult(tmpR1_, tmpR0b_);
      setVectorFromScalar(tmpR0b_, 2, &swDiff_vec_);
    }
    Mv_rho_inv_->Mult(swDiff_vec_, tmpR1_);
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

  // Orthogonalize rhs if no Dirichlet BCs on pressure
  sw_press_.Start();
  if (pres_dbcs_.empty()) {
    Orthogonalize(resp_vec_, sfes_);
  }

  for (auto& pres_dbc : pres_dbcs_) {
    p_gf_->ProjectBdrCoefficient(*pres_dbc.coeff, pres_dbc.attr);
  }

  // Isn't this the same as SetFromTrueDofs????
  sfes_->GetRestrictionMatrix()->MultTranspose(resp_vec_, *resp_gf_);

  Vector X1, B1;
  L_iorho_form_->FormLinearSystem(pres_ess_tdof_, *p_gf_, *resp_gf_, L_iorho_op_, X1, B1, 1);
  // L_iorho_form_->FormRectangularLinearSystem(pres_ess_tdof_, empty, *p_gf_, *resp_gf_, L_iorho_op_, X1, B1, 1);
  L_iorho_inv_->Mult(B1, X1);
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

  //------------------------------------------------------------------------
  // Step 4: Helmholtz solve for the velocity
  //------------------------------------------------------------------------
  resu_vec_ = 0.0;

  // Variable viscosity term
  S_mom_form_->Assemble();
  S_mom_form_->ParallelAssemble(resu_vec_);

  // -grad(p) -> changes spaces for this guy (use different guy really)
  pFilter_gf_->ProjectGridFunction(*p_gf_);
  p_gf_->ProjectGridFunction(*pFilter_gf_);
  p_gf_->GetTrueDofs(p_vec_);  
  G_op_->AddMult(p_vec_, resu_vec_, -1.0);
  // Gp_op_->AddMult(p_vec_, resu_vec_, -1.0);  

  // Add grad(mu * Qt) term
  Qt_vec_ *= mu_vec_;  // NB: pointwise multiply
  // disable Qt 3
  if (!disable_qt_) {
    G_op_->AddMult(Qt_vec_, resu_vec_, 1.0 / 3.0);
  }

  // rho * vstar / dt term
  Mv_rho_op_->AddMult(ustar_vec_, resu_vec_);

  for (auto& vel_dbc : vel_dbcs_) {
    u_next_gf_->ProjectBdrCoefficient(*vel_dbc.coeff, vel_dbc.attr);
  }

  vfes_->GetRestrictionMatrix()->MultTranspose(resu_vec_, *resu_gf_);

  Vector X2, B2;
  Hv_form_->FormLinearSystem(vel_ess_tdof_, *u_next_gf_, *resu_gf_, Hv_op_, X2, B2, 1);
  Hv_inv_->Mult(B2, X2);
  if (!Hv_inv_->GetConverged()) {
    if (rank0_) std::cout << "ERROR: Helmholtz solve did not converge." << std::endl;
    exit(1);
  }
  // iter_hsolve = HInv->GetNumIterations();
  // res_hsolve = HInv->GetFinalNorm();
  Hv_form_->RecoverFEMSolution(X2, *resu_gf_, *u_next_gf_);
  u_next_gf_->GetTrueDofs(u_next_vec_);

  // Rotate values in solution history
  um2_vec_ = um1_vec_;
  um1_vec_ = u_vec_;

  // Update the current solution and corresponding GridFunction
  u_next_gf_->GetTrueDofs(u_next_vec_);
  u_vec_ = u_next_vec_;
  u_curr_gf_->SetFromTrueDofs(u_vec_);

  // update gradients for turbulence model
  evaluateVelocityGradient();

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
    rho_ur_ut_form_->ParallelAssemble(resp_vec_);
    resp_vec_ += Faxi_poisson_vec_;

    // res -> -d(mu)/dr * utheta - rho*ur*utheta
    resp_vec_.Neg();

    // Convection contribution to the rhs (NB: utheta_next_vec_ contains extrapolated utheta at this point)
    As_op_->AddMult(utheta_next_vec_, resp_vec_);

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

    Ms_rho_op_->AddMult(utheta_next_vec_, resp_vec_);

    // Apply swirl Dirichlet BC
    for (auto& swirl_dbc : swirl_dbcs_) {
      utheta_next_gf_->ProjectBdrCoefficient(*swirl_dbc.coeff, swirl_dbc.attr);
    }

    sfes_->GetRestrictionMatrix()->MultTranspose(resp_vec_, *resp_gf_);

    Vector Xs, Bs;
    Hs_form_->FormLinearSystem(swirl_ess_tdof_, *utheta_next_gf_, *resp_gf_, Hs_op_, Xs, Bs, 1);

    Hs_inv_->Mult(Bs, Xs);
    if (!Hs_inv_->GetConverged()) {
      if (rank0_) std::cout << "ERROR: Helmholtz solve did not converge." << std::endl;
      exit(1);
    }
    Hs_form_->RecoverFEMSolution(Xs, *resp_gf_, *utheta_next_gf_);
    utheta_next_gf_->GetTrueDofs(utheta_next_vec_);

    // Rotate values in solution history
    utheta_m2_vec_ = utheta_m1_vec_;
    utheta_m1_vec_ = utheta_vec_;

    // Update the current solution and corresponding GridFunction
    utheta_next_gf_->GetTrueDofs(utheta_next_vec_);
    utheta_vec_ = utheta_next_vec_;
    utheta_gf_->SetFromTrueDofs(utheta_vec_);
  }
  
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
      const IntegrationRule& ir_ni = gll_rules.Get(vfes_->GetFE(0)->GetGeomType(), 2 * vorder_ - 1);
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

void Tomboulides::evaluateVelocityGradient() {
  
  setScalarFromVector(u_next_vec_, 0, &tmpR0_);
  G_op_->Mult(tmpR0_, tmpR1_);
  Mv_inv_->Mult(tmpR1_, gradU_);
  gradU_gf_->SetFromTrueDofs(gradU_);
  
  setScalarFromVector(u_next_vec_, 1, &tmpR0_);
  G_op_->Mult(tmpR0_, tmpR1_);
  Mv_inv_->Mult(tmpR1_, gradV_);
  gradV_gf_->SetFromTrueDofs(gradV_);
  
  if (dim_ == 3) {
    setScalarFromVector(u_next_vec_, 2, &tmpR0_);
    G_op_->Mult(tmpR0_, tmpR1_);
    Mv_inv_->Mult(tmpR1_, gradW_);
    gradW_gf_->SetFromTrueDofs(gradW_);    
  }

  if (axisym_) {
    G_op_->Mult(utheta_next_vec_, tmpR1_);
    Mv_inv_->Mult(tmpR1_, gradS_);
  }

  // divergence for viz (update for axisym)
  {
    const double* dGradU = gradU_.HostRead();
    const double* dGradV = gradV_.HostRead();    
    double* d_divu = tmpR0_.HostReadWrite();    
    for (int ii = 0; ii < sDofInt_; ii++) {
      d_divu[ii] = dGradU[ii] + dGradV[ii + sDofInt_];
    }
  }
  if (dim_ == 3) {
    const double* dGradW = gradW_.HostRead();
    double* d_divu = tmpR0_.HostReadWrite();    
    for (int ii = 0; ii < sDofInt_; ii++) {
      d_divu[ii] += dGradW[ii + 2*sDofInt_];
    }
  }  
  divu_gf_->SetFromTrueDofs(tmpR0_);
  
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
