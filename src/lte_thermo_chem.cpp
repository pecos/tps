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

#include "lte_thermo_chem.hpp"

#include <hdf5.h>

#include <fstream>
#include <iomanip>
#include <mfem/general/forall.hpp>

#include "loMach.hpp"
#include "loMach_options.hpp"
#include "logger.hpp"
#include "radiation.hpp"
#include "tps.hpp"
#include "utils.hpp"

using namespace mfem;
using namespace mfem::common;

static double radius(const Vector& pos) { return pos[0]; }
static FunctionCoefficient radius_coeff(radius);

static double sigmaTorchStartUp(const Vector& pos) {
  // const double x = pos[0];  // radial location
  const double x = std::sqrt(pos[0] * pos[0] + pos[2] * pos[2]);  // radial location
  const double y = pos[1];                                        // axial location

  // const double r0 = 0.005;
  // const double y0 = 0.135;
  // const double ysig = 0.015;

  /*
  const double sigma =
      2000. * std::exp(-0.5 * (x / r0) * (x / r0)) * std::exp(-0.5 * ((y - y0) / ysig) * ((y - y0) / ysig));
  */

  // additions for 3d, this should just use "SetConstantPlasmaConductivity" in equation_of_state.cpp
  const double z = pos[2];
  const double rCyl = 0.029;
  // const double rsig = 0.005;  // 5mm
  const double rsig = 0.0075;
  const double ysig = 0.1;
  const double y0 = 0.15;  // step location

  double radius_here = std::sqrt(x * x + z * z);
  double rwgt, hwgt;
  double sigma;
  rwgt = std::exp(-0.5 * (radius_here / rsig) * (radius_here / rsig));
  hwgt = std::exp(-0.5 * ((y - y0) / ysig) * ((y - y0) / ysig));
  if (radius_here >= rCyl) rwgt = 0.0;
  sigma = 4000. * rwgt * hwgt;

  // if (sigma > 1.0) {
  //   std::cout << "sigma: " << sigma << " radius: " << radius_here << " y: " << y << endl;
  // }

  return sigma;
}

static double sigmaTorchStartUp2D(const Vector& pos) {
  const double x = std::sqrt(pos[0] * pos[0]);  // radial location
  const double y = pos[1];                      // axial location

  // additions for 3d, this should just use "SetConstantPlasmaConductivity" in equation_of_state.cpp
  const double rCyl = 0.029;
  const double rsig = 0.005;  // 5mm
  const double ysig = 0.01;
  const double y0 = 0.15;  // step location

  double radius_here = std::sqrt(x * x);
  double rwgt, hwgt;
  double sigma;
  rwgt = std::exp(-0.5 * (radius_here / rsig) * (radius_here / rsig));
  hwgt = std::exp(-0.5 * ((y - y0) / ysig) * ((y - y0) / ysig));
  if (radius_here >= rCyl) rwgt = 0.0;
  sigma = 4000. * rwgt * hwgt;

  return sigma;
}

/* old todd verion
static double sigmaTorchStartUp(const Vector& pos) {
  // const double x = pos[0];  // radial location
  const double x = std::sqrt(pos[0] * pos[0] + pos[2] * pos[2]);  // radial location
  const double y = pos[1];                                        // axial location

  // const double r0 = 0.005;
  const double r0 = 0.0067;
  const double y0 = 0.135;
  const double ysig = 0.015;

  const double sigma =
      4000. * std::exp(-0.5 * (x / r0) * (x / r0)) * std::exp(-0.5 * ((y - y0) / ysig) * ((y - y0) / ysig));

  return sigma;
}
*/

static FunctionCoefficient sigma_start_up(sigmaTorchStartUp);
static FunctionCoefficient sigma_start_up_2d(sigmaTorchStartUp2D);

LteThermoChem::LteThermoChem(mfem::ParMesh* pmesh, LoMachOptions* loMach_opts, temporalSchemeCoefficients& time_coeff,
                             ParGridFunction* gridScale, TPS::Tps* tps)
    : tpsP_(tps),
      pmesh_(pmesh),
      gll_rules_(0, Quadrature1D::GaussLobatto),
      time_coeff_(time_coeff),
      gridScale_gf_(gridScale) {
  rank0_ = (pmesh_->GetMyRank() == 0);
  order_ = loMach_opts->order;

  tps->getInput("loMach/axisymmetric", axisym_, false);

  dim_ = pmesh->Dimension();

  // Initialize thermo TableInput (data read below)
  std::vector<TableInput> thermo_tables(5);
  for (size_t i = 0; i < thermo_tables.size(); i++) {
    thermo_tables[i].order = 1;
    thermo_tables[i].xLogScale = false;
    thermo_tables[i].fLogScale = false;
  }

  std::string table_file;
  tps->getRequiredInput("loMach/ltethermo/table-file", table_file);

  tps->getInput("loMach/ltethermo/filter-restart", filter_restart_, false);

  // Read data from hdf5 file containing 6 columns: T, mu, kappa, sigma, Rgas, Cp
  DenseMatrix table_data;
  bool success;
  success = h5ReadBcastMultiColumnTable(table_file, std::string("T_mu_kap_sig_R_Cp"), pmesh_->GetComm(), table_data,
                                        thermo_tables);
  if (!success) exit(ERROR);

  mu_table_ = new LinearTable(thermo_tables[0]);
  kappa_table_ = new LinearTable(thermo_tables[1]);
  sigma_table_ = new LinearTable(thermo_tables[2]);
  Rgas_table_ = new LinearTable(thermo_tables[3]);
  Cp_table_ = new LinearTable(thermo_tables[4]);

  // Initialize NEC model
  std::string type;
  std::string basepath("plasma_models/radiation_model");

  tpsP_->getInput(basepath.c_str(), type, std::string("none"));
  std::string model_input_path(basepath + "/" + type);

  RadiationInput rad_model_input;
  if (type == "net_emission") {
    rad_model_input.model = NET_EMISSION;

    std::string coefficient_type;
    tpsP_->getRequiredInput((model_input_path + "/coefficient").c_str(), coefficient_type);
    if (coefficient_type == "tabulated") {
      rad_model_input.necModel = TABULATED_NEC;
      std::string table_input_path(model_input_path + "/tabulated");
      std::string filename;
      tpsP_->getRequiredInput((table_input_path + "/filename").c_str(), filename);

      std::vector<TableInput> rad_tables(1);
      for (size_t i = 0; i < rad_tables.size(); i++) {
        rad_tables[i].order = 1;
        rad_tables[i].xLogScale = false;
        rad_tables[i].fLogScale = false;
      }

      // Read data from hdf5 file containing 4 columns: T, energy, gas constant, speed of sound
      DenseMatrix rad_data;
      success = h5ReadBcastMultiColumnTable(filename, std::string("table"), pmesh_->GetComm(), rad_data, rad_tables);

      rad_model_input.necTableInput.order = 1;
      rad_model_input.necTableInput.xLogScale = false;
      rad_model_input.necTableInput.fLogScale = false;
      rad_model_input.necTableInput.Ndata = rad_tables[0].Ndata;
      rad_model_input.necTableInput.xdata = rad_tables[0].xdata;
      rad_model_input.necTableInput.fdata = rad_tables[0].fdata;

      radiation_ = new NetEmission(rad_model_input);
    } else {
      grvy_printf(GRVY_ERROR, "\nUnknown net emission coefficient type -> %s\n", coefficient_type.c_str());
      exit(ERROR);
    }
  } else if (type == "none") {
    radiation_ = nullptr;
  } else {
    grvy_printf(GRVY_ERROR, "\nUnknown radiation model -> %s\n", type.c_str());
    exit(ERROR);
  }

  tpsP_->getInput("loMach/ambientPressure", ambient_pressure_, 101325.0);
  thermo_pressure_ = ambient_pressure_;
  dtP_ = 0.0;

  tpsP_->getInput("initialConditions/temperature", T_ic_, 300.0);

  filter_temperature_ = loMach_opts->filterTemp;
  filter_alpha_ = loMach_opts->filterWeight;
  filter_cutoff_modes_ = loMach_opts->nFilter;

  tps->getInput("loMach/openSystem", domain_is_open_, false);

  tps->getInput("loMach/ltethermo/turb-Prandtl", Prt_, 0.9);
  invPrt_ = 1.0 / Prt_;

  tps->getInput("loMach/ltethermo/Prandtl", Pr_, 0.5);
  invPr_ = 1.0 / Pr_;

  tps->getInput("loMach/ltethermo/clip-temperature", Tclip_, false);
  tps->getInput("loMach/ltethermo/min-temperature", Tmin_, 0.0);
  tps->getInput("loMach/ltethermo/max-temperature", Tmax_, 100000.0);

  tps->getInput("loMach/ltethermo/linear-solver-rtol", rtol_, 1e-12);
  tps->getInput("loMach/ltethermo/linear-solver-max-iter", max_iter_, 4000);
  tps->getInput("loMach/ltethermo/linear-solver-verbosity", pl_solve_, 0);

  // use full stabilization for all but momentum
  tpsP_->getInput("loMach/ltethermo/streamwise-stabilization", sw_stab_, false);
  tpsP_->getInput("loMach/ltethermo/Reh_factor", Reh_factor_, 1.0);
  tpsP_->getInput("loMach/ltethermo/Reh_offset", Reh_offset_, 0.0);
  tpsP_->getInput("loMach/ltethermo/neumann-temp", neumann_temp_, false);

  // for under-resolved thermal boundary layers
  tpsP_->getInput("loMach/ltethermo/thermal-gradient-factor", CtDiff_, 1.0);
  tpsP_->getInput("loMach/ltethermo/thermal-gradient-stabilization", thermal_gradient_mult_, false);  

  tpsP_->getInput("loMach/tomboulides/msolve-atol", mass_inverse_atol_, default_atol_);
  tpsP_->getInput("loMach/tomboulides/msolve-maxIters", mass_inverse_max_iter_, default_max_iter_);

  tpsP_->getInput("loMach/torch-cold-start", torch_cold_start_, false);

  // Duplicating this logical here as w/o it, sigma will be updated with diffusivities
  tpsP_->getInput("cycle-avg-joule-coupled/fixed-conductivity", fixed_conductivity_, false);
  
  if (sw_stab_) {
    if (rank0_) std::cout << "Using SUPG in LTE thermo chem!" << std::endl;
  }

  tpsP_->getInput("loMach/ltethermo/filter-Q", qt_filter_, false);
  if (qt_filter_) {
    if (rank0_) std::cout << "Using Qt filter in LTE thermo chem!" << std::endl;
  }
}

LteThermoChem::~LteThermoChem() {
  // allocated in initializeOperators
  delete rad_radiation_sink_coeff_;
  delete rad_jh_coeff_;
  delete rad_un_next_coeff_;
  delete rad_thermal_diff_total_coeff_;
  delete rad_rho_Cp_over_dt_coeff_;
  delete rad_rho_Cp_u_coeff_;
  delete rad_rho_Cp_coeff_;
  delete rad_rho_coeff_;

  delete sfes_filter_;
  delete sfec_filter_;
  delete HtInv_;
  delete HtInvPC_;
  delete MsInv_;
  delete MsInvPC_;
  delete MrhoInv_;
  delete MrhoInvPC_;
  delete Ht_form_;
  delete M_rho_form_;
  delete M_rho_Cp_form_;
  delete Ms_form_;
  delete At_form_;
  delete rho_Cp_u_coeff_;
  delete un_next_coeff_;
  delete kap_gradT_coeff_;
  delete gradT_coeff_;
  delete mut_coeff_;
  delete mult_coeff_;
  delete thermal_diff_coeff_;
  delete thermal_diff_sum_coeff_;
  delete thermal_diff_total_coeff_;
  delete rho_Cp_over_dt_coeff_;
  delete rho_Cp_coeff_;
  delete rho_coeff_;

  delete umag_coeff_;
  delete gscale_coeff_;
  delete visc_coeff_;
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

  // allocated in initializeSelf
  delete sfes_;
  delete sfec_;
  delete vfes_;
  delete vfec_;
}

void LteThermoChem::initializeSelf() {
  if (rank0_) grvy_printf(ginfo, "Initializing LteThermoChem solver.\n");

  //-----------------------------------------------------
  // 1) Prepare the required finite element objects
  //-----------------------------------------------------
  sfec_ = new H1_FECollection(order_);
  sfes_ = new ParFiniteElementSpace(pmesh_, sfec_);

  vfec_ = new H1_FECollection(order_, dim_);
  vfes_ = new ParFiniteElementSpace(pmesh_, vfec_, dim_);

  sDofInt_ = sfes_->GetTrueVSize();

  // Check if fully periodic mesh
  if (!(pmesh_->bdr_attributes.Size() == 0)) {
    temp_ess_attr_.SetSize(pmesh_->bdr_attributes.Max());
    temp_ess_attr_ = 0;

    Qt_ess_attr_.SetSize(pmesh_->bdr_attributes.Max());
    Qt_ess_attr_ = 0;
  }
  if (rank0_) grvy_printf(ginfo, "LteThermoChem paces constructed...\n");

  int sfes_truevsize = sfes_->GetTrueVSize();
  int vfes_truevsize = vfes_->GetTrueVSize();  

  Qt_.SetSize(sfes_truevsize);
  Qt_ = 0.0;
  Qt_gf_.SetSpace(sfes_);
  Qt_gf_ = 0.0;

  delta_gf_.SetSpace(sfes_);
  // delta_gf_ = 0.0;
  //delta_gf_ = (gridScale_gf_->GetData());
  //gridScale_gf_->GetData(delta_gf_);
  delta_gf_ = *gridScale_gf_;
  thermal_stab_gf_.SetSpace(sfes_);
  thermal_stab_gf_ = 0.0;
  
  Tn_.SetSize(sfes_truevsize);
  Tn_next_.SetSize(sfes_truevsize);

  Tnm1_.SetSize(sfes_truevsize);
  Tnm2_.SetSize(sfes_truevsize);

  // temp convection terms
  NTn_.SetSize(sfes_truevsize);
  NTnm1_.SetSize(sfes_truevsize);
  NTnm2_.SetSize(sfes_truevsize);
  NTn_ = 0.0;
  NTnm1_ = 0.0;
  NTnm2_ = 0.0;

  Text_.SetSize(sfes_truevsize);
  Text_gf_.SetSpace(sfes_);

  resT_gf_.SetSpace(sfes_);
  resT_.SetSize(sfes_truevsize);
  resT_ = 0.0;

  Tn_next_gf_.SetSpace(sfes_);
  Tn_gf_.SetSpace(sfes_);
  Tnm1_gf_.SetSpace(sfes_);
  Tnm2_gf_.SetSpace(sfes_);

  rn_.SetSize(sfes_truevsize);
  rn_ = 1.0;

  rnm1_.SetSize(sfes_truevsize);
  rnm2_.SetSize(sfes_truevsize);
  rnm3_.SetSize(sfes_truevsize);

  rn_gf_.SetSpace(sfes_);
  rn_gf_ = 1.0;

  visc_.SetSize(sfes_truevsize);
  visc_ = 1.0e-12;

  kappa_.SetSize(sfes_truevsize);
  kappa_ = 1.0e-12;

  sigma_.SetSize(sfes_truevsize);
  sigma_ = 0.0;

  Rgas_.SetSize(sfes_truevsize);
  Rgas_ = 0.0;

  Cp_.SetSize(sfes_truevsize);
  Cp_ = 0.0;

  mu_gf_.SetSpace(sfes_);
  mu_gf_ = 0.0;

  kappa_gf_.SetSpace(sfes_);
  kappa_gf_ = 0.0;

  thermal_diff_total_gf_.SetSpace(sfes_);
  thermal_diff_total_gf_ = 0.0;

  sigma_gf_.SetSpace(sfes_);
  sigma_gf_ = 0.0;

  jh_gf_.SetSpace(sfes_);
  jh_gf_ = 0.0;

  radiation_sink_gf_.SetSpace(sfes_);
  radiation_sink_gf_ = 0.0;

  Rgas_gf_.SetSpace(sfes_);
  Rgas_gf_ = 0.0;

  Cp_gf_.SetSpace(sfes_);
  Cp_gf_ = 0.0;

  jh_.SetSize(sfes_truevsize);
  jh_ = 0.0;

  radiation_sink_.SetSize(sfes_truevsize);
  radiation_sink_ = 0.0;

  tmpR0_.SetSize(sfes_truevsize);
  tmpR0a_.SetSize(sfes_truevsize);  
  tmpR0b_.SetSize(sfes_truevsize);
  tmpR0_ = 0.0;
  tmpR0a_ = 0.0;  
  tmpR0b_ = 0.0;
  
  tmpR1_.SetSize(vfes_truevsize);
  tmpR1a_.SetSize(vfes_truevsize);
  tmpR1_ = 0.0;
  tmpR1a_ = 0.0;
  
  R0PM0_gf_.SetSpace(sfes_);

  if (rank0_) grvy_printf(ginfo, "LteThermoChem vectors and gf initialized...\n");

  // exports
  toFlow_interface_.density = &rn_gf_;
  toFlow_interface_.viscosity = &mu_gf_;
  toFlow_interface_.thermal_divergence = &Qt_gf_;
  toTurbModel_interface_.density = &rn_gf_;
  toTurbModel_interface_.viscosity = &mu_gf_;

  plasma_conductivity_gf_ = &sigma_gf_;
  joule_heating_gf_ = &jh_gf_;

  //-----------------------------------------------------
  // 2) Set the initial condition
  //-----------------------------------------------------

  // Notes:
  //
  // 1) If need arises, can provide spatially varying IC as follows:
  //
  // FunctionCoefficient t_ic_coef(temp_ic);
  // Tn_gf_.ProjectCoefficient(t_ic_coef);
  //
  // where temp_ic is a function that returns the IC temperature at a
  // point in space.
  //
  // 2) For restarts, this IC is overwritten by the restart field,
  // which is read later.

  ConstantCoefficient t_ic_coef;
  t_ic_coef.constant = T_ic_;
  Tn_gf_.ProjectCoefficient(t_ic_coef);

  Tn_gf_.GetTrueDofs(Tn_);
  Tn_next_ = Tn_;

  Tnm1_gf_.SetFromTrueDofs(Tn_);
  Tnm2_gf_.SetFromTrueDofs(Tn_);
  Tnm1_gf_.GetTrueDofs(Tnm1_);
  Tnm2_gf_.GetTrueDofs(Tnm2_);

  // Initialize the gas constant and Cp
  {
    const double* d_T = Tn_next_.Read();

    double* d_Rgas = Rgas_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_Rgas[i] = Rgas_table_->eval(d_T[i]); });

    double* d_Cp = Cp_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_Cp[i] = Cp_table_->eval(d_T[i]); });
  }
  Rgas_gf_.SetFromTrueDofs(Rgas_);
  Cp_gf_.SetFromTrueDofs(Cp_);

  // Initialize the transport properties
  {
    const double* d_T = Tn_.Read();

    double* d_visc = visc_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_visc[i] = mu_table_->eval(d_T[i]); });

    double* d_kap = kappa_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_kap[i] = kappa_table_->eval(d_T[i]); });
  }
  mu_gf_.SetFromTrueDofs(visc_);
  kappa_gf_.SetFromTrueDofs(kappa_);

  //-----------------------------------------------------
  // 3) Set the boundary conditions
  //-----------------------------------------------------
  int numWalls, numInlets, numOutlets;
  tpsP_->getInput("boundaryConditions/numWalls", numWalls, 0);
  tpsP_->getInput("boundaryConditions/numInlets", numInlets, 0);
  tpsP_->getInput("boundaryConditions/numOutlets", numOutlets, 0);

  // inlet bc
  {
    Array<int> attr_inlet(pmesh_->bdr_attributes.Max());
    attr_inlet = 0;
    for (int i = 1; i <= numInlets; i++) {
      int patch;
      std::string type;
      std::string basepath("boundaryConditions/inlet" + std::to_string(i));

      tpsP_->getRequiredInput((basepath + "/patch").c_str(), patch);
      tpsP_->getRequiredInput((basepath + "/type").c_str(), type);

      if (type == "uniform") {
        Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
        if (!neumann_temp_) {
          inlet_attr = 0;
          inlet_attr[patch - 1] = 1;
          double temperature_value;
          tpsP_->getRequiredInput((basepath + "/temperature").c_str(), temperature_value);
          if (rank0_) {
            std::cout << "Calorically Perfect: Setting uniform Dirichlet temperature on patch = " << patch << std::endl;
          }
          AddTempDirichletBC(temperature_value, inlet_attr);

        } else {
          if (rank0_) {
            std::cout << "Calorically Perfect: Setting zero Neumann temperature on patch = " << patch << std::endl;
          }
        }
        // AddTempDirichletBC(temperature_value, inlet_attr);

      } else if (type == "normal") {
        Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
        inlet_attr = 0;
        inlet_attr[patch - 1] = 1;
        double temperature_value;
        tpsP_->getRequiredInput((basepath + "/temperature").c_str(), temperature_value);
        if (rank0_) {
          std::cout << "Calorically Perfect: Setting uniform Dirichlet temperature on patch = " << patch << std::endl;
        }
        AddTempDirichletBC(temperature_value, inlet_attr);

      } else if (type == "interpolate") {
        temperature_bc_field_ = new GridFunctionCoefficient(extData_interface_->Tdata);
        if (!neumann_temp_) {
          Array<int> inlet_attr(pmesh_->bdr_attributes.Max());
          inlet_attr = 0;
          inlet_attr[patch - 1] = 1;
          if (rank0_) {
            // std::cout << "Tdata[0] = " << *extData_interface_->Tdata[0] << std::endl;
            std::cout << "Calorically Perfect: Setting interpolated Dirichlet temperature on patch = " << patch
                      << std::endl;
          }

          AddTempDirichletBC(temperature_bc_field_, inlet_attr);

          // // Force the IC to agree with the interpolated inlet BC
          // //
          // // NB: It is still possible for Tn_gf_ on a restart to
          // // disagree with this BC.  Specifically, since the restart
          // // field is read after this projection, if it does not satisfy
          // // this BC, there will be a discrepancy (which will be
          // // eliminated after the first step).
          //Tn_gf_.ProjectBdrCoefficient(*temperature_bc_field_, inlet_attr);
        } else {
          if (rank0_) {
            std::cout << "Calorically Perfect: Setting zero Neumann temperature on patch = " << patch << std::endl;
          }
        }

      } else {
        if (rank0_) {
          std::cout << "ERROR: Calorically Perfect inlet type = " << type << " not supported." << std::endl;
        }
        assert(false);
        exit(1);
      }
    }
  }
  if (rank0_) {
    std::cout << "inlet bc set..." << endl;
  }

  // outlet bc
  {
    // Assumed homogeneous Nuemann on T, so nothing to do
  }

  // Wall BCs
  {
    if (rank0_) std::cout << "There are " << pmesh_->bdr_attributes.Max() << " boundary attributes" << std::endl;
    Array<int> attr_wall(pmesh_->bdr_attributes.Max());
    attr_wall = 0;

    for (int i = 1; i <= numWalls; i++) {
      int patch;
      std::string type;
      std::string basepath("boundaryConditions/wall" + std::to_string(i));

      tpsP_->getRequiredInput((basepath + "/patch").c_str(), patch);
      tpsP_->getRequiredInput((basepath + "/type").c_str(), type);

      if (type == "viscous_isothermal") {
        if (rank0_) std::cout << "Adding patch = " << patch << " to isothermal wall list!" << std::endl;

        attr_wall = 0;
        attr_wall[patch - 1] = 1;

        double Twall;
        tpsP_->getRequiredInput((basepath + "/temperature").c_str(), Twall);

        ConstantCoefficient* Twall_coeff = new ConstantCoefficient();
        Twall_coeff->constant = Twall;

        AddTempDirichletBC(Twall_coeff, attr_wall);

        ConstantCoefficient* Qt_bc_coeff = new ConstantCoefficient();
        Qt_bc_coeff->constant = 0.0;
        AddQtDirichletBC(Qt_bc_coeff, attr_wall);
      }
    }
    if (rank0_) std::cout << "Temp wall bc completed: " << numWalls << endl;
  }

  sfes_->GetEssentialTrueDofs(temp_ess_attr_, temp_ess_tdof_);
  sfes_->GetEssentialTrueDofs(Qt_ess_attr_, Qt_ess_tdof_);
  if (rank0_) std::cout << "LteThermoChem Essential true dof step" << endl;
}

void LteThermoChem::initializeOperators() {
  const double dt_ = time_coeff_.dt;

  // TODO(trevilo): Put a flag for this!!!!
  // gdit todd.. sigma_gf_.ProjectCoefficient(sigma_start_up);

  if (torch_cold_start_) {
    if (rank0_) std::cout << " Cold start selected.  Specifying sigma field." << endl;
    if (dim_ == 3) {
      sigma_gf_.ProjectCoefficient(sigma_start_up);
    } else {
      sigma_gf_.ProjectCoefficient(sigma_start_up_2d);
    }
  }

  
  Array<int> empty;

  // GLL integration rule (Numerical Integration)
  // unsteady: p+p [+p] = 2p [3p]
  // convection: p+p+(p-1) [+p] = 3p-1 [4p-1]
  // diffusion: (p-1)+(p-1) [+p] = 2p-2 [3p-2]
  // const IntegrationRule &ir_i = gll_rules_.Get(sfes_->GetFE(0)->GetGeomType(), 2 * order_ + 1);
  // const IntegrationRule &ir_nli = gll_rules_.Get(sfes_->GetFE(0)->GetGeomType(), 4 * order_);
  // const IntegrationRule &ir_di = gll_rules_.Get(sfes_->GetFE(0)->GetGeomType(), 3 * order_ - 1);
  const IntegrationRule& ir_i = gll_rules_.Get(sfes_->GetFE(0)->GetGeomType(), 2 * order_ - 1);
  const IntegrationRule& ir_nli = gll_rules_.Get(sfes_->GetFE(0)->GetGeomType(), 2 * order_ + 1);
  const IntegrationRule& ir_di = gll_rules_.Get(sfes_->GetFE(0)->GetGeomType(), 2 * order_ + 1);
  if (rank0_) std::cout << "Integration rules set" << endl;

  // coefficients for operators
  rho_coeff_ = new GridFunctionCoefficient(&rn_gf_);
  Cp_coeff_ = new GridFunctionCoefficient(&Cp_gf_);
  rho_Cp_coeff_ = new ProductCoefficient(*rho_coeff_, *Cp_coeff_);

  bd0_over_dt.constant = 1.0 / dt_;
  rho_Cp_over_dt_coeff_ = new ProductCoefficient(bd0_over_dt, *rho_Cp_coeff_);

  thermal_diff_coeff_ = new GridFunctionCoefficient(&kappa_gf_);
  mut_coeff_ = new GridFunctionCoefficient(turbModel_interface_->eddy_viscosity);

  kapt_coeff_ = new ProductCoefficient(*Cp_coeff_, *mut_coeff_);
  thermal_diff_sum_coeff_ = new SumCoefficient(*kapt_coeff_, *thermal_diff_coeff_, invPrt_, invPr_);
  mult_coeff_ = new GridFunctionCoefficient(sponge_interface_->diff_multiplier);
  thermal_diff_total_coeff_ = new ProductCoefficient(*mult_coeff_, *thermal_diff_sum_coeff_);

  gradT_coeff_ = new GradientGridFunctionCoefficient(&Tn_next_gf_);
  kap_gradT_coeff_ = new ScalarVectorProductCoefficient(*thermal_diff_total_coeff_, *gradT_coeff_);

  un_next_coeff_ = new VectorGridFunctionCoefficient(flow_interface_->velocity);
  rhon_next_coeff_ = new GridFunctionCoefficient(&rn_gf_);

  rho_Cp_u_coeff_ = new ScalarVectorProductCoefficient(*rho_Cp_coeff_, *un_next_coeff_);

  jh_coeff_ = new GridFunctionCoefficient(&jh_gf_);
  radiation_sink_coeff_ = new GridFunctionCoefficient(&radiation_sink_gf_);

  if (axisym_) {
    assert(!numerical_integ_);
    // mult by r
    rad_rho_coeff_ = new ProductCoefficient(radius_coeff, *rho_coeff_);
    rad_rho_Cp_coeff_ = new ProductCoefficient(radius_coeff, *rho_Cp_coeff_);
    rad_rho_Cp_u_coeff_ = new ScalarVectorProductCoefficient(radius_coeff, *rho_Cp_u_coeff_);
    rad_rho_Cp_over_dt_coeff_ = new ProductCoefficient(radius_coeff, *rho_Cp_over_dt_coeff_);
    rad_thermal_diff_total_coeff_ = new ProductCoefficient(radius_coeff, *thermal_diff_total_coeff_);
    rad_un_next_coeff_ = new ScalarVectorProductCoefficient(radius_coeff, *un_next_coeff_);
    rad_jh_coeff_ = new ProductCoefficient(radius_coeff, *jh_coeff_);
    rad_radiation_sink_coeff_ = new ProductCoefficient(radius_coeff, *radiation_sink_coeff_);
    rad_kap_gradT_coeff_ = new ScalarVectorProductCoefficient(radius_coeff, *kap_gradT_coeff_);
  }

  // artifical diffusion coefficients
  if (sw_stab_ || qt_filter_) {
    gscale_coeff_ = new GridFunctionCoefficient(gridScale_gf_);      
  }

  if (sw_stab_) {
    umag_coeff_ = new VectorMagnitudeCoefficient(*un_next_coeff_);

    visc_coeff_ = new GridFunctionCoefficient(&mu_gf_);
    visc_inv_coeff_ = new PowerCoefficient(*visc_coeff_, -1.0);

    // compute Reh
    reh1_coeff_ = new ProductCoefficient(*rho_coeff_, *visc_inv_coeff_);
    reh2_coeff_ = new ProductCoefficient(*reh1_coeff_, *gscale_coeff_);
    Reh_coeff_ = new ProductCoefficient(*reh2_coeff_, *umag_coeff_);

    // Csupg
    std::function<double(double)> csupgLambda = std::bind(csupgFactor, std::placeholders::_1, Reh_factor_, Reh_offset_);
    csupg_coeff_ = new ExtTransformedCoefficient(Reh_coeff_, csupgLambda);

    // compute upwind magnitude
    if (axisym_) {
      uw1_coeff_ = new ProductCoefficient(*rad_rho_Cp_coeff_, *csupg_coeff_);
    } else {
      uw1_coeff_ = new ProductCoefficient(*rho_Cp_coeff_, *csupg_coeff_);
    }
    uw2_coeff_ = new ProductCoefficient(*uw1_coeff_, *gscale_coeff_);
    upwind_coeff_ = new ProductCoefficient(*uw2_coeff_, *umag_coeff_);

    // streamwise diffusion direction
    swdiff_coeff_ = new TransformedMatrixVectorCoefficient(un_next_coeff_, &streamwiseTensor);

    supg_coeff_ = new ScalarMatrixProductCoefficient(*upwind_coeff_, *swdiff_coeff_);
  }

  if (qt_filter_) {
    gscale2_coeff_ = new ProductCoefficient(*gscale_coeff_, *gscale_coeff_);
  }

  // Gradient
  G_form_ = new ParMixedBilinearForm(sfes_, vfes_);
  GradientIntegrator* g_mblfi;
  if (axisym_) {
    g_mblfi = new GradientIntegrator(radius_coeff);
  } else {
    g_mblfi = new GradientIntegrator();
  }
  if (numerical_integ_) {
    g_mblfi->SetIntRule(&ir_i);
  }
  G_form_->AddDomainIntegrator(g_mblfi);
  if (partial_assembly_) {
    G_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  G_form_->Assemble();
  G_form_->FormRectangularSystemMatrix(empty, empty, G_op_);  
  
  // Convection: Atemperature(i,j) = \int_{\Omega} \phi_i \rho Cp u \cdot \nabla \phi_j
  At_form_ = new ParBilinearForm(sfes_);
  ConvectionIntegrator* at_blfi;
  if (axisym_) {
    at_blfi = new ConvectionIntegrator(*rad_rho_Cp_u_coeff_);
  } else {
    at_blfi = new ConvectionIntegrator(*rho_Cp_u_coeff_);
  }
  if (numerical_integ_) {
    at_blfi->SetIntRule(&ir_nli);
  }
  At_form_->AddDomainIntegrator(at_blfi);
  if (partial_assembly_) {
    At_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  At_form_->Assemble();
  At_form_->FormSystemMatrix(empty, At_);
  if (rank0_) std::cout << "LteThermoChem At operator set" << endl;

  // mass matrix
  Ms_form_ = new ParBilinearForm(sfes_);
  MassIntegrator* ms_blfi;
  if (axisym_) {
    ms_blfi = new MassIntegrator(radius_coeff);
  } else {
    ms_blfi = new MassIntegrator;
  }
  if (numerical_integ_) {
    ms_blfi->SetIntRule(&ir_i);
  }
  Ms_form_->AddDomainIntegrator(ms_blfi);
  if (partial_assembly_) {
    Ms_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Ms_form_->Assemble();
  Ms_form_->FormSystemMatrix(empty, Ms_);


  // Vector space mass matrix (used in gradient calcs)
  Mv_form_ = new ParBilinearForm(vfes_);
  VectorMassIntegrator* mv_blfi;
  if (axisym_) {
    mv_blfi = new VectorMassIntegrator(radius_coeff);
  } else {
    mv_blfi = new VectorMassIntegrator;
  }
  if (numerical_integ_) {
    mv_blfi->SetIntRule(&ir_i);
  }
  Mv_form_->AddDomainIntegrator(mv_blfi);
  if (partial_assembly_) {
    Mv_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Mv_form_->Assemble();
  Mv_form_->FormSystemMatrix(empty, Mv_op_);

  // Inverse (unweighted) mass operator (velocity space)
  if (partial_assembly_) {
    Vector diag_pa(vfes_->GetTrueVSize());
    Mv_form_->AssembleDiagonal(diag_pa);
    Mv_inv_pc_ = new OperatorJacobiSmoother(diag_pa, empty);
  } else {
    Mv_inv_pc_ = new HypreSmoother(*Mv_op_.As<HypreParMatrix>());
    dynamic_cast<HypreSmoother*>(Mv_inv_pc_)->SetType(HypreSmoother::Jacobi, 1);
  }
  Mv_inv_ = new CGSolver(vfes_->GetComm());
  Mv_inv_->iterative_mode = false;
  Mv_inv_->SetOperator(*Mv_op_);
  Mv_inv_->SetPreconditioner(*Mv_inv_pc_);
  Mv_inv_->SetPrintLevel(pl_solve_);
  Mv_inv_->SetRelTol(rtol_);
  Mv_inv_->SetAbsTol(1e-18);
  Mv_inv_->SetMaxIter(max_iter_);

  
  
  // mass matrix with rho * Cp weight
  M_rho_Cp_form_ = new ParBilinearForm(sfes_);
  MassIntegrator* mrc_blfi;
  if (axisym_) {
    mrc_blfi = new MassIntegrator(*rad_rho_Cp_coeff_);
  } else {
    mrc_blfi = new MassIntegrator(*rho_Cp_coeff_);
  }
  if (numerical_integ_) {
    mrc_blfi->SetIntRule(&ir_i);
  }
  M_rho_Cp_form_->AddDomainIntegrator(mrc_blfi);
  if (partial_assembly_) {
    M_rho_Cp_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  M_rho_Cp_form_->Assemble();
  M_rho_Cp_form_->FormSystemMatrix(empty, M_rho_Cp_);

  // mass matrix with rho weight (used in Qt solve)
  M_rho_form_ = new ParBilinearForm(sfes_);
  MassIntegrator* msrho_blfi;
  if (axisym_) {
    msrho_blfi = new MassIntegrator(*rad_rho_coeff_);
  } else {
    msrho_blfi = new MassIntegrator(*rho_coeff_);
  }
  if (numerical_integ_) {
    msrho_blfi->SetIntRule(&ir_i);
  }
  M_rho_form_->AddDomainIntegrator(msrho_blfi);
  if (partial_assembly_) {
    M_rho_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  M_rho_form_->Assemble();
  M_rho_form_->FormSystemMatrix(empty, M_rho_);

  // helmholtz
  Ht_form_ = new ParBilinearForm(sfes_);
  MassIntegrator* hmt_blfi;
  DiffusionIntegrator* hdt_blfi;
  if (axisym_) {
    hmt_blfi = new MassIntegrator(*rad_rho_Cp_over_dt_coeff_);
    hdt_blfi = new DiffusionIntegrator(*rad_thermal_diff_total_coeff_);
  } else {
    hmt_blfi = new MassIntegrator(*rho_Cp_over_dt_coeff_);
    hdt_blfi = new DiffusionIntegrator(*thermal_diff_total_coeff_);
  }
  if (numerical_integ_) {
    hmt_blfi->SetIntRule(&ir_di);
    hdt_blfi->SetIntRule(&ir_di);
  }
  Ht_form_->AddDomainIntegrator(hmt_blfi);
  Ht_form_->AddDomainIntegrator(hdt_blfi);

  if (sw_stab_) {
    auto* sdt_blfi = new DiffusionIntegrator(*supg_coeff_);
    if (numerical_integ_) {
      sdt_blfi->SetIntRule(&ir_di);
    }
    Ht_form_->AddDomainIntegrator(sdt_blfi);
  }
  if (partial_assembly_) {
    Ht_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Ht_form_->Assemble();
  Ht_form_->FormSystemMatrix(temp_ess_tdof_, Ht_);
  if (rank0_) std::cout << "LteThermoChem Ht operator set" << endl;

  if (partial_assembly_) {
    Vector diag_pa(sfes_->GetTrueVSize());
    Ms_form_->AssembleDiagonal(diag_pa);
    MsInvPC_ = new OperatorJacobiSmoother(diag_pa, empty);
  } else {
    MsInvPC_ = new HypreSmoother(*Ms_.As<HypreParMatrix>());
    dynamic_cast<HypreSmoother*>(MsInvPC_)->SetType(HypreSmoother::Jacobi, 1);
  }
  MsInv_ = new CGSolver(sfes_->GetComm());
  MsInv_->iterative_mode = false;
  MsInv_->SetOperator(*Ms_);
  MsInv_->SetPreconditioner(*MsInvPC_);
  MsInv_->SetPrintLevel(pl_solve_);
  MsInv_->SetRelTol(rtol_);
  MsInv_->SetMaxIter(max_iter_);

  if (partial_assembly_) {
    Vector diag_pa(sfes_->GetTrueVSize());
    M_rho_form_->AssembleDiagonal(diag_pa);
    MrhoInvPC_ = new OperatorJacobiSmoother(diag_pa, empty);
  } else {
    MrhoInvPC_ = new HypreSmoother(*M_rho_.As<HypreParMatrix>());
    dynamic_cast<HypreSmoother*>(MrhoInvPC_)->SetType(HypreSmoother::Jacobi, 1);
  }
  MrhoInv_ = new CGSolver(sfes_->GetComm());
  MrhoInv_->iterative_mode = false;
  MrhoInv_->SetOperator(*M_rho_);
  MrhoInv_->SetPreconditioner(*MrhoInvPC_);
  MrhoInv_->SetPrintLevel(pl_solve_);
  MrhoInv_->SetRelTol(rtol_);
  MrhoInv_->SetMaxIter(max_iter_);

  if (partial_assembly_) {
    Vector diag_pa(sfes_->GetTrueVSize());
    Ht_form_->AssembleDiagonal(diag_pa);
    HtInvPC_ = new OperatorJacobiSmoother(diag_pa, temp_ess_tdof_);
  } else {
    HtInvPC_ = new HypreSmoother(*Ht_.As<HypreParMatrix>());
    dynamic_cast<HypreSmoother*>(HtInvPC_)->SetType(HypreSmoother::Jacobi, 1);
  }

  HtInv_ = new CGSolver(sfes_->GetComm());

  HtInv_->iterative_mode = true;
  HtInv_->SetOperator(*Ht_);
  HtInv_->SetPreconditioner(*HtInvPC_);
  HtInv_->SetPrintLevel(pl_solve_);
  HtInv_->SetRelTol(rtol_);
  HtInv_->SetMaxIter(max_iter_);
  if (rank0_) std::cout << "Temperature operators set" << endl;

  jh_form_ = new ParLinearForm(sfes_);
  DomainLFIntegrator* jh_dlfi;
  DomainLFIntegrator* rad_dlfi;
  if (axisym_) {
    jh_dlfi = new DomainLFIntegrator(*rad_jh_coeff_);
    rad_dlfi = new DomainLFIntegrator(*rad_radiation_sink_coeff_);
  } else {
    jh_dlfi = new DomainLFIntegrator(*jh_coeff_);
    rad_dlfi = new DomainLFIntegrator(*radiation_sink_coeff_);
  }
  if (numerical_integ_) {
    jh_dlfi->SetIntRule(&ir_i);
    rad_dlfi->SetIntRule(&ir_i);
  }
  jh_form_->AddDomainIntegrator(jh_dlfi);
  jh_form_->AddDomainIntegrator(rad_dlfi);

  // Qt .....................................

  // Convection (for rho): Arho(i,j) = \int_{\Omega} \phi_i u \cdot \nabla \phi_j
  A_rho_form_ = new ParBilinearForm(sfes_);
  ConvectionIntegrator* ar_blfi;
  if (axisym_) {
    ar_blfi = new ConvectionIntegrator(*rad_un_next_coeff_);
  } else {
    ar_blfi = new ConvectionIntegrator(*un_next_coeff_);
  }
  if (numerical_integ_) {
    ar_blfi->SetIntRule(&ir_nli);
  }
  A_rho_form_->AddDomainIntegrator(ar_blfi);
  if (partial_assembly_) {
    A_rho_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  A_rho_form_->Assemble();
  A_rho_form_->FormSystemMatrix(empty, A_rho_);

  Mq_form_ = new ParBilinearForm(sfes_);
  MassIntegrator* mq_blfi;
  if (axisym_) {
    mq_blfi = new MassIntegrator(radius_coeff);
  } else {
    mq_blfi = new MassIntegrator;
  }
  if (numerical_integ_) {
    mq_blfi->SetIntRule(&ir_i);
  }
  Mq_form_->AddDomainIntegrator(mq_blfi);

  if (qt_filter_) {
    DiffusionIntegrator* qtf_blfi;
    qtf_blfi = new DiffusionIntegrator(*gscale2_coeff_);
    if (numerical_integ_) {
      qtf_blfi->SetIntRule(&ir_i);
    }
    Mq_form_->AddDomainIntegrator(qtf_blfi);
  }

  if (partial_assembly_) {
    Mq_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  Mq_form_->Assemble();
  Mq_form_->FormSystemMatrix(Qt_ess_tdof_, Mq_);

  if (partial_assembly_) {
    Vector diag_pa(sfes_->GetTrueVSize());
    Mq_form_->AssembleDiagonal(diag_pa);
    MqInvPC_ = new OperatorJacobiSmoother(diag_pa, empty);
  } else {
    MqInvPC_ = new HypreSmoother(*Mq_.As<HypreParMatrix>());
    dynamic_cast<HypreSmoother*>(MqInvPC_)->SetType(HypreSmoother::Jacobi, 1);
  }
  MqInv_ = new CGSolver(sfes_->GetComm());
  MqInv_->iterative_mode = false;
  MqInv_->SetOperator(*Mq_);
  MqInv_->SetPreconditioner(*MqInvPC_);
  MqInv_->SetPrintLevel(pl_solve_);
  MqInv_->SetRelTol(rtol_);
  MqInv_->SetMaxIter(max_iter_);

  LQ_form_ = new ParBilinearForm(sfes_);
  DiffusionIntegrator* lqd_blfi;
  if (axisym_) {
    lqd_blfi = new DiffusionIntegrator(*rad_thermal_diff_total_coeff_);
  } else {
    lqd_blfi = new DiffusionIntegrator(*thermal_diff_total_coeff_);
  }
  if (numerical_integ_) {
    lqd_blfi->SetIntRule(&ir_di);
  }
  LQ_form_->AddDomainIntegrator(lqd_blfi);

  // NO, this is not consistent and will degrade stability
  // if (sw_stab_) {
  //  auto *slqd_blfi = new DiffusionIntegrator(*supg_coeff_);
  //  if (numerical_integ_) {
  //    slqd_blfi->SetIntRule(&ir_di);
  //  }
  //  LQ_form_->AddDomainIntegrator(slqd_blfi);
  // }

  if (partial_assembly_) {
    LQ_form_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
  }
  LQ_form_->Assemble();
  LQ_form_->FormSystemMatrix(empty, LQ_);

  LQ_bdry_ = new ParLinearForm(sfes_);
  // auto *lq_bdry_lfi = new BoundaryNormalLFIntegrator(*kap_gradT_coeff_, 2, -1);
  BoundaryNormalLFIntegrator* lq_bdry_lfi;
  if (axisym_) {
    lq_bdry_lfi = new BoundaryNormalLFIntegrator(*rad_kap_gradT_coeff_, 2, -1);
  } else {
    lq_bdry_lfi = new BoundaryNormalLFIntegrator(*kap_gradT_coeff_, 2, -1);
  }

  if (numerical_integ_) {
    lq_bdry_lfi->SetIntRule(&ir_di);
  }
  LQ_bdry_->AddBoundaryIntegrator(lq_bdry_lfi, temp_ess_attr_);
  if (rank0_) std::cout << "CaloricallyPerfectThermoChem LQ operator set" << endl;

  // copy IC to other temp containers
  Tn_gf_.GetTrueDofs(Tn_);
  Tn_next_gf_.SetFromTrueDofs(Tn_);
  Tn_next_gf_.GetTrueDofs(Tn_next_);

  // Smooth the restart temperature field (if requested)
  if (filter_restart_ && qt_filter_) {
    if (rank0_) std::cout << "************ Filtering temperature restart (Qt) ******************" << std::endl;
    resT_ = 0.0;
    Ms_->AddMult(Tn_, resT_);

    // Prepare for the solve
    for (auto& temp_dbc : temp_dbcs_) {
      Tn_next_gf_.ProjectBdrCoefficient(*temp_dbc.coeff, temp_dbc.attr);
    }
    sfes_->GetRestrictionMatrix()->MultTranspose(resT_, resT_gf_);

    Vector Xt2, Bt2;
    Mq_form_->FormLinearSystem(Qt_ess_tdof_, Tn_next_gf_, resT_gf_, Mq_, Xt2, Bt2, 1);

    MqInv_->Mult(Bt2, Xt2);
    assert(MqInv_->GetConverged());
    Mq_form_->RecoverFEMSolution(Xt2, resT_gf_, Tn_next_gf_);

    Tn_next_gf_.GetTrueDofs(Tn_next_);

    Tn_gf_.SetFromTrueDofs(Tn_next_);

    Tn_gf_.GetTrueDofs(Tn_);
    Tn_next_gf_.SetFromTrueDofs(Tn_);
    Tn_next_gf_.GetTrueDofs(Tn_next_);

  } else if (filter_restart_) {
    if (rank0_) std::cout << "************ Filtering temperature restart ******************" << std::endl;
    // Build the right-hand-side
    resT_ = 0.0;
    M_rho_Cp_->AddMult(Tn_, resT_);

    bd0_over_dt.constant = 1.0;
    kappa_gf_ = 0.01;

    Ht_form_->Update();
    Ht_form_->Assemble();
    Ht_form_->FormSystemMatrix(temp_ess_tdof_, Ht_);

    HtInv_->SetOperator(*Ht_);
    if (partial_assembly_) {
      delete HtInvPC_;
      Vector diag_pa(sfes_->GetTrueVSize());
      Ht_form_->AssembleDiagonal(diag_pa);
      HtInvPC_ = new OperatorJacobiSmoother(diag_pa, temp_ess_tdof_);
      HtInv_->SetPreconditioner(*HtInvPC_);
    }

    // Prepare for the solve
    for (auto& temp_dbc : temp_dbcs_) {
      Tn_next_gf_.ProjectBdrCoefficient(*temp_dbc.coeff, temp_dbc.attr);
    }
    sfes_->GetRestrictionMatrix()->MultTranspose(resT_, resT_gf_);

    Vector Xt2, Bt2;
    if (partial_assembly_) {
      auto* HC = Ht_.As<ConstrainedOperator>();
      EliminateRHS(*Ht_form_, *HC, temp_ess_tdof_, Tn_next_gf_, resT_gf_, Xt2, Bt2, 1);
    } else {
      Ht_form_->FormLinearSystem(temp_ess_tdof_, Tn_next_gf_, resT_gf_, Ht_, Xt2, Bt2, 1);
    }

    // solve helmholtz eq for temp
    HtInv_->Mult(Bt2, Xt2);
    assert(HtInv_->GetConverged());

    Ht_form_->RecoverFEMSolution(Xt2, resT_gf_, Tn_next_gf_);
    Tn_next_gf_.GetTrueDofs(Tn_next_);

    Tn_gf_.SetFromTrueDofs(Tn_next_);

    Tn_gf_.GetTrueDofs(Tn_);
    Tn_next_gf_.SetFromTrueDofs(Tn_);
    Tn_next_gf_.GetTrueDofs(Tn_next_);
  }

  // Filter grid-scale used to amplify kappa
  {
    if (rank0_) std::cout << "*** Smoothing delta in LTE ***" << std::endl;
    // Build the right-hand-side
    resT_ = 0.0;
    delta_gf_.GetTrueDofs(tmpR0_);
    M_rho_Cp_->AddMult(tmpR0_, resT_);

    bd0_over_dt.constant = 1.0;
    kappa_gf_ = 0.01;

    Ht_form_->Update();
    Ht_form_->Assemble();
    Ht_form_->FormSystemMatrix(empty, Ht_);

    HtInv_->SetOperator(*Ht_);
    if (partial_assembly_) {
      delete HtInvPC_;
      Vector diag_pa(sfes_->GetTrueVSize());
      Ht_form_->AssembleDiagonal(diag_pa);
      HtInvPC_ = new OperatorJacobiSmoother(diag_pa, empty);
      HtInv_->SetPreconditioner(*HtInvPC_);
    }

    // Prepare for the solve
    // for (auto& temp_dbc : temp_dbcs_) {
    //   Tn_next_gf_.ProjectBdrCoefficient(*temp_dbc.coeff, temp_dbc.attr);
    // }
    sfes_->GetRestrictionMatrix()->MultTranspose(resT_, resT_gf_);

    Vector Xt2, Bt2;
    if (partial_assembly_) {
      auto* HC = Ht_.As<ConstrainedOperator>();
      EliminateRHS(*Ht_form_, *HC, empty, delta_gf_, resT_gf_, Xt2, Bt2, 1);
    } else {
      Ht_form_->FormLinearSystem(empty, delta_gf_, resT_gf_, Ht_, Xt2, Bt2, 1);
    }

    // solve helmholtz eq for temp
    HtInv_->Mult(Bt2, Xt2);
    assert(HtInv_->GetConverged());
    Ht_form_->RecoverFEMSolution(Xt2, resT_gf_, delta_gf_);
  }

  // After IC is filled, compute density
  updateDensity();

  // And prepare history
  rnm3_ = 0.0;
  rnm2_ = 0.0;
  rnm1_ = rn_;

  // Temp filter
  if (filter_temperature_) {
    sfec_filter_ = new H1_FECollection(order_ - filter_cutoff_modes_);
    sfes_filter_ = new ParFiniteElementSpace(pmesh_, sfec_filter_);

    Tn_NM1_gf_.SetSpace(sfes_filter_);
    Tn_NM1_gf_ = 0.0;

    Tn_filtered_gf_.SetSpace(sfes_);
    Tn_filtered_gf_ = 0.0;
  }

  // and initialize system mass
  computeSystemMass();

  // Get the initial props into the viz field at time 0
  updateProperties();
}

void LteThermoChem::initializeStats(Averaging& average, IODataOrganizer& io, bool continuation) {
  if (average.ComputeMean()) {
    // fields for averaging
    average.registerField(std::string("temperature"), &Tn_gf_, false, 0, 1);

    // io init
    io.registerIOFamily("Time-averaged temperature", "/meanTemp", average.GetMeanField(std::string("temperature")),
                        false, continuation, sfec_);
    io.registerIOVar("/meanTemp", "<T>", 0, true);
  }
}

/**
   Rotate temperature state in registers
 */
void LteThermoChem::updateHistory() {
  // convection term
  NTnm2_ = NTnm1_;
  NTnm1_ = NTn_;

  // temperature
  Tnm2_ = Tnm1_;
  Tnm1_ = Tn_;
  Tn_next_gf_.GetTrueDofs(Tn_next_);
  Tn_ = Tn_next_;
  Tn_gf_.SetFromTrueDofs(Tn_);

  // density (used in Qt calc)
  rnm3_ = rnm2_;
  rnm2_ = rnm1_;
  rnm1_ = rn_;
}

void LteThermoChem::step() {
  const double dt_ = time_coeff_.dt;
  const double time_ = time_coeff_.time;

  // Set current time for velocity Dirichlet boundary conditions.
  for (auto& temp_dbc : temp_dbcs_) {
    temp_dbc.coeff->SetTime(time_ + dt_);
  }

  // Sequence:
  //   1) Extrapolate temperature
  //   2) Compute transport and thermo properties with extrapolated temperature
  //   3) Compute density with extrapolated temperature and updated Rgas
  //   4) Form operators and residual based on extrapolated state
  //   5) Solve for new temperature
  //   6) Compute provisional density (i.e., using old pressure)
  //   7) Update pressure and density to conserve mass (if closed)

  // Prepare for residual calc
  extrapolateTemperature();
  updateProperties();
  updateDensity();

  // Update radiation sink
  if (radiation_ != nullptr) {
    const double* d_T = Tn_next_.Read();
    double* d_rad = radiation_sink_.Write();
    Radiation* rmodel = radiation_;
    MFEM_FORALL(i, Tn_next_.Size(), { d_rad[i] = rmodel->computeEnergySink(d_T[i]); });
  }
  radiation_sink_gf_.SetFromTrueDofs(radiation_sink_);

  // Build the right-hand-side
  resT_ = 0.0;

  // convection
  computeExplicitTempConvectionOP();  // --> Writes to tmpR0_
  resT_.Set(-1.0, tmpR0_);

  // for unsteady term, compute and add known part of BDF unsteady term
  tmpR0_.Set(time_coeff_.bd1 / dt_, Tn_);
  tmpR0_.Add(time_coeff_.bd2 / dt_, Tnm1_);
  tmpR0_.Add(time_coeff_.bd3 / dt_, Tnm2_);

  M_rho_Cp_->AddMult(tmpR0_, resT_, -1.0);

  // dPo/dt
  tmpR0_ = dtP_;
  Ms_->AddMult(tmpR0_, resT_);

  // Joule heating (and radiation sink)
  jh_form_->Update();
  jh_form_->Assemble();
  jh_form_->ParallelAssemble(jh_);

  /*
  // this bit is to prevent joule heating bleed -> make more elegant and then move to separate routine
  ParGridFunction coordsDof(vfes_);
  pmesh_->GetNodes(coordsDof);
  double rCyl = 0.029;
  {
    double* djh = jh_.HostReadWrite();
    for (int i = 0; i < sDofInt_; i++) {
      double x, z, dist;
      double wgt;
      x = coordsDof(0 * sDofInt_ + i);
      // y = coordsDof(1 * sDofInt_ + i);
      dist = x * x;
      if (dim_ == 3) {
        z = coordsDof(2 * sDofInt_ + i);
        // z = z - spark_center_[2];
        dist += z * z;
      }
      dist = std::sqrt(dist);
      wgt = 1.0;
      if (dist > rCyl) wgt = 0.0;
      djh[i] *= wgt;
    }
  }
  */

  resT_ += jh_;

  // Update Helmholtz operator to account for changing dt, rho, and kappa
  bd0_over_dt.constant = (time_coeff_.bd0 / dt_);
  Ht_form_->Update();
  Ht_form_->Assemble();
  Ht_form_->FormSystemMatrix(temp_ess_tdof_, Ht_);

  HtInv_->SetOperator(*Ht_);
  if (partial_assembly_) {
    delete HtInvPC_;
    Vector diag_pa(sfes_->GetTrueVSize());
    Ht_form_->AssembleDiagonal(diag_pa);
    HtInvPC_ = new OperatorJacobiSmoother(diag_pa, temp_ess_tdof_);
    HtInv_->SetPreconditioner(*HtInvPC_);
  }

  // Prepare for the solve
  for (auto& temp_dbc : temp_dbcs_) {
    Tn_next_gf_.ProjectBdrCoefficient(*temp_dbc.coeff, temp_dbc.attr);
  }
  sfes_->GetRestrictionMatrix()->MultTranspose(resT_, resT_gf_);

  Vector Xt2, Bt2;
  if (partial_assembly_) {
    auto* HC = Ht_.As<ConstrainedOperator>();
    EliminateRHS(*Ht_form_, *HC, temp_ess_tdof_, Tn_next_gf_, resT_gf_, Xt2, Bt2, 1);
  } else {
    Ht_form_->FormLinearSystem(temp_ess_tdof_, Tn_next_gf_, resT_gf_, Ht_, Xt2, Bt2, 1);
  }

  // solve helmholtz eq for temp
  HtInv_->Mult(Bt2, Xt2);

  Ht_form_->RecoverFEMSolution(Xt2, resT_gf_, Tn_next_gf_);
  Tn_next_gf_.GetTrueDofs(Tn_next_);

  // assert(HtInv_->GetConverged());
  if (!(HtInv_->GetConverged())) {
    if (rank0_) {
      mfem::out << "Warning, temperature not converging!";
    }
    Tn_next_.Set(1.0, Tn_);
    Tn_next_gf_.SetFromTrueDofs(Tn_next_);
  }

  // explicit filter
  if (filter_temperature_) {
    const auto filter_alpha = filter_alpha_;
    Tn_NM1_gf_.ProjectGridFunction(Tn_next_gf_);
    Tn_filtered_gf_.ProjectGridFunction(Tn_NM1_gf_);
    const auto d_Tn_filtered_gf = Tn_filtered_gf_.Read();
    auto d_Tn_gf = Tn_next_gf_.ReadWrite();
    MFEM_FORALL(i, Tn_next_gf_.Size(),
                { d_Tn_gf[i] = (1.0 - filter_alpha) * d_Tn_gf[i] + filter_alpha * d_Tn_filtered_gf[i]; });
    Tn_next_gf_.GetTrueDofs(Tn_next_);
  }

  if (Tclip_) {
    double Tmin = Tmin_;
    double Tmax = Tmax_;
    auto d_Tn_gf = Tn_next_gf_.ReadWrite();
    MFEM_FORALL(i, Tn_next_gf_.Size(), {
      if (d_Tn_gf[i] < Tmin) d_Tn_gf[i] = Tmin;
    });
    MFEM_FORALL(i, Tn_next_gf_.Size(), {
      if (d_Tn_gf[i] > Tmax) d_Tn_gf[i] = Tmax;
    });
    Tn_next_gf_.GetTrueDofs(Tn_next_);
  }

  // prepare for external use and next step
  updateProperties();
  updateDensity();
  updateThermoP();

  computeQt();

  updateHistory();
}

void LteThermoChem::computeExplicitTempConvectionOP() {
  Array<int> empty;
  At_form_->Update();
  At_form_->Assemble();
  At_form_->FormSystemMatrix(empty, At_);

  At_->Mult(Tn_, NTn_);

  // ab predictor
  tmpR0_.Set(time_coeff_.ab1, NTn_);
  tmpR0_.Add(time_coeff_.ab2, NTnm1_);
  tmpR0_.Add(time_coeff_.ab3, NTnm2_);
}

void LteThermoChem::initializeIO(IODataOrganizer& io) {
  io.registerIOFamily("Temperature", "/temperature", &Tn_gf_, true, true, sfec_);
  io.registerIOVar("/temperature", "temperature", 0);
}

void LteThermoChem::initializeViz(ParaViewDataCollection& pvdc) {
  pvdc.RegisterField("temperature", &Tn_gf_);
  pvdc.RegisterField("density", &rn_gf_);
  pvdc.RegisterField("kappa", &kappa_gf_);
  pvdc.RegisterField("mu", &mu_gf_);
  pvdc.RegisterField("sigma", &sigma_gf_);
  pvdc.RegisterField("kappaT", &thermal_diff_total_gf_);
  pvdc.RegisterField("Qt", &Qt_gf_);
  pvdc.RegisterField("Rgas", &Rgas_gf_);
  pvdc.RegisterField("Cp", &Cp_gf_);
  pvdc.RegisterField("Sjoule", &jh_gf_);
  pvdc.RegisterField("epsilon_rad", &radiation_sink_gf_);
  if(thermal_gradient_mult_) {
    pvdc.RegisterField("kappaFactor", &thermal_stab_gf_);
    pvdc.RegisterField("lte-delta", &delta_gf_);    
  }
}

void LteThermoChem::extrapolateTemperature() {
  // extrapolated temp at {n+1}
  Text_.Set(time_coeff_.ab1, Tn_);
  Text_.Add(time_coeff_.ab2, Tnm1_);
  Text_.Add(time_coeff_.ab3, Tnm2_);

  // store ext in _next containers
  Tn_next_gf_.SetFromTrueDofs(Text_);
  Tn_next_gf_.GetTrueDofs(Tn_next_);
}

// update thermodynamic pressure
void LteThermoChem::updateThermoP() {
  if (domain_is_open_) return;

  const double dt_ = time_coeff_.dt;

  double allMass, PNM1;
  double myMass = 0.0;
  Ms_->Mult(rn_, tmpR0b_);
  myMass = tmpR0b_.Sum();
  MPI_Allreduce(&myMass, &allMass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  PNM1 = thermo_pressure_;

  // Scale pressure
  thermo_pressure_ = system_mass_ / allMass * PNM1;
  dtP_ = (thermo_pressure_ - PNM1) / dt_;

  // Scale density
  rn_ *= (system_mass_ / allMass);
  rn_gf_.SetFromTrueDofs(rn_);
}

void LteThermoChem::updateProperties() {
  // TODO(trevilo): Refactor for gpu support
  {
    // const double *d_T = Tn_.Read();
    const double* d_T = Tn_next_.Read();

    double* d_visc = visc_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_visc[i] = mu_table_->eval(d_T[i]); });

    double* d_kap = kappa_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_kap[i] = kappa_table_->eval(d_T[i]); });
  }
  mu_gf_.SetFromTrueDofs(visc_);
  kappa_gf_.SetFromTrueDofs(kappa_);

  // Update the gas constant and Cp
  {
    const double* d_T = Tn_next_.Read();

    double* d_Rgas = Rgas_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_Rgas[i] = Rgas_table_->eval(d_T[i]); });

    double* d_Cp = Cp_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_Cp[i] = Cp_table_->eval(d_T[i]); });
  }
  Rgas_gf_.SetFromTrueDofs(Rgas_);
  Cp_gf_.SetFromTrueDofs(Cp_);

  thermal_diff_total_gf_.Set(invPrt_, *turbModel_interface_->eddy_viscosity);
  thermal_diff_total_gf_ *= Cp_gf_;
  thermal_diff_total_gf_.Add(1.0, kappa_gf_);
  thermal_diff_total_gf_ *= (*sponge_interface_->diff_multiplier);

  // adding Smag-like thermal diff coefficient here (really should be in algebraic-subgrid)
  if (thermal_gradient_mult_) {
    
    G_op_->Mult(Tn_,tmpR1a_);
    Mv_inv_->Mult(tmpR1a_,tmpR1_); // is this the issue?
    /*
    for (int jj = 0; jj < dim_; jj++) {
      {
        double* dv = tmpR1a_.ReadWrite();
        double* ds = tmpR0a_.ReadWrite();    
        for (int ii = 0; ii < Tn_.Size(); ++ii) {
	  ds[ii] = dv[ii + jj*sDofInt_];
        }
      }
      MsInv_->Mult(tmpR0a_,tmpR0_);
      {
        double* dv = tmpR1_.ReadWrite();
        double* ds = tmpR0_.ReadWrite();          
        for (int ii = 0; ii < Tn_.Size(); ++ii) {
   	  dv[ii + jj*sDofInt_] = ds[ii];
        }      
      }
    }
    */
    
    thermal_diff_total_gf_.GetTrueDofs(tmpR0_);   
    delta_gf_.GetTrueDofs(tmpR0b_);    
   
    double tFactor, invT2, delta2, gradT2;
    {
      const double* d_T = Tn_.Read();
      const double* d_delta = tmpR0b_.Read();
      const double* d_gradT = tmpR1_.Read();
      double* d_tFact = tmpR0a_.ReadWrite();      
      double* d_tDiff = tmpR0_.ReadWrite();
      for (int i = 0; i < Tn_.Size(); ++i) {      
        gradT2 = d_gradT[i + 0*sDofInt_]*d_gradT[i + 0*sDofInt_] + d_gradT[i + 1*sDofInt_]*d_gradT[i + 1*sDofInt_];
        if (dim_ == 3) gradT2 += d_gradT[i + 2*sDofInt_]*d_gradT[i + 2*sDofInt_];
	invT2 = 1.0 / (d_T[i] * d_T[i]);
        delta2 = d_delta[i] * d_delta[i];
        tFactor = delta2 * invT2 * gradT2;
        tFactor = CtDiff_ * std::sqrt(tFactor);
        tFactor += 1.0;
	d_tFact[i] = tFactor;
        // d_tDiff[i] *= tFactor;
      }      
    }
    thermal_stab_gf_.SetFromTrueDofs(tmpR0a_);
    thermal_diff_total_gf_.SetFromTrueDofs(tmpR0_);
  }
  
}

void LteThermoChem::evaluatePlasmaConductivityGF() {

  // if (rank0_) std::cout << " +++ cold-start: " << torch_cold_start_ << " fixed sigma: " << fixed_conductivity_ << endl;      
  if (!torch_cold_start_ && !fixed_conductivity_) {
    // if (rank0_) std::cout << " Setting sigma from LTE tables!" << endl;    
    const double* d_T = Tn_next_.Read();
    double* d_sigma = sigma_.Write();
    MFEM_FORALL(i, Tn_.Size(), { d_sigma[i] = sigma_table_->eval(d_T[i]); });
  }

  // HERE: artificially set sigma to zero outside of torch
  // much simpler than mucking with joule_heating_ in qmsa solver
  {
    ParGridFunction coordsDof(vfes_);
    pmesh_->GetNodes(coordsDof);
    double rCyl = 0.029;
    double* d_sigma = sigma_.HostReadWrite();  
    
    for (int i = 0; i < sDofInt_; i++) {
      double x, z, dist;
      double wgt;
      x = coordsDof(0 * sDofInt_ + i);
      // y = coordsDof(1 * sDofInt_ + i);
      dist = x * x;
      if (dim_ == 3) {
        z = coordsDof(2 * sDofInt_ + i);
        dist += z * z;
      }
      dist = std::sqrt(dist);
      wgt = 1.0;
      if (dist > rCyl) wgt = 0.0;
      d_sigma[i] *= wgt;
    }
  }
  
  sigma_gf_.SetFromTrueDofs(sigma_);
}

void LteThermoChem::updateDensity() {
  // Update the density using the ideal gas law
  rn_ = thermo_pressure_;
  rn_ /= Rgas_;
  rn_ /= Tn_next_;
  rn_gf_.SetFromTrueDofs(rn_);

  // Update the density-weighted mass matrix
  Array<int> empty;
  M_rho_Cp_form_->Update();
  M_rho_Cp_form_->Assemble();
  M_rho_Cp_form_->FormSystemMatrix(empty, M_rho_Cp_);
}

void LteThermoChem::computeSystemMass() {
  // TODO(trevilo): Make sure rn_ is up to date when this is called
  double allMass = 0.0;
  double myMass = 0.0;
  Ms_->Mult(rn_, tmpR0b_);
  myMass = tmpR0b_.Sum();
  MPI_Allreduce(&myMass, &allMass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  system_mass_ = allMass;
}

/// Add a Dirichlet boundary condition to the temperature field
void LteThermoChem::AddTempDirichletBC(const double& temp, Array<int>& attr) {
  temp_dbcs_.emplace_back(attr, new ConstantCoefficient(temp));
  for (int i = 0; i < attr.Size(); ++i) {
    if (attr[i] == 1) {
      assert(!temp_ess_attr_[i]);
      temp_ess_attr_[i] = 1;
    }
  }
}

void LteThermoChem::AddTempDirichletBC(Coefficient* coeff, Array<int>& attr) {
  temp_dbcs_.emplace_back(attr, coeff);
  for (int i = 0; i < attr.Size(); ++i) {
    if (attr[i] == 1) {
      // std::cout << "patch: " << i << " temp_ess_attr: " << temp_ess_attr_[i] << endl;
      assert(!temp_ess_attr_[i]);
      temp_ess_attr_[i] = 1;
    }
  }
}

void LteThermoChem::AddTempDirichletBC(ScalarFuncT* f, Array<int>& attr) {
  AddTempDirichletBC(new FunctionCoefficient(f), attr);
}

void LteThermoChem::AddQtDirichletBC(Coefficient* coeff, Array<int>& attr) {
  Qt_dbcs_.emplace_back(attr, coeff);

  if (rank0_ && pmesh_->GetMyRank() == 0) {
    mfem::out << "Adding Qt Dirichlet BC to attributes ";
    for (int i = 0; i < attr.Size(); ++i) {
      if (attr[i] == 1) {
        mfem::out << i << " ";
      }
    }
    mfem::out << std::endl;
  }

  for (int i = 0; i < attr.Size(); ++i) {
    MFEM_ASSERT((Qt_ess_attr_[i] && attr[i]) == 0, "Duplicate boundary definition deteceted.");
    if (attr[i] == 1) {
      Qt_ess_attr_[i] = 1;
    }
  }
}

void LteThermoChem::AddQtDirichletBC(ScalarFuncT* f, Array<int>& attr) {
  AddQtDirichletBC(new FunctionCoefficient(f), attr);
}

void LteThermoChem::computeQt() {
  Qt_ = 0.0;
  Qt_gf_.SetFromTrueDofs(Qt_);

  // Array<int> empty;

  // // Update rho weighted mass matrix and solver
  // M_rho_form_->Update();
  // M_rho_form_->Assemble();
  // M_rho_form_->FormSystemMatrix(empty, M_rho_);
  // MrhoInv_->SetOperator(*M_rho_);

  // // Convection contribution
  // A_rho_form_->Update();
  // A_rho_form_->Assemble();
  // A_rho_form_->FormSystemMatrix(empty, A_rho_);
  // A_rho_->Mult(rn_, resT_);

  // // Unsteady contribution
  // const double dt = time_coeff_.dt;
  // tmpR0_.Set(time_coeff_.bd0 / dt, rn_);
  // tmpR0_.Add(time_coeff_.bd1 / dt, rnm1_);
  // tmpR0_.Add(time_coeff_.bd2 / dt, rnm2_);
  // tmpR0_.Add(time_coeff_.bd3 / dt, rnm3_);
  // Ms_->AddMult(tmpR0_, resT_);

  // // rho Qt = -D\rho/Dt (this .Neg() handles - on rhs)
  // resT_.Neg();

  // // Prep for solve
  // sfes_->GetRestrictionMatrix()->MultTranspose(resT_, resT_gf_);

  // Vector Xqt, Bqt;
  // M_rho_form_->FormLinearSystem(empty, Qt_gf_, resT_gf_, M_rho_, Xqt, Bqt, 1);

  // // Solve
  // MrhoInv_->Mult(Bqt, Xqt);
  // M_rho_form_->RecoverFEMSolution(Xqt, resT_gf_, Qt_gf_);

  // Qt_gf_.GetTrueDofs(Qt_);
  // // Qt_ = 0.0;
  // // Qt_gf_.SetFromTrueDofs(Qt_);

  tmpR0_ = 0.0;
  LQ_bdry_->Update();
  LQ_bdry_->Assemble();
  LQ_bdry_->ParallelAssemble(tmpR0_);
  tmpR0_.Neg();

  Array<int> empty;
  LQ_form_->Update();
  LQ_form_->Assemble();
  LQ_form_->FormSystemMatrix(empty, LQ_);
  LQ_->AddMult(Tn_next_, tmpR0_);  // tmpR0_ += LQ{Tn_next}

  // Joule heating (and radiation sink)
  jh_form_->Update();
  jh_form_->Assemble();
  jh_form_->ParallelAssemble(jh_);

  // this bit is to prevent joule heating bleed -> make more elegant and then move to separate routine
  /*
  ParGridFunction coordsDof(vfes_);
  pmesh_->GetNodes(coordsDof);
  double rCyl = 0.029;
  {
    double* djh = jh_.HostReadWrite();
    for (int i = 0; i < sDofInt_; i++) {
      double x, z, dist;
      double wgt;
      x = coordsDof(0 * sDofInt_ + i);
      // y = coordsDof(1 * sDofInt_ + i);
      dist = x * x;
      if (dim_ == 3) {
        z = coordsDof(2 * sDofInt_ + i);
        // z = z - spark_center_[2];
        dist += z * z;
      }
      dist = std::sqrt(dist);
      wgt = 1.0;
      if (dist > rCyl) wgt = 0.0;
      djh[i] *= wgt;
    }
  }
  */

  tmpR0_ -= jh_;

  sfes_->GetRestrictionMatrix()->MultTranspose(tmpR0_, resT_gf_);

  Qt_ = 0.0;
  // Qt_gf_.SetFromTrueDofs(tmpR0_);
  Qt_gf_.SetFromTrueDofs(Qt_);

  Vector Xqt, Bqt;
  Mq_form_->FormLinearSystem(Qt_ess_tdof_, Qt_gf_, resT_gf_, Mq_, Xqt, Bqt, 1);

  MqInv_->Mult(Bqt, Xqt);
  Mq_form_->RecoverFEMSolution(Xqt, resT_gf_, Qt_gf_);

  Qt_gf_.GetTrueDofs(Qt_);
  Qt_ *= Rgas_;
  Qt_ /= Cp_;
  Qt_ /= thermo_pressure_;
  Qt_.Neg();
  Qt_gf_.SetFromTrueDofs(Qt_);
}
