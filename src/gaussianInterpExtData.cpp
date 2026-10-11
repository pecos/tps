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

#include "gaussianInterpExtData.hpp"

#include <hdf5.h>

#include <fstream>
#include <iomanip>

#include "../utils/mfem_extras/pfem_extras.hpp"
#include "externalData_base.hpp"
#include "loMach.hpp"
#include "loMach_options.hpp"
#include "logger.hpp"
#include "mfem/general/forall.hpp"
#include "mfem/linalg/solvers.hpp"
#include "utils.hpp"

using namespace mfem;
using namespace mfem::common;

GaussianInterpExtData::GaussianInterpExtData(mfem::ParMesh* pmesh, LoMachOptions* loMach_opts,
                                             temporalSchemeCoefficients& coeff, TPS::Tps* tps)
    : tpsP_(tps), loMach_opts_(loMach_opts), pmesh_(pmesh), coeff_(coeff) {
  nprocs_ = pmesh_->GetNRanks();
  rank_ = pmesh_->GetMyRank();
  rank0_ = (pmesh_->GetMyRank() == 0);
  order_ = loMach_opts->order;
  nSpec_ = loMach_opts->nSpec;

  // only allows one inlet now
  isInterpInlet_ = false;
  isInterpTurbInlet_ = false;
  isInterpTurbField_ = false;
  isInitSpeciesField_ = false;

  int numInlets;
  tpsP_->getInput("boundaryConditions/numInlets", numInlets, 0);

  if (rank0_)
    std::cout << "Checking for requested interpolated inlet data over " << numInlets << " inlet(s)..." << endl;
  for (int i = 1; i <= numInlets; i++) {
    std::string type;
    std::string basepath("boundaryConditions/inlet" + std::to_string(i));
    tpsP_->getRequiredInput((basepath + "/type").c_str(), type);
    if (type == "interpolate") {
      if (rank0_) std::cout << "...interpolation specified" << endl;
      tpsP_->getInput((basepath + "/rampSteps").c_str(), rampSteps_, 1);
      if (isInterpInlet_) {
        // If we've already set isInterpInlet_, then user requested
        // multiple interpolation BCs, which is not supported
        if (rank0_) std::cout << "Only one interpolated inlet currently supported." << endl;
      }
      isInterpInlet_ = true;
      tpsP_->getInput((basepath + "/name").c_str(), fname_, std::string("inletPlane.csv"));
    }
  }

  // axisymmetric
  tpsP_->getInput("loMach/axisymmetric", axisym_, false);

  // turbulence
  tpsP_->getInput("loMach/turb-model", turb_type_, std::string("none"));

  // specify species
  tpsP_->getInput("plasma_models/initialize_species", species_init_, false);

  // tke and v2 inlet boundary condition for zeta-f model
  if (turb_type_ == "zeta-f") {
    if (rank0_) std::cout << "Checking for requested interpolated zeta-f data..." << endl;
    for (int i = 1; i <= numInlets; i++) {
      std::string type;
      std::string basepath("boundaryConditions/inlet" + std::to_string(i));
      tpsP_->getRequiredInput((basepath + "/type").c_str(), type);
      tpsP_->getInput((basepath + "/tke").c_str(), tke_const_, 0.0);
      if (tke_const_ < 1e-12) {  // if a constant tke is not specified, use interp
        if (type == "interpolate" || type == "fully-developed-pipe" || type == "fully-developed-pipe-swirl") {
          if (rank0_) std::cout << "...zeta-f interpolation required" << endl;
          if (isInterpTurbInlet_) {
            // If we've already set isInterpInlet_, then user requested
            // multiple interpolation BCs, which is not supported
            if (rank0_) std::cout << "Only one interpolated inlet currently supported." << endl;
          }
          isInterpTurbInlet_ = true;
          tpsP_->getInput("ransModel/zeta-f-file", fname_tke_, std::string("tke.csv"));
          tpsP_->getInput("ransModel/bc-fac", tke_bc_fac_, 1.0);
        }
      }
    }
  }

  // static turbulence model, specify non-uniform mu_t field
  if (turb_type_ == "static-rans") {
    if (rank0_) std::cout << "...static-rans specified" << endl;
    if (rank0_) {
      std::cout << "Checking for requested interpolated eddy viscosity field data..." << endl;

      isInterpTurbField_ = true;
      tpsP_->getInput("loMach/static-rans/visc-file", fname_turb_, std::string("nuT.csv"));
      tpsP_->getInput("loMach/static-rans/visc-fac", v_fac_, 1.0);
    }
  }

  // specify initial species fraction fields
  if (species_init_) {
    if (rank0_) std::cout << "...initial species fractions specified" << endl;
    if (rank0_) {
      std::cout << "Checking for requested species fraction field data..." << endl;

      isInitSpeciesField_ = true;
      tpsP_->getRequiredInput("plasma_models/initialize_file", fname_spec_);
      // tpsP_->getInput("loMach/static-rans/visc-fac", v_fac_, 1.0);
    }
  }
}

GaussianInterpExtData::~GaussianInterpExtData() {
  delete sfec_;
  delete sfes_;
  delete vfec_;
  delete vfes_;
}

void GaussianInterpExtData::initializeSelf() {
  if (!isInterpInlet_ && !isInterpTurbInlet_ && !isInterpTurbField_ && !isInitSpeciesField_) {
    return;
  }

  rank_ = pmesh_->GetMyRank();
  rank0_ = false;
  if (rank_ == 0) {
    rank0_ = true;
  }
  dim_ = pmesh_->Dimension();

  bool verbose = rank0_;
  if (verbose) grvy_printf(ginfo, "Initializing Gaussian interpolation inlet.\n");

  sfec_ = new H1_FECollection(order_);
  sfes_ = new ParFiniteElementSpace(pmesh_, sfec_);

  vfec_ = new H1_FECollection(order_);
  vfes_ = new ParFiniteElementSpace(pmesh_, vfec_, dim_);

  Sdof_ = sfes_->GetNDofs();

  temperature_gf_.SetSpace(sfes_);
  temperature_gf_ = 0.0;
  velocity_gf_.SetSpace(vfes_);
  velocity_gf_ = 0.0;
  vel0_gf_.SetSpace(vfes_);
  vel0_gf_ = 0.0;

  if (nSpec_ > 0) {
    yfec_ = new H1_FECollection(order_);
    yfes_ = new ParFiniteElementSpace(pmesh_, yfec_, nSpec_);
    Yn_gf_.SetSpace(yfes_);
    Yn_gf_ = 0.0;
  }

  // exports
  toThermoChem_interface_.Tdata = &temperature_gf_;
  toFlow_interface_.Udata = &velocity_gf_;

  if (axisym_) {
    swirl_gf_.SetSpace(sfes_);
    swirl_gf_ = 0.0;
    swirl0_gf_.SetSpace(sfes_);
    swirl0_gf_ = 0.0;

    toFlow_interface_.Thdata = &swirl_gf_;
  }
  if (nSpec_ > 0) {
    toThermoChem_interface_.Ydata = &Yn_gf_;
  }

  // turb model
  if (turb_type_ != "none") {
    nut_gf_.SetSpace(sfes_);
    nut_gf_ = 0.0;
    tke_gf_.SetSpace(sfes_);
    tke_gf_ = 0.0;
    v2_gf_.SetSpace(sfes_);
    v2_gf_ = 0.0;
    tdr_gf_.SetSpace(sfes_);
    tdr_gf_ = 0.0;    
    toTurbModel_interface_.NuTdata = &nut_gf_;
    toTurbModel_interface_.TKEdata = &tke_gf_;
    toTurbModel_interface_.V2data = &v2_gf_;
    toTurbModel_interface_.TDRdata = &tdr_gf_;    
  }
}

void GaussianInterpExtData::initializeViz(ParaViewDataCollection& pvdc) {
  if (isInterpInlet_) {
    pvdc.RegisterField("externalTemp", &temperature_gf_);
    pvdc.RegisterField("externalU", &velocity_gf_);
    if (axisym_) {
      pvdc.RegisterField("externalTh", &swirl_gf_);
    }
    if (nSpec_ > 0) pvdc.RegisterField("externalSpecies", &Yn_gf_);
  }

  if (isInterpTurbInlet_) {
    pvdc.RegisterField("externalTKE", &tke_gf_);
    pvdc.RegisterField("externalV2", &v2_gf_);
    pvdc.RegisterField("externalTDR", &tdr_gf_);    
  }

  if (isInterpTurbField_) {
    pvdc.RegisterField("externalNuT", &nut_gf_);
  }

  // if (isInitSpeciesField_) {
  //   pvdc.RegisterField("externalNuT", &nut_gf_);
  // }
}

// TODO(swh): add a translation and rotation for external data plane
void GaussianInterpExtData::setup() {
  if (rank0_) {
    std::cout << "in interp setup..." << endl;
  }

  if (!isInterpInlet_ && !isInterpTurbInlet_ && !isInterpTurbField_ && !isInitSpeciesField_) {
    return;
  }

  if (isInterpInlet_) {
    setInlet();
  }

  if (isInterpTurbInlet_) {
    setInletTurbScalars();
  }

  if (isInterpTurbField_) {
    setFieldTurbVisc();
  }
}

void GaussianInterpExtData::setInlet() {
  ParGridFunction coordsDof(vfes_);
  pmesh_->GetNodes(coordsDof);

  // TODO(swh): need to generalize for more species...
  const int maxSpec = 10;
  if (nSpec_ > maxSpec) {
    if (rank0_) {
      std::cout << "Requesting more species than set in c-standard-required compile-time limit.  Increase maxSpec in "
                   "gaussianInterpExtData.cpp"
                << endl;
    }
  }

  double* Tdata = temperature_gf_.HostReadWrite();
  double* Udata = velocity_gf_.HostReadWrite();
  double* U0 = vel0_gf_.HostReadWrite();
  double* Thdata = swirl_gf_.HostReadWrite();
  double* Th0 = swirl0_gf_.HostReadWrite();
  double* Ydata = Yn_gf_.HostReadWrite();
  double* hcoords = coordsDof.HostReadWrite();

  struct inlet_profile {
    // double x, y, z, rho, temp, u, v, w;
    double x, y, z, rho, temp, u, v, w, yn[maxSpec];
  };

  string fnameBase;
  std::string basepath("./inputs/");
  fnameBase = (basepath + fname_);
  const char* fnameRead = fnameBase.c_str();
  int nCount = 0;

  // find size
  if (rank0_) {
    std::cout << " Attempting to open inlet file for counting... " << fnameRead << " ";

    FILE* inlet_file;
    if ((inlet_file = fopen(fnameRead, "r"))) {
      std::cout << " ...and open" << endl;
      fflush(stdout);
    } else {
      std::cout << " ...CANNOT OPEN FILE" << endl;
      fflush(stdout);
    }

    int ch = 0;
    for (ch = getc(inlet_file); ch != EOF; ch = getc(inlet_file)) {
      if (ch == '\n') {
        nCount++;
      }
    }
    fclose(inlet_file);
    std::cout << " final external data line count: " << nCount << endl;
    std::cout << " expecting species number: " << nSpec_ << endl;
    fflush(stdout);
  }

  // broadcast size
  MPI_Bcast(&nCount, 1, MPI_INT, 0, tpsP_->getTPSCommWorld());
  struct inlet_profile inlet[nCount];

  // mean output from plane interpolation
  // 0) no, 1) x, 2) y, 3) z, 4) rho, 5) u, 6) v, 7) w [8) Y[1], 9) Y[2],...]
  // Change format so temp is given instead of rho!

  // open, read data
  if (rank0_) {
    ifstream file;
    file.open(fnameRead);

    string line;
    getline(file, line);
    int nLines = 0;
    while (getline(file, line)) {
      stringstream sline(line);
      int entry = 0;
      while (sline.good()) {
        string substr;
        getline(sline, substr, ',');  // csv delimited
        double buffer = std::stod(substr);
        entry++;

        // using code plane interp format
        if (entry == 2) {
          inlet[nLines].x = buffer;
        } else if (entry == 3) {
          inlet[nLines].y = buffer;
        } else if (entry == 4) {
          inlet[nLines].z = buffer;
        } else if (entry == 5) {
          // inlet[nLines].rho = buffer;
          // to prevent nans in temp in out-of-domain plane regions
          // inlet[nLines].temp = thermoPressure / (Rgas * std::max(buffer,1.0));

          // just change format so 5 slot has temp
          inlet[nLines].temp = buffer;

        } else if (entry == 6) {
          inlet[nLines].u = buffer;
        } else if (entry == 7) {
          inlet[nLines].v = buffer;
        } else if (entry == 8) {
          inlet[nLines].w = buffer;

          // zero species before movign to section
          for (int is = 0; is < nSpec_; is++) inlet[nLines].yn[is] = 0.0;

          // TODO(swh): need to generalize multiple species
        } else {
          for (int is = 0; is < nSpec_; is++) {
            if (entry == (9 + is)) {
              inlet[nLines].yn[is] = buffer;
            }
          }
        }
      }
      nLines++;
    }
    file.close();
  }

  // broadcast data
  // MPI_Bcast(&inlet, nCount * 8, MPI_DOUBLE, 0, tpsP_->getTPSCommWorld());
  MPI_Bcast(&inlet, nCount * (8 + maxSpec), MPI_DOUBLE, 0, tpsP_->getTPSCommWorld());
  if (rank0_) {
    std::cout << " communicated inlet data" << endl;
    fflush(stdout);
  }

  /*
  // width of interpolation stencil
  // double Lx, Ly, Lz, Lmax;
  // Lx = xmax - xmin;
  // Ly = ymax - ymin;
  // Lz = zmax - zmin;
  // Lmax = std::max(Lx,Ly);
  // Lmax = std::max(Lmax,Lz);
  //radius = 0.25 * Lmax;
  //radius = 0.01 * Lmax;

  // double torch_radius = 28.062/1000.0;
  double torch_radius = 0.2;
  double radius = 2.0 * torch_radius / nSamples; // 300 from nxn interp plane
  */
  double radius = 1.0;
  // bool search = true;
  // NB: be careful with GetNBE (see comments in mfem/mesh/mesh.hpp)
  for (int be = 0; be < pmesh_->GetNBE(); be++) {
    Array<int> vdofs;
    sfes_->GetBdrElementVDofs(be, vdofs);
    for (int i = 0; i < vdofs.Size(); i++) {
      // index in gf of bndry element
      int n = vdofs[i];
      if (n >= Sdof_) {
        std::cout << " ERROR: problem with GetNBE in external data interpolation " << n << " of " << Sdof_ << " dofs"
                  << endl;
        exit(1);
      }

      double xp[3];
      for (int d = 0; d < dim_; d++) {
        xp[d] = hcoords[n + d * Sdof_];
      }

      // int iCount = 0;
      double dist = 0.0;
      double wt = 0.0;
      double wt_tot = 0.0;
      double val_u = 0.0;
      double val_v = 0.0;
      double val_w = 0.0;
      double val_T = 0.0;
      double val_y[10];  // complaining even with maxSpec used
      for (int is = 0; is < maxSpec; is++) val_y[is] = 0.0;

      // minimum distance in interpolant field
      double distMin = 1.0e12;
      for (int j = 0; j < nCount; j++) {
        // exclude points outside the domain
        if (inlet[j].temp < 0.0) {
          continue;
        }

        dist = (xp[0] - inlet[j].x) * (xp[0] - inlet[j].x) + (xp[1] - inlet[j].y) * (xp[1] - inlet[j].y);
	if (dim_ == 3) {
	  dist += (xp[2] - inlet[j].z) * (xp[2] - inlet[j].z);
        }
	dist = std::sqrt(dist);
        distMin = std::min(distMin, dist);
      }

      // find second closest data pt
      double distMinSecond = 1.0e12;
      for (int j = 0; j < nCount; j++) {
        // exclude points outside the domain
        if (inlet[j].temp < 0.0) {
          continue;
        }

        dist = (xp[0] - inlet[j].x) * (xp[0] - inlet[j].x) + (xp[1] - inlet[j].y) * (xp[1] - inlet[j].y);
	if (dim_ == 3) {
          dist += (xp[2] - inlet[j].z) * (xp[2] - inlet[j].z);
        }
        dist = std::sqrt(dist);
	
        if (dist > distMin) {
          distMinSecond = std::min(distMinSecond, dist);
        }
      }

      // radius for Gaussian interpolation
      radius = distMinSecond;

      for (int j = 0; j < nCount; j++) {
        // exclude points outside the domain
        if (inlet[j].temp < 0.0) {
          continue;
        }

        dist = (xp[0] - inlet[j].x) * (xp[0] - inlet[j].x) + (xp[1] - inlet[j].y) * (xp[1] - inlet[j].y);
	if (dim_ == 3) {
	  dist += (xp[2] - inlet[j].z) * (xp[2] - inlet[j].z);
	}
	dist = std::sqrt(dist);

        // gaussian interpolation
	/*
        if (dist <= 1.5 * radius) {
          wt = exp(-(dist * dist) / (radius * radius));
          wt_tot += wt;
          val_u = val_u + wt * inlet[j].u;
          val_v = val_v + wt * inlet[j].v;
          val_w = val_w + wt * inlet[j].w;
          val_T = val_T + wt * inlet[j].temp;
          for (int is = 0; is < nSpec_; is++) {
            val_y[is] = val_y[is] + wt * inlet[j].yn[is];
          }
        }
	*/

        /**/
          // nearest
          if (dist <= distMin) {
            wt_tot = 1.0;
            val_u = inlet[j].u;
            val_v = inlet[j].v;
            val_w = inlet[j].w;
            val_T = inlet[j].temp;
	    // if (val_v > 4.0) {
	    //   std::cout << "interpolation vertical vel: " << val_v << endl;
	    // }
          }
	  /**/
        // double *hcoords = coordsDof.HostReadWrite();
      }

      if (wt_tot > 0.0) {
        Udata[n + 0 * Sdof_] = val_u / wt_tot;
        Udata[n + 1 * Sdof_] = val_v / wt_tot;
        if (dim_ == 3) {
          Udata[n + 2 * Sdof_] = val_w / wt_tot;
        }
        Tdata[n] = val_T / wt_tot;
        for (int is = 0.0; is < nSpec_; is++) {
          Ydata[n + is * Sdof_] = val_y[is] / wt_tot;
        }

      } else {
        Udata[n + 0 * Sdof_] = 0.0;
        Udata[n + 1 * Sdof_] = 0.0;
        if (dim_ == 3) {
          Udata[n + 2 * Sdof_] = 0.0;
        }
        Tdata[n] = 0.0;
        for (int is = 0.0; is < nSpec_; is++) {
          Ydata[n + is * Sdof_] = 0.0;
        }
      }

      if (axisym_) {
        // zero out z component, attach to theta instead
        if (dim_ == 3) {
          Udata[n + 2 * Sdof_] = 0.0;
        }
        if (wt_tot > 0.0) {
          Thdata[n] = val_w / wt_tot;
        } else {
          Thdata[n] = 0.0;
        }
      }

      // store initial interpolated field to ramp from
      U0[n + 0 * Sdof_] = Udata[n + 0 * Sdof_];
      U0[n + 1 * Sdof_] = Udata[n + 1 * Sdof_];
      if (dim_ == 3) {
        U0[n + 2 * Sdof_] = Udata[n + 2 * Sdof_];
      }

      if (axisym_) {
        Th0[n] = Thdata[n];
      }
    }
  }
}

void GaussianInterpExtData::setFieldInitSpec() {
  ParGridFunction coordsDof(vfes_);
  pmesh_->GetNodes(coordsDof);
  // now repeat for the spec field data
  // TODO(garobed1): no support for 3D
  double* Yfulldata = Yfull_gf_.HostReadWrite();
  double* hcoords = coordsDof.HostReadWrite();

  const int maxSpec = 10;

  struct yfull_profile {
    double x, y, z, yn[maxSpec];
  };

  string fnamespecBase;
  std::string basepathspec("./inputs/");
  fnamespecBase = (basepathspec + fname_spec_);
  const char* fnamespecRead = fnamespecBase.c_str();
  int nCountSpec = 0;

  // find size
  if (rank0_) {
    std::cout << " Attempting to open species file for counting... " << fnamespecRead << " ";

    FILE* field_file;
    if ((field_file = fopen(fnamespecRead, "r"))) {
      std::cout << " ...and open" << endl;
      fflush(stdout);
    } else {
      std::cout << " ...CANNOT OPEN FILE" << endl;
      fflush(stdout);
    }

    int ch = 0;
    for (ch = getc(field_file); ch != EOF; ch = getc(field_file)) {
      if (ch == '\n') {
        nCountSpec++;
      }
    }
    fclose(field_file);
    std::cout << " final external data line count: " << nCountSpec << endl;
    fflush(stdout);
  }

  MPI_Bcast(&nCountSpec, 1, MPI_INT, 0, tpsP_->getTPSCommWorld());

  struct yfull_profile spec[nCountSpec];

  // mean output from plane interpolation
  // 0) x, 1) y, 2) z, 3) yn[nspec]

  // open, read data
  if (rank0_) {
    ifstream file;
    file.open(fnamespecRead);

    string line;
    getline(file, line);
    int nLines = 0;
    while (getline(file, line)) {
      stringstream sline(line);
      int entry = 0;
      while (sline.good()) {
        string substr;
        getline(sline, substr, ',');  // csv delimited
        double buffer = std::stod(substr);
        entry++;

        // using the current format, SHOULD CHANGE
        if (entry == 1) {
          spec[nLines].x = buffer;
        } else if (entry == 2) {
          spec[nLines].y = buffer;
        } else if (entry == 3) {
          spec[nLines].z = buffer;

          // zero species before moving to section
          for (int is = 0; is < maxSpec_; is++) spec[nLines].yn[is] = 0.0;

        } else {
          for (int is = 0; is < nSpec_; is++) {
            if (entry == (4 + is)) {
              spec[nLines].yn[is] = buffer;
            }
          }
        }
      }

      nLines++;
    }
    file.close();
  }

  // broadcast data
  if (rank0_) {
    std::cout << " precom species data" << endl;
    fflush(stdout);
  }
  MPI_Bcast(&spec, nCountSpec * (3 + maxSpec), MPI_DOUBLE, 0, tpsP_->getTPSCommWorld());
  if (rank0_) {
    std::cout << " communicated species data" << endl;
    fflush(stdout);
  }

  // bool search = true;
  double radius_spec = 1.0;

  // now all interior points for nu_t
  for (int ie = 0; ie < pmesh_->GetNE(); ie++) {
    Array<int> vdofs;
    sfes_->GetElementVDofs(ie, vdofs);
    for (int i = 0; i < vdofs.Size(); i++) {
      // index in gf of element
      int n = vdofs[i];
      // TODO(garobed1): This check is causing issues in parallel
      // if (n >= Sdof_) {
      //   std::cout << " ERROR: problem with GetNE in external data interpolation " << n << " of " << Sdof_ << " dofs"
      //             << endl;
      //   exit(1);
      // }

      double xp[3];
      for (int d = 0; d < dim_; d++) {
        xp[d] = hcoords[n + d * Sdof_];
      }

      // int iCount = 0;
      double dist = 0.0;
      double wt = 0.0;
      double wt_tot = 0.0;
      double val_y[10];
      for (int is = 0; is < maxSpec; is++) val_y[is] = 0.0;

      // minimum distance in interpolant field
      double distMin = 1.0e12;
      for (int j = 0; j < nCountSpec; j++) {
        dist = sqrt((xp[0] - spec[j].x) * (xp[0] - spec[j].x) + (xp[1] - spec[j].y) * (xp[1] - spec[j].y) +
                    (xp[2] - spec[j].z) * (xp[2] - spec[j].z));
        distMin = std::min(distMin, dist);
      }

      // find second closest data pt
      double distMinSecond = 1.0e12;
      for (int j = 0; j < nCountSpec; j++) {
        dist = sqrt((xp[0] - spec[j].x) * (xp[0] - spec[j].x) + (xp[1] - spec[j].y) * (xp[1] - spec[j].y) +
                    (xp[2] - spec[j].z) * (xp[2] - spec[j].z));
        if (dist > distMin) {
          distMinSecond = std::min(distMinSecond, dist);
        }
      }

      // radius for Gaussian interpolation
      radius_spec = distMinSecond;

      for (int j = 0; j < nCountSpec; j++) {
        dist = sqrt((xp[0] - spec[j].x) * (xp[0] - spec[j].x) + (xp[1] - spec[j].y) * (xp[1] - spec[j].y) +
                    (xp[2] - spec[j].z) * (xp[2] - spec[j].z));

        // gaussian interpolation
        if (dist <= 1.5 * radius_spec) {
          wt = exp(-(dist * dist) / (radius_spec * radius_spec));
          wt_tot += wt;

          for (int is = 0; is < nSpec_; is++) {
            val_y[is] = val_y[is] + wt * spec[j].yn[is];
          }
        }
      }
      if (wt_tot > 0.0) {
        double acc = 0.0;
        for (int is = 0.0; is < nSpec_; is++) {
          Yfulldata[n + is * Sdof_] = val_y[is] / wt_tot;
          // if (Yfulldata[n + is * Sdof_] < 0.0) {
          // if (rank0_) std::cout << is << " " << Yfulldata[n + is * Sdof_] << endl;
          // }
          // HACK: Force normalize the fractions
          acc += Yfulldata[n + is * Sdof_];
        }
        for (int is = 0.0; is < nSpec_; is++) {
          Yfulldata[n + is * Sdof_] /= acc;
        }
      } else {
        for (int is = 0.0; is < nSpec_; is++) {
          Yfulldata[n + is * Sdof_] = 0.0;
        }
        Yfulldata[n + (nSpec_ - 1) * Sdof_] = 1.0;
      }
    }
  }
}

void GaussianInterpExtData::setFieldTurbVisc() {
  ParGridFunction coordsDof(vfes_);
  pmesh_->GetNodes(coordsDof);
  // now repeat for the turb field data
  // TODO(garobed1): no support for 3D
  double* NuTdata = nut_gf_.HostReadWrite();
  double* hcoords = coordsDof.HostReadWrite();

  struct turb_profile {
    double x, y, z, nut;
  };

  string fnameturbBase;
  std::string basepathturb("./inputs/");
  fnameturbBase = (basepathturb + fname_turb_);
  const char* fnameturbRead = fnameturbBase.c_str();
  int nCountTurb = 0;

  // find size
  if (rank0_) {
    std::cout << " Attempting to open turb file for counting... " << fnameturbRead << " ";

    FILE* inlet_file;
    if ((inlet_file = fopen(fnameturbRead, "r"))) {
      std::cout << " ...and open" << endl;
      fflush(stdout);
    } else {
      std::cout << " ...CANNOT OPEN FILE" << endl;
      fflush(stdout);
    }

    int ch = 0;
    for (ch = getc(inlet_file); ch != EOF; ch = getc(inlet_file)) {
      if (ch == '\n') {
        nCountTurb++;
      }
    }
    fclose(inlet_file);
    std::cout << " final external data line count: " << nCountTurb << endl;
    fflush(stdout);
  }

  MPI_Bcast(&nCountTurb, 1, MPI_INT, 0, tpsP_->getTPSCommWorld());

  struct turb_profile turb[nCountTurb];

  // mean output from plane interpolation
  // 0) x, 1) y, 3) nut
  // TODO(garobed1): z not provided

  // open, read data
  if (rank0_) {
    ifstream file;
    file.open(fnameturbRead);

    string line;
    getline(file, line);
    int nLines = 0;
    while (getline(file, line)) {
      stringstream sline(line);
      int entry = 0;
      while (sline.good()) {
        string substr;
        getline(sline, substr, ',');  // csv delimited
        double buffer = std::stod(substr);
        entry++;

        // using the current format, SHOULD CHANGE
        if (entry == 1) {
          turb[nLines].x = buffer;
        } else if (entry == 2) {
          turb[nLines].y = buffer;
        } else if (entry == 3) {
          turb[nLines].nut = buffer * v_fac_;
        }
      }
      turb[nLines].z = 0.0;

      nLines++;
    }
    file.close();
  }

  // broadcast data
  MPI_Bcast(&turb, nCountTurb * 4, MPI_DOUBLE, 0, tpsP_->getTPSCommWorld());
  if (rank0_) {
    std::cout << " communicated turb data" << endl;
    fflush(stdout);
  }

  // bool search = true;
  double radius_turb = 1.0;

  // now all interior points for nu_t
  for (int ie = 0; ie < pmesh_->GetNE(); ie++) {
    Array<int> vdofs;
    sfes_->GetElementVDofs(ie, vdofs);
    for (int i = 0; i < vdofs.Size(); i++) {
      // index in gf of element
      int n = vdofs[i];
      // TODO(garobed1): This check is causing issues in parallel
      // if (n >= Sdof_) {
      //   std::cout << " ERROR: problem with GetNE in external data interpolation " << n << " of " << Sdof_ << " dofs"
      //             << endl;
      //   exit(1);
      // }

      double xp[3];
      for (int d = 0; d < dim_; d++) {
        xp[d] = hcoords[n + d * Sdof_];
      }

      // int iCount = 0;
      double dist = 0.0;
      double wt = 0.0;
      double wt_tot = 0.0;
      double val_nu_T = 0.0;

      // minimum distance in interpolant field
      double distMin = 1.0e12;
      for (int j = 0; j < nCountTurb; j++) {
        dist = sqrt((xp[0] - turb[j].x) * (xp[0] - turb[j].x) + (xp[1] - turb[j].y) * (xp[1] - turb[j].y) +
                    (xp[2] - turb[j].z) * (xp[2] - turb[j].z));
        distMin = std::min(distMin, dist);
      }

      // find second closest data pt
      double distMinSecond = 1.0e12;
      for (int j = 0; j < nCountTurb; j++) {
        dist = sqrt((xp[0] - turb[j].x) * (xp[0] - turb[j].x) + (xp[1] - turb[j].y) * (xp[1] - turb[j].y) +
                    (xp[2] - turb[j].z) * (xp[2] - turb[j].z));
        if (dist > distMin) {
          distMinSecond = std::min(distMinSecond, dist);
        }
      }

      // radius for Gaussian interpolation
      radius_turb = distMinSecond;

      for (int j = 0; j < nCountTurb; j++) {
        dist = sqrt((xp[0] - turb[j].x) * (xp[0] - turb[j].x) + (xp[1] - turb[j].y) * (xp[1] - turb[j].y) +
                    (xp[2] - turb[j].z) * (xp[2] - turb[j].z));

        // gaussian interpolation
        if (dist <= 1.5 * radius_turb) {
          wt = exp(-(dist * dist) / (radius_turb * radius_turb));
          wt_tot += wt;
          val_nu_T = val_nu_T + wt * turb[j].nut;
        }
      }

      if (wt_tot > 0.0) {
        NuTdata[n] = val_nu_T / wt_tot;
      } else {
        NuTdata[n] = 0.0;
      }
    }
  }
}

void GaussianInterpExtData::setInletTurbScalars() {
  // repeat for tke inlet field data
  // TODO(garobed1): no support for 3D
  ParGridFunction coordsDof(vfes_);
  pmesh_->GetNodes(coordsDof);

  double* TKEdata = tke_gf_.HostReadWrite();
  double* V2data = v2_gf_.HostReadWrite();
  double* TDRdata = tdr_gf_.HostReadWrite();  
  double* hcoords = coordsDof.HostReadWrite();

  struct tke_profile {
    double x, y, z, tke, v2, tdr;
  };

  string fnametkeBase;
  std::string basepathtke("./inputs/");
  fnametkeBase = (basepathtke + fname_tke_);
  const char* fnametkeRead = fnametkeBase.c_str();
  int nCountTKE = 0;

  // find size
  if (rank0_) {
    std::cout << " Attempting to open zeta-f file for counting... " << fnametkeRead << " ";

    FILE* inlet_file;
    if ((inlet_file = fopen(fnametkeRead, "r"))) {
      std::cout << " ...and open" << endl;
      fflush(stdout);
    } else {
      std::cout << " ...CANNOT OPEN FILE" << endl;
      fflush(stdout);
    }

    int ch = 0;
    for (ch = getc(inlet_file); ch != EOF; ch = getc(inlet_file)) {
      if (ch == '\n') {
        nCountTKE++;
      }
    }
    fclose(inlet_file);
    std::cout << " final external data line count: " << nCountTKE << endl;
    fflush(stdout);
  }

  // broadcast size
  MPI_Bcast(&nCountTKE, 1, MPI_INT, 0, tpsP_->getTPSCommWorld());

  struct tke_profile tke_pr[nCountTKE];

  // mean output from plane interpolation
  // 0) x, 1) y, 3) nut
  // TODO(garobed1): z not provided

  // open, read data
  if (rank0_) {
    ifstream file;
    file.open(fnametkeRead);

    string line;
    getline(file, line);
    int nLines = 0;
    while (getline(file, line)) {
      stringstream sline(line);
      int entry = 0;
      while (sline.good()) {
        string substr;
        getline(sline, substr, ',');  // csv delimited
        double buffer = std::stod(substr);
        entry++;

        // using the current format
        if (entry == 1) {
          tke_pr[nLines].x = buffer;
        } else if (entry == 2) {
          tke_pr[nLines].y = buffer;
        } else if (entry == 3) {
          tke_pr[nLines].z = buffer;
        } else if (entry == 4) {
          tke_pr[nLines].tke = buffer; // * tke_bc_fac_;
        } else if (entry == 5) {
          tke_pr[nLines].v2 = buffer; // * tke_bc_fac_;
        } else if (entry == 6) {
          tke_pr[nLines].tdr = buffer;
        }
      }
      // tke_pr[nLines].z = 0.0;

      nLines++;
    }
    file.close();
  }

  // broadcast data
  // MPI_Bcast(&tke_pr, nCountTKE * 5, MPI_DOUBLE, 0, tpsP_->getTPSCommWorld());
  MPI_Bcast(&tke_pr, nCountTKE * 6, MPI_DOUBLE, 0, tpsP_->getTPSCommWorld());
  if (rank0_) {
    std::cout << " communicated tke data" << endl;
    fflush(stdout);
  }

  // bool search = true;
  double radius = 1.0;
  // now all boundary points for tke
  for (int be = 0; be < pmesh_->GetNBE(); be++) {
    Array<int> vdofs;
    sfes_->GetBdrElementVDofs(be, vdofs);
    for (int i = 0; i < vdofs.Size(); i++) {
      // index in gf of bndry element
      int n = vdofs[i];
      // TODO(garobed1): Same issue
      // if (n >= Sdof_) {
      //   std::cout << " ERROR: problem with GetNBE in external data interpolation " << n << " of " << Sdof_ << " dofs"
      //             << endl;
      //   exit(1);
      // }

      double xp[3];
      for (int d = 0; d < dim_; d++) {
        xp[d] = hcoords[n + d * Sdof_];
      }

      // int iCount = 0;
      double dist = 0.0;
      double wt = 0.0;
      double wt_tot = 0.0;
      double val_TKE = 0.0;
      double val_V2 = 0.0;
      double val_TDR = 0.0;      

      // minimum distance in interpolant field
      double distMin = 1.0e12;
      for (int j = 0; j < nCountTKE; j++) {
	
        // exclude points outside the domain
        // if (tke_pr[j].tke < 0.0 && tke_pr[j].v2 < 0.0) {
        //  continue;
        //}
	
        dist = (xp[0] - tke_pr[j].x) * (xp[0] - tke_pr[j].x) + (xp[1] - tke_pr[j].y) * (xp[1] - tke_pr[j].y);
        if (dim_ == 3) {
          dist += (xp[2] - tke_pr[j].z) * (xp[2] - tke_pr[j].z);
        }
        dist = std::sqrt(dist);
        distMin = std::min(distMin, dist);
      }

      // find second closest data pt
      double distMinSecond = 1.0e12;
      for (int j = 0; j < nCountTKE; j++) {
	
        // exclude points outside the domain
        if (tke_pr[j].tke < 0.0) {
          continue;
        }

        dist = (xp[0] - tke_pr[j].x) * (xp[0] - tke_pr[j].x) + (xp[1] - tke_pr[j].y) * (xp[1] - tke_pr[j].y);
        if (dim_ == 3) {
          dist += (xp[2] - tke_pr[j].z) * (xp[2] - tke_pr[j].z);
        }
        dist = std::sqrt(dist);
        if (dist > distMin) {
          distMinSecond = std::min(distMinSecond, dist);
        }
      }

      // radius for Gaussian interpolation
      radius = distMinSecond;

      for (int j = 0; j < nCountTKE; j++) {
	
        // exclude points outside the domain
        if (tke_pr[j].tke < 0.0 && tke_pr[j].v2 < 0.0) {
          continue;
	}

        dist = (xp[0] - tke_pr[j].x) * (xp[0] - tke_pr[j].x) + (xp[1] - tke_pr[j].y) * (xp[1] - tke_pr[j].y);
	if (dim_ == 3) {
         dist += (xp[2] - tke_pr[j].z) * (xp[2] - tke_pr[j].z);
        }
	dist = std::sqrt(dist);

        // gaussian interpolation
	/*
        if (dist <= 1.5 * radius) {
          wt = exp(-(dist * dist) / (radius * radius));
          wt_tot += wt;
          val_TKE = val_TKE + wt * tke_pr[j].tke;
          val_V2 = val_V2 + wt * tke_pr[j].v2;
          val_TDR = val_TDR + wt * tke_pr[j].tdr;	  
        }
	*/

        // nearest
        if (dist <= distMin) {
          wt_tot = 1.0;
          val_TKE = tke_pr[j].tke;
          val_V2 = tke_pr[j].v2;
          val_TDR = tke_pr[j].tdr;
        }
	
      }

      if (wt_tot > 0.0) {
        TKEdata[n] = val_TKE / wt_tot;
        V2data[n] = val_V2 / wt_tot;
        // V2data[n] = std::min(val_V2 / wt_tot, (2. / 3.) * TKEdata[n]);
        TDRdata[n] = val_TDR / wt_tot;	
      } else {
        TKEdata[n] = 0.0;
        V2data[n] = 0.0;
        TDRdata[n] = 0.0;	
      }
    }
  }
}

void GaussianInterpExtData::step() {
  // empty for now, use for any updates/modifications
  // during simulation e.g. ramping up with time
  // double *Tdata = temperature_gf_.HostReadWrite();

  /**/
  // NOTE: No stepping routines implemented for the turb interps yet, change this if any are implemented
  if (!isInterpInlet_) {
    return;
  }

  double* Udata = velocity_gf_.HostReadWrite();
  double* U0 = vel0_gf_.HostReadWrite();
  double* Thdata = swirl_gf_.HostReadWrite();
  double* Th0 = swirl0_gf_.HostReadWrite();

  // only addressing velocity for now and assume ic is zero
  for (int eq = 0; eq < dim_; eq++) {
    for (int i = 0; i < Sdof_; i++) {
      // double diff = Udata[i + eq * Sdof_] - U0[i + eq * Sdof_];
      // if (abs(diff) > 0.0) {
      //   printf("Udata changed %i, %i, %f, %f \n", eq, i, Udata[i + eq * Sdof_], U0[i + eq * Sdof_]);
      // }
      Udata[i + eq * Sdof_] = U0[i + eq * Sdof_] * std::min(double(coeff_.nStep) / double(rampSteps_), 1.0);
    }
  }
  if (axisym_) {
    for (int i = 0; i < Sdof_; i++) {
      // double diff = Thdata[i] - Th0[i];
      // if (abs(diff) > 0.0) {
      //   printf("Thdata changed %i, %f, %f \n", i, Thdata[i] , Th0[i]);
      // }
      Thdata[i] = Th0[i] * std::min(double(coeff_.nStep) / double(rampSteps_), 1.0);
    }
  }
  /**/
  
}
