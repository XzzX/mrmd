// Copyright 2024 Sebastian Eibl
// Copyright 2026 Julian Friedrich Hille
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <concepts>

#include "assert/assert.hpp"
#include "data/Atoms.hpp"
#include "data/MultiHistogram.hpp"
#include "data/Subdomain.hpp"
#include "datatypes.hpp"
#include "util/interpolation.hpp"
#include "weighting_function/Slab.hpp"

namespace mrmd
{
namespace action
{
/**
 * @brief High-level interface for calculating and applying the one-body thermodynamic force of
 * AdResS.
 *
 * @reference{Thermodynamic force,10.1103/PhysRevLett.108.170602}
 */
class ThermodynamicForce
{
private:
    data::MultiHistogram force_;
    const std::vector<real_t> targetDensity_;
    const std::vector<real_t> thermodynamicForceModulation_;
    idx_t numTypes_;

    ScalarView forceFactor_;  ///< precalculated prefactor for force calculation
    bool enforceSymmetry_ = false;
    bool usePeriodicity_ = false;

public:
    inline auto getForce() const { return force_; }
    inline auto getForce(const idx_t& typeId) const
    {
        assert(typeId < numTypes_);
        assert(typeId >= 0);
        return Kokkos::subview(force_.data, Kokkos::ALL(), typeId);
    }
    inline void setForce(const MultiView& forces) const { Kokkos::deep_copy(force_.data, forces); }

    void update(const data::MultiHistogram& densityProfile,
                const real_t& smoothingSigma,
                const real_t& smoothingIntensity);
    void apply(const data::Atoms& atoms) const;

    template <OnePositionPredicate Pred>
    void apply_if(const data::Atoms& atoms, const Pred& pred) const;

    template <OneCoordinatePredicate Pred>
    void update_if(const data::MultiHistogram& densityProfile,
                   const real_t& smoothingSigma,
                   const real_t& smoothingIntensity,
                   const Pred& pred);

    template <OnePositionPredicate Pred>
    void applyInterpolated_if(const data::Atoms& atoms, const Pred& pred) const;

    std::vector<real_t> getMuLeft() const;
    std::vector<real_t> getMuRight() const;

    ThermodynamicForce(const std::vector<real_t>& targetDensity,
                       const data::Subdomain& subdomain,
                       const real_t& requestedBinWidth,
                       const std::vector<real_t>& thermodynamicForceModulation,
                       const bool enforceSymmetry = false,
                       const bool usePeriodicity = false);

    ThermodynamicForce(const real_t targetDensity,
                       const data::Subdomain& subdomain,
                       const real_t& requestedBinWidth,
                       const real_t thermodynamicForceModulation,
                       const bool enforceSymmetry = false,
                       const bool usePeriodicity = false);
};

template <OnePositionPredicate Pred>
void ThermodynamicForce::apply_if(const data::Atoms& atoms, const Pred& pred) const
{
    auto atomsPos = atoms.getPos();
    auto atomsForce = atoms.getForce();
    auto atomsType = atoms.getType();

    auto forceHistogram = force_;  // avoid capturing this pointer

    auto policy = Kokkos::RangePolicy<>(0, atoms.numLocalAtoms);
    auto kernel = KOKKOS_LAMBDA(const idx_t idx)
    {
        auto xPos = atomsPos(idx, 0);
        if (!pred(atomsPos(idx, 0), atomsPos(idx, 1), atomsPos(idx, 2))) return;
        auto bin = forceHistogram.getBin(xPos);
        if (bin != -1)
        {
            MRMD_DEVICE_ASSERT_LESS(atomsType(idx), forceHistogram.numHistograms);
            MRMD_DEVICE_ASSERT(!std::isnan(forceHistogram.data(bin, atomsType(idx))));
            atomsForce(idx, 0) += forceHistogram.data(bin, atomsType(idx));
        }
    };
    Kokkos::parallel_for("ThermodynamicForce::apply_if", policy, kernel);
    Kokkos::fence();
}

template <OneCoordinatePredicate Pred>
void ThermodynamicForce::update_if(const data::MultiHistogram& densityProfileArg,
                                   const real_t& smoothingSigma,
                                   const real_t& smoothingIntensity,
                                   const Pred& pred)
{
    MRMD_HOST_CHECK_EQUAL(force_.numBins,
                          densityProfileArg.numBins,
                          "force and density profile must have the same number of bins");
    MRMD_HOST_CHECK_EQUAL(force_.numHistograms,
                          densityProfileArg.numHistograms,
                          "force and density profile must have the same number of histograms");
    MRMD_HOST_CHECK_FLOAT_EQUAL(force_.binSize,
                                densityProfileArg.binSize,
                                "bin sizes of force and density profile must match");

    data::MultiHistogram densityProfile("densityProfile", densityProfileArg);

    if (enforceSymmetry_)
    {
        densityProfile.makeSymmetric();
    }

    auto smoothedDensityProfile =
        data::smoothen(densityProfile, smoothingSigma, smoothingIntensity, usePeriodicity_);
    auto smoothedDensityGradient = data::gradient(smoothedDensityProfile, usePeriodicity_);
    smoothedDensityGradient.scale(forceFactor_);
    data::replace_if_bin_position(
        smoothedDensityGradient, KOKKOS_LAMBDA(const real_t x) { return !pred(x); }, 0_r);

    force_ -= smoothedDensityGradient;
}

template <OnePositionPredicate Pred>
void ThermodynamicForce::applyInterpolated_if(const data::Atoms& atoms, const Pred& pred) const
{
    auto atomsPos = atoms.getPos();
    auto atomsForce = atoms.getForce();
    auto atomsType = atoms.getType();

    auto forceHistogram = force_;  // avoid capturing this pointer

    auto policy = Kokkos::RangePolicy<>(0, atoms.numLocalAtoms);
    auto kernel = KOKKOS_LAMBDA(const idx_t idx)
    {
        auto xPos = atomsPos(idx, 0);
        if (!pred(atomsPos(idx, 0), atomsPos(idx, 1), atomsPos(idx, 2))) return;
        auto bin = forceHistogram.getBin(xPos);

        if (bin != -1)
        {
            auto atomType = atomsType(idx);
            MRMD_DEVICE_ASSERT_LESS(atomType, forceHistogram.numHistograms);

            // centered interpolation: switch neighboring bins at the bin center
            auto binStart = forceHistogram.min + real_c(bin) * forceHistogram.binSize;
            auto fracInBin = (xPos - binStart) * forceHistogram.inverseBinSize;

            idx_t leftBinIdx;
            idx_t rightBinIdx;
            real_t factor;

            if (fracInBin < 0.5_r)
            {
                leftBinIdx = bin - 1;
                rightBinIdx = bin;
                factor = fracInBin + 0.5_r;
            }
            else
            {
                leftBinIdx = bin;
                rightBinIdx = bin + 1;
                factor = fracInBin - 0.5_r;
            }

            // interpolate if both neighbors are valid, otherwise clamp to the current bin
            if (leftBinIdx >= 0 && rightBinIdx < forceHistogram.numBins)
            {
                auto inputLeft = forceHistogram.data(leftBinIdx, atomType);
                auto inputRight = forceHistogram.data(rightBinIdx, atomType);
                MRMD_DEVICE_ASSERT(!std::isnan(inputLeft));
                MRMD_DEVICE_ASSERT(!std::isnan(inputRight));

                atomsForce(idx, 0) += util::lerp(inputLeft, inputRight, factor);
            }
            else
            {
                auto input = forceHistogram.data(bin, atomType);
                MRMD_DEVICE_ASSERT(!std::isnan(input));
                atomsForce(idx, 0) += input;
            }
        }
    };
    Kokkos::parallel_for("ThermodynamicForce::applyInterpolated_if", policy, kernel);
    Kokkos::fence();
}

}  // namespace action
}  // namespace mrmd