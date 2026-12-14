// Optima is a C++ library for solving linear and non-linear constrained optimization problems.
//
// Copyright © 2020-2024 Allan Leal
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <http://www.gnu.org/licenses/>.

#pragma once

// Optima includes
#include <Optima/Index.hpp>
#include <Optima/Matrix.hpp>
#include <functional>

// Marks an Optima build that has LinearSolverOptions::lu_partial_min_size.
#define OPTIMA_LU_PARTIAL_PIVOT 1

namespace Optima {

/// Used to describe the possible methods for solving the linear problems.
enum class LinearSolverMethod
{
    /// This method solves the linear problem without any simplification.
    /// This method solves the linear problem by applying a full-pivoting LU
    /// decomposition to the master matrix of dimension
    /// \eq{(n_x+n_p+n_w)\times(n_x+n_p+n_w)}. This method can be faster than
    /// the other methods for problems with small dimensions and when \eq{n_x}
    /// is not too larger than \eq{n_w}. @note This method takes no advantage
    /// of the particular structure of the master matrix.
    Fullspace,

    /// This method reduces the dimension of the linear problem from \eq{n_x+n_p+n_w} to \eq{n_x+n_p-n_w}.
    /// This method reduces the linear problem of dimension \eq{n_x+n_p+n_w} to
    /// an equivalent one of dimension \eq{n_x+n_p-n_w}, where \eq{n_x \times
    /// n_x} is the dimension of the Hessian matrix \eq{H_{xx}} and \eq{n_w
    /// \times n_x} is the dimension of the matrix \eq{W_x}. This method is
    /// suitable when matrix \eq{H_{xx}} in the linear problem is dense and \eq{W_x}
    /// has relatively many rows to sufficiently decrease the size of the
    /// linear system.
    Nullspace,

    /// This method reduces the dimension of the linear problem from \eq{n_x+n_p+n_w} to \eq{m}.
    /// This method reduces the linear problem of dimension \eq{n_x+n_p+n_w} to
    /// an equivalent one of dimension \eq{nw}, where these dimensions are
    /// related to the dimensions of the Hessian matrix \eq{H_{xx}}, \eq{n_x \times
    /// n_x}, and matrix \eq{W_x}, \eq{n_w \times n_x}.
    /// @warning This method should only be used when the Hessian matrix is diagonal.
    Rangespace,

    /// This method uses the Hessian in the form Hxx = diag(D) + U*C*tr(V), with a small number of columns in U and V.
    /// The caller writes U, C and V in lowRankHessian() with each Hessian. The method eliminates the variables with a
    /// large diagonal and solves one small system for the other variables, the multipliers and t = C*tr(V)*x. Without
    /// valid factors, or with non-finite numbers, it uses the Nullspace method.
    RangespaceLowRank,
};

/// The factors of the Hessian for LinearSolverMethod::RangespaceLowRank: Hxx = diag(D) + U*C*tr(V).
struct LowRankHessian
{
    Matrix U;                      ///< The nx-by-k matrix U.
    Matrix C;                      ///< The k-by-k matrix C (diagonal in practice).
    Matrix V;                      ///< The nx-by-k matrix V; empty means V = U.
    Vector Hdiag;                  ///< The diagonal of the Hxx the factors belong to; another diagonal means stale factors.
    bool active = false;           ///< True if U, C, V and Hdiag are set for the current Hessian.
    bool enabled = false;          ///< True while the caller writes factors with each Hessian.
    long nUsed = 0;                ///< The decompositions solved with the factors.
    long nStale = 0;               ///< The decompositions solved with the Nullspace method because the factors did not fit.
    long nNonFinite = 0;           ///< The decompositions solved with the Nullspace method because of non-finite numbers.
    bool hssDiagOnly = false;      ///< Not used. Kept so that the layout of this struct stays the same.
    std::function<void()> fillHss; ///< Not used. Kept so that the layout of this struct stays the same.
    bool check = false;            ///< True to compare each step with the Nullspace method (for testing).
    double checkerr = 0;           ///< The largest relative difference found by the check.
    long ncheck = 0;               ///< The number of checked steps.
    long nDenseFix = 0;            ///< The steps taken from the Nullspace method because the low-rank step left a large residual.
};

/// The low-rank part of the Hessian of the current thread.
auto lowRankHessian() -> LowRankHessian&;

/// Used to specify the options for the solution of linear problems.
/// @see LinearSolverSolver
struct LinearSolverOptions
{
    /// The method for solving the linear problems.
    LinearSolverMethod method = LinearSolverMethod::Nullspace;

    /// Nullspace method: a matrix of at least this size is factorised with partial pivoting, and only a step
    /// that would drop an equation is redone with full pivoting. 0 = always full pivoting.
    Index lu_partial_min_size = 0;
};

} // namespace Optima
