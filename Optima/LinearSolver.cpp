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
// GNU General Public License for more Mbar.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <http://www.gnu.org/licenses/>.

#include "LinearSolver.hpp"

// Optima includes
#include <Optima/Canonicalizer.hpp>
#include <Optima/Exception.hpp>
#include <Optima/LinearSolverFullspace.hpp>
#include <Optima/LinearSolverNullspace.hpp>
#include <Optima/LinearSolverRangespace.hpp>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace Optima {

auto lowRankHessian() -> LowRankHessian&
{
    static thread_local LowRankHessian lr;
    return lr;
}

namespace {
// OPTIMA_LOWRANK_CHECK=1 compares each low-rank step with the nullspace method on the dense Hessian and prints the
// steps that differ by more than 1e-8 (relative) to stderr. For testing only.
bool lowRankCheckEnv() { static const bool v = std::getenv("OPTIMA_LOWRANK_CHECK") != nullptr; return v; }
// The number of refinement passes on the residual of the whole system.
constexpr int kLowRankRefine = 2;
// A low-rank step whose residual is more than this many times the right-hand side (a zero step leaves the right-hand
// side itself) is not a usable step: it is solved again with the Nullspace method, and the step with the smaller residual
// is kept. Large cancelling entries (a vanishing phase) cause it.
constexpr double kLowRankDenseTol = 100.0;
}

struct LinearSolver::Impl
{
    LinearSolverOptions options; ///< The options for the linear solver.

    LinearSolverRangespace rangespace; ///< The linear solver based on a rangespace algorithm.
    LinearSolverNullspace nullspace;   ///< The linear solver based on a nullspace algorithm.
    LinearSolverFullspace fullspace;   ///< The linear solver based on a fullspace algorithm.

    Vector x; ///< The auxiliary solution vector x.
    Vector p; ///< The auxiliary solution vector p.
    Vector w; ///< The auxiliary solution vector w.

    Vector wbar; ///< The auxiliary solution vector w' = (w'bs, w'bu, w'bl).

    Vector ax; ///< The auxiliary solution vector ax.
    Vector aw; ///< The auxiliary solution vector aw.

    // Low-rank correction (RangespaceLowRank): K = K0 + E*C*tr(E), with E = [Us; 0] on the stable rows.
    bool lrOn = false;          ///< True if the correction is used for the current decomposition.
    Matrix Us;                  ///< The rows js of U.
    Matrix Vs;                  ///< The rows js of V (or of U).
    Matrix Cl;                  ///< The matrix C.
    Matrix Hfull;               ///< The dense Hss for the check.
    Vector yv;                  ///< Workspace.
    // Diagonal KKT solve: H = diag(D) on the stable variables, A = [I S], np = 0.
    Vector Dd;                  ///< The diagonal of Hss.
    std::vector<Index> iE, iI;  ///< The explicit and implicit stable variables.
    Matrix Mdk;                 ///< The matrix [diag(D_I) tr(A_I); A_I -G].
    Eigen::PartialPivLU<Matrix> Mlu;
    Vector Msc;                 ///< The symmetric scaling of Mdk. ///< Its LU.
    bool diagFallback = false;  ///< True if np > 0: the fullspace method is used for K0.
    bool useDense = false;      ///< True if the factors do not fit this Hessian: the nullspace method is used.

    Impl()
    {}

    auto solveCanonical(CanonicalMatrix Mc, CanonicalVectorView ac, CanonicalVectorRef uc) -> void
    {
        switch(options.method)
        {
        case LinearSolverMethod::Nullspace: nullspace.solve(Mc, ac, uc); break;
        case LinearSolverMethod::Rangespace: rangespace.solve(Mc, ac, uc); break;
        case LinearSolverMethod::RangespaceLowRank: solveLowRank(Mc, ac, uc); break;
        default: fullspace.solve(Mc, ac, uc); break;
        }
    }

    auto decompose(CanonicalMatrix Mc) -> void
    {
        const auto method = options.method;
        switch(method)
        {
        case LinearSolverMethod::Nullspace: nullspace.decompose(Mc); break;
        case LinearSolverMethod::Rangespace: rangespace.decompose(Mc); break;
        case LinearSolverMethod::RangespaceLowRank: decomposeLowRank(Mc); break;
        default: fullspace.decompose(Mc); break;
        }
    }

    // The column j of A = [I S] times v (dot product), and its addition to a vector.
    auto adot(CanonicalMatrix Mc, Index j, const Vector& v) const -> double
    {
        const Index nbs = Mc.dims.nbs;
        return j < nbs ? v[j] : Mc.Sbsns.col(j - nbs).dot(v);
    }

    // The bordered system for H = diag(D) + Us*C*tr(Vs) with t = C*tr(Vs)*x as extra unknowns (np = 0):
    //   D x + Us t + tr(A) w = ax,   A x = aw,   tr(Vs) x - inv(C) t = 0.
    // Explicit variables (D dominates their A column and low-rank entries) are eliminated; the implicit ones, the
    // multipliers w and t form one small system, scaled and factorised with partial pivoting.
    Index lrK = 0;              ///< The number of low-rank columns in the current decomposition.
    Matrix Cinv;                ///< The inverse of C.
    auto decomposeDiag(CanonicalMatrix Mc, const Vector& D) -> void
    {
        const auto dims = Mc.dims;
        const Index ns = dims.ns, nbs = dims.nbs, k = lrK;
        diagFallback = dims.np > 0;
        if(diagFallback) { fullspace.decompose(Mc); return; }
        Dd = D;
        // C is diagonal for the factors used here: its inverse is exact. (A rank-revealing LU would call the smaller
        // entries zero when they span many orders of magnitude, e.g. 1.8e-2 and 3e15.)
        if(k > 0)
        {
            const bool diagC = (Cl - Matrix(Cl.diagonal().asDiagonal())).cwiseAbs().maxCoeff() == 0.0;
            Cinv = diagC ? Matrix(Cl.diagonal().cwiseInverse().asDiagonal()) : Matrix(Cl.partialPivLu().inverse());
        }
        iE.clear(); iI.clear();
        for(Index j = 0; j < ns; ++j)
        {
            double amax = j < nbs ? 1.0 : Mc.Sbsns.col(j - nbs).lpNorm<Eigen::Infinity>();
            for(Index c = 0; c < k; ++c) amax = std::max({amax, std::abs(Us(j,c) * Cl(c,c)), std::abs(Vs(j,c) * Cl(c,c))});
            (std::abs(Dd[j]) >= std::max(amax, 1e-300) ? iE : iI).push_back(j);
        }
        const Index ni = iI.size(), m = nbs + k, t = ni + m;
        Mdk = zeros(t, t);
        // the columns g_j = [a_j; tr(Vs) row j] and h_j = [a_j; tr(Us) row j] of the explicit variables
        const Index ne = iE.size();
        Matrix Gm = zeros(m, ne), Hm = zeros(m, ne);
        for(Index q = 0; q < ne; ++q)
        {
            const Index j = iE[q];
            if(j < nbs) { Gm(j,q) = 1.0; Hm(j,q) = 1.0; }
            else { Gm.col(q).head(nbs) = Mc.Sbsns.col(j - nbs); Hm.col(q).head(nbs) = Mc.Sbsns.col(j - nbs); }
            if(k > 0) { Gm.col(q).tail(k) = Vs.row(j).transpose(); Hm.col(q).tail(k) = Us.row(j).transpose(); }
            Hm.col(q) /= Dd[j];
        }
        auto B = Mdk.bottomRightCorner(m, m);
        B.noalias() = -Gm * tr(Hm);
        if(k > 0) B.bottomRightCorner(k, k) -= Cinv;
        for(Index q = 0; q < ni; ++q)
        {
            const Index j = iI[q];
            Mdk(q,q) = Dd[j];
            if(j < nbs) { Mdk(q, ni + j) = 1.0; Mdk(ni + j, q) = 1.0; }
            else { const auto c = Mc.Sbsns.col(j - nbs); Mdk.block(q, ni, 1, nbs) = c.transpose(); Mdk.block(ni, q, nbs, 1) = c; }
            if(k > 0) { Mdk.block(q, ni + nbs, 1, k) = Us.row(j); Mdk.block(ni + nbs, q, k, 1) = Vs.row(j).transpose(); }
        }
        // symmetric scaling: each row and column by 1/sqrt of its largest entry
        Msc.resize(t);
        for(Index i = 0; i < t; ++i) { const double mx = Mdk.row(i).lpNorm<Eigen::Infinity>(); Msc[i] = mx > 0 ? 1.0 / std::sqrt(mx) : 1.0; }
        Mdk = Msc.asDiagonal() * Mdk * Msc.asDiagonal();
        Mlu.compute(Mdk);
    }

    // Solves the bordered system; only a.xs and a.wbs are used (np = 0).
    auto solveDiag(CanonicalMatrix Mc, CanonicalVectorView a, CanonicalVectorRef u) -> void
    {
        if(diagFallback) { fullspace.solve(Mc, a, u); return; }
        const Index nbs = Mc.dims.nbs, ni = iI.size(), k = lrK, m = nbs + k;
        Vector r = zeros(ni + m);
        auto rm = r.tail(m);
        rm.head(nbs) = a.wbs;
        for(Index j : iE)
        {
            const double f = a.xs[j] / Dd[j];
            if(j < nbs) rm[j] -= f; else rm.head(nbs).noalias() -= f * Mc.Sbsns.col(j - nbs);
            if(k > 0) rm.tail(k).noalias() -= f * Vs.row(j).transpose();
        }
        for(Index q = 0; q < ni; ++q) r[q] = a.xs[iI[q]];
        const Vector sol = Msc.cwiseProduct(Mlu.solve(Vector(Msc.cwiseProduct(r))));
        const Vector w = sol.segment(ni, nbs);
        for(Index q = 0; q < ni; ++q) u.xs[iI[q]] = sol[q];
        for(Index j : iE)
        {
            double v = a.xs[j] - adot(Mc, j, w);
            if(k > 0) v -= Us.row(j).dot(sol.tail(k));
            u.xs[j] = v / Dd[j];
        }
        u.wbs = w;
    }

    auto decomposeLowRank(CanonicalMatrix Mc) -> void
    {
        auto& lr = lowRankHessian();
        const auto dims = Mc.dims;
        const Index ns = dims.ns;
        Index k = 0;
        useDense = false;
        {
            // factors from the objective: they must belong to this Hessian (same diagonal), else the dense method
            // V may be empty (then V = U); a nonempty V or a C of another shape is not accepted
            const bool vEmpty = lr.V.size() == 0;
            const bool vFits = vEmpty || (lr.V.rows() == lr.U.rows() && lr.V.cols() == lr.U.cols());
            bool fits = lr.active && lr.U.rows() == dims.nx && lr.C.rows() == lr.U.cols() && lr.C.cols() == lr.U.cols()
                && vFits && lr.Hdiag.size() == dims.nx;
            for(Index i = 0; fits && i < ns; ++i) fits = lr.Hdiag[Mc.js[i]] == Mc.Hss(i,i);
            if(!fits) { useDense = true; lrOn = false; lr.nStale++; nullspace.decompose(Mc); return; }
            k = lr.U.cols();
            Us.resize(ns, k);
            const bool hasV = !vEmpty;
            Vs.resize(ns, k);
            for(Index i = 0; i < ns; ++i) { Us.row(i) = lr.U.row(Mc.js[i]); Vs.row(i) = hasV ? lr.V.row(Mc.js[i]) : lr.U.row(Mc.js[i]); }
            Cl = lr.C;
        }
        // D = diag(Hss) - diag(Us*C*tr(Vs)), so that Hss = diag(D) + Us*C*tr(Vs) also on the diagonal
        Vector D = Mc.Hss.diagonal();
        if(k > 0) D -= (Us * Cl).cwiseProduct(Vs).rowwise().sum();
        // a Hessian with non-finite entries (extreme trial states) goes to the dense method
        if(!D.allFinite() || (k > 0 && (!Us.allFinite() || !Vs.allFinite() || !Cl.allFinite())))
        { useDense = true; lrOn = false; lowRankHessian().nNonFinite++; nullspace.decompose(Mc); return; }
        lrK = k;
        lrOn = k > 0;
        decomposeDiag(Mc, D);
        if(!diagFallback && !Mdk.allFinite())
        { useDense = true; lrOn = false; lowRankHessian().nNonFinite++; nullspace.decompose(Mc); return; }
        if(useDense) return;
        lr.nUsed++;
    }

    // One solve with the factors of K = K0 + E*C*tr(F).
    auto solveOnce(CanonicalMatrix Mc, CanonicalVectorView ac, CanonicalVectorRef uc) -> void
    {
        solveDiag(Mc, ac, uc);
    }

    // The residual r = a - K u of the canonical system (np = 0): H x + tr(A) w = ax, A x = aw, A = [I S].
    auto residual(CanonicalMatrix Mc, CanonicalVectorView ac, const Vector& xs, const Vector& w, Vector& rx, Vector& rw) -> void
    {
        const Index nbs = Mc.dims.nbs, ns = Mc.dims.ns;
        const auto S = Mc.Sbsns;
        rx = ac.xs - Dd.cwiseProduct(xs);
        if(lrOn) rx.noalias() -= Us * (Cl * (tr(Vs) * xs));
        rx.head(nbs) -= w;
        rx.tail(ns - nbs).noalias() -= tr(S) * w;
        rw = ac.wbs - xs.head(nbs);
        rw.noalias() -= S * xs.tail(ns - nbs);
    }

    auto solveLowRank(CanonicalMatrix Mc, CanonicalVectorView ac, CanonicalVectorRef uc) -> void
    {
        if(useDense) { nullspace.solve(Mc, ac, uc); return; }
        solveOnce(Mc, ac, uc);
        if(!uc.xs.allFinite() || !uc.wbs.allFinite())
        {   // a non-finite step: this decomposition goes to the dense method
            useDense = true; lrOn = false; lowRankHessian().nNonFinite++;
            nullspace.decompose(Mc); nullspace.solve(Mc, ac, uc); return;
        }
        auto& lr = lowRankHessian();
        if(!diagFallback && kLowRankRefine > 0)
        {
            const auto dims = Mc.dims;
            Vector xs = uc.xs, w = uc.wbs, rx, rw;
            residual(Mc, ac, xs, w, rx, rw);
            auto rnorm = [&](const Vector& a, const Vector& b) { return std::max(a.lpNorm<Eigen::Infinity>(), b.lpNorm<Eigen::Infinity>()); };
            double rn = rnorm(rx, rw);
            Vector dv = zeros(dims.ns + dims.nu + dims.np + dims.nbs), av = zeros(dims.ns + dims.nu + dims.np + dims.nbs);
            for(int it = 0; it < kLowRankRefine && rn > 0; ++it)
            {
                CanonicalVectorRef ar(av, dims.ns, dims.nu, dims.np, dims.nbs);
                ar.xs = rx; ar.wbs = rw;
                CanonicalVectorRef dr(dv, dims.ns, dims.nu, dims.np, dims.nbs);
                solveOnce(Mc, CanonicalVectorView(ar), dr);
                const Vector xs2 = xs + dr.xs, w2 = w + dr.wbs;
                Vector rx2, rw2;
                residual(Mc, ac, xs2, w2, rx2, rw2);
                const double rn2 = rnorm(rx2, rw2);
                if(!(rn2 < rn)) break;
                xs = xs2; w = w2; rx = rx2; rw = rw2; rn = rn2;
            }
            uc.xs = xs; uc.wbs = w;
            const double bn = std::max(ac.xs.template lpNorm<Eigen::Infinity>(), ac.wbs.template lpNorm<Eigen::Infinity>());
            if(!(rn <= kLowRankDenseTol * bn))
            {
                // the same step from the Nullspace method on the dense Hss; keep the one with the smaller residual
                completeCanonicalHss(Mc);
                Hfull = Mc.Hss;
                CanonicalMatrix Md{Mc.dims, Hfull, Mc.Hsp, Mc.Vps, Mc.Vpp, Mc.Sbsns, Mc.Sbsp, Mc.Rbs, Mc.jb, Mc.jn, Mc.js, Mc.ju};
                nullspace.decompose(Md);
                yv = zeros(dims.ns + dims.nu + dims.np + dims.nbs);
                CanonicalVectorRef yr(yv, dims.ns, dims.nu, dims.np, dims.nbs);
                nullspace.solve(Md, ac, yr);
                Vector r3x, r3w;
                residual(Mc, ac, Vector(yr.xs), Vector(yr.wbs), r3x, r3w);
                const double rd = rnorm(r3x, r3w);
                if(lowRankCheckEnv())
                    std::fprintf(stderr, "LOWRANK-DENSEFIX rn=%.3e rd=%.3e bn=%.3e k=%ld ns=%ld\n", rn, rd, bn, (long)Us.cols(), (long)dims.ns);
                if(yr.xs.allFinite() && yr.wbs.allFinite() && rd < rn)
                {
                    uc.xs = yr.xs; uc.wbs = yr.wbs;
                    lr.nDenseFix++;
                }
            }
        }
        if(lr.check || lowRankCheckEnv())
        {
            // the same step from the nullspace method on the dense Hss
            const auto dims = Mc.dims;
            completeCanonicalHss(Mc);   // the check can be switched on after the canonical form was made
            Hfull = Mc.Hss;   // the true Hessian
            CanonicalMatrix Md{Mc.dims, Hfull, Mc.Hsp, Mc.Vps, Mc.Vpp, Mc.Sbsns, Mc.Sbsp, Mc.Rbs, Mc.jb, Mc.jn, Mc.js, Mc.ju};
            nullspace.decompose(Md);
            yv = zeros(dims.ns + dims.nu + dims.np + dims.nbs);
            CanonicalVectorRef yr(yv, dims.ns, dims.nu, dims.np, dims.nbs);
            nullspace.solve(Md, ac, yr);
            const double num = std::max({ (yr.xs - uc.xs).lpNorm<Eigen::Infinity>(), (yr.p - uc.p).template lpNorm<Eigen::Infinity>(), (yr.wbs - uc.wbs).lpNorm<Eigen::Infinity>() });
            const double den = std::max({ yr.xs.lpNorm<Eigen::Infinity>(), yr.p.template lpNorm<Eigen::Infinity>(), yr.wbs.lpNorm<Eigen::Infinity>(), 1e-300 });
            lr.checkerr = std::max(lr.checkerr, num / den);
            lr.ncheck++;
            static thread_local int nprint = 0;
            if(nprint < 12 && num / den > 1e-8 && !diagFallback)   // residual() is for np = 0 only
            {
                nprint++;
                Vector r1x, r1w, r2x, r2w;
                residual(Mc, ac, Vector(yr.xs), Vector(yr.wbs), r1x, r1w);
                residual(Mc, ac, Vector(uc.xs), Vector(uc.wbs), r2x, r2w);
                std::fprintf(stderr, "LOWRANK-CHECK relerr=%.3e k=%ld ns=%ld nbs=%ld residual nullspace=%.3e lowrank=%.3e\n",
                    num / den, (long)Us.cols(), (long)dims.ns, (long)dims.nbs,
                    std::max(r1x.lpNorm<Eigen::Infinity>(), r1w.lpNorm<Eigen::Infinity>()),
                    std::max(r2x.lpNorm<Eigen::Infinity>(), r2w.lpNorm<Eigen::Infinity>()));
            }
        }
    }

    auto solve(CanonicalMatrix Mc, MasterVectorView a, MasterVectorRef u) -> void
    {
        const auto dims = Mc.dims;
        const auto Rbs  = Mc.Rbs;
        const auto js   = Mc.js;
        const auto ju   = Mc.ju;

        const auto ns  = dims.ns;
        const auto nu  = dims.nu;
        const auto nbs = dims.nbs;
        const auto nns = dims.nns;

        ax.resize(dims.nx);
        auto as = ax.head(ns);
        auto au = ax.tail(nu);

        as.noalias() = a.x(js);
        au.noalias() = a.x(ju);

        aw.resize(dims.nw);
        auto awbs = aw.head(nbs);
        awbs = Rbs * a.w;

        const auto ap = a.p;

        solve(Mc, {as, au, ap, awbs}, u);
    }

    auto solve(CanonicalMatrix Mc, CanonicalVectorView a, MasterVectorRef u) -> void
    {
        const auto dims = Mc.dims;
        const auto Rbs  = Mc.Rbs;
        const auto js   = Mc.js;
        const auto ju   = Mc.ju;

        const auto ns  = dims.ns;
        const auto nu  = dims.nu;
        const auto nbs = dims.nbs;
        const auto nl  = dims.nl;

        p.resize(dims.np);
        x.resize(dims.nx);
        auto xs = x.head(ns);
        auto xu = x.tail(nu);

        wbar.resize(dims.nw);
        auto wbs = wbar.head(nbs);

        const auto as = a.xs;
        const auto au = a.xu;
        const auto ap = a.p;
        const auto awbs = a.wbs.head(nbs);

        solveCanonical(Mc, {as, au, ap, awbs}, {xs, xu, p, wbs});

        w.noalias() = tr(Rbs) * wbs;

        u.x(js) = xs;
        u.x(ju) = au;
        u.p = p;
        u.w = w;
    }
};

LinearSolver::LinearSolver()
: pimpl(new Impl())
{}

LinearSolver::LinearSolver(const LinearSolver& other)
: pimpl(new Impl(*other.pimpl))
{}

LinearSolver::~LinearSolver()
{}

auto LinearSolver::operator=(LinearSolver other) -> LinearSolver&
{
    pimpl = std::move(other.pimpl);
    return *this;
}

auto LinearSolver::setOptions(const LinearSolverOptions& options) -> void
{
    pimpl->options = options;
    pimpl->nullspace.setOptions(options);
}

auto LinearSolver::options() const -> const LinearSolverOptions&
{
    return pimpl->options;
}

auto LinearSolver::decompose(CanonicalMatrix Mc) -> void
{
    pimpl->decompose(Mc);
}

auto LinearSolver::solve(CanonicalMatrix Mc, MasterVectorView a, MasterVectorRef u) -> void
{
    pimpl->solve(Mc, a, u);
}

auto LinearSolver::solve(CanonicalMatrix Mc, CanonicalVectorView ac, MasterVectorRef u) -> void
{
    pimpl->solve(Mc, ac, u);
}

} // namespace Optima
