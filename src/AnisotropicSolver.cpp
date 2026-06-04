#include "AnisotropicSolver.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

using Triplet = Eigen::Triplet<double>;

AnisotropicSolver::AnisotropicSolver() {}

int AnisotropicSolver::idx(int i, int j) const {
    return j * gridSize_ + i;
}

int AnisotropicSolver::interiorIdx(int i, int j) const {
    return (j - 1) * N_ + (i - 1);
}

void AnisotropicSolver::setCoefficientType(CoefficientType type) {
    coeffType_ = type;
}


void AnisotropicSolver::setup(int N, TensorType type) {
    N_ = N;                  
    gridSize_ = N_ + 2;      
    h_ = 2.0 / static_cast<double>(N_);
    tau_ = h_ * h_;

    baseReady_ = false;
    splitReady_ = false;

    setTensor(type);
    buildGrid();

    const int total = gridSize_ * gridSize_;

    u_.assign(total, 0.0);
    uOld_.assign(total, 0.0);
    uOldInit_.assign(total, 0.0);
    uExactFinal_.assign(total, 0.0);
    bpq_.assign(total, std::array<double, 8>{});

    baseA_.resize(0,0);
    splitA_.resize(0,0);
}

void AnisotropicSolver::setTimeInterval(double tStart, double tEnd) {
    tStart_ = tStart;
    tEnd_ = tEnd;
}

void AnisotropicSolver::setSchemeType(SchemeType type) {
    schemeType_ = type;
}

void AnisotropicSolver::setTensor(TensorType type) {
    if (type == TensorType::D10) {
        alpha_ = 0.489794;
        gamma_ = -0.086213;
        beta_  = 0.016206;
    }
    else if (type == TensorType::D22_5) {
        alpha_ = 0.431191;
        gamma_ = -0.178191;
        beta_  = 0.074809;
    }
    else if (type == TensorType::D45) {
        alpha_ = 0.253;
        gamma_ = -0.252;
        beta_  = 0.253;
    }
    else if (type == TensorType::D5) {
        alpha_ = 0.5;
        gamma_ = -0.045;
        beta_  = 0.005;
    }

    detD_ = alpha_ * beta_ - gamma_ * gamma_;
    if (std::abs(detD_) < 1e-14) {
        throw std::runtime_error("Determinant D is too small.");
    }

    invD11_ = beta_ / detD_;
    invD12_ = -gamma_ / detD_;
    invD22_ = alpha_ / detD_;

    computeEigenData();
}

void AnisotropicSolver::buildGrid() {
    xs_.resize(gridSize_);
    ys_.resize(gridSize_);

    const double x0 = -1.0 - h_ / 2.0;
    const double y0 = -1.0 - h_ / 2.0;

    for (int i = 0; i < gridSize_; ++i) {
        xs_[i] = x0 + i * h_;
        //ys_[i] = y0 + i * h_;
        ys_[i] = -(y0 + i * h_);
    }
}

double AnisotropicSolver::exactSolution(double x, double y, double t) const {
    const double quad =
        invD11_ * x * x +
        2.0 * invD12_ * x * y +
        invD22_ * y * y;

    const double coeff = 1.0 / (4.0 * M_PI * t * std::sqrt(detD_));
    return coeff * std::exp(-quad / (4.0 * t));
}


void AnisotropicSolver::initializeU0() {
    const double t0 = tStart_;

    for (int j = 0; j < gridSize_; ++j) {
        for (int i = 0; i < gridSize_; ++i) {
            const int k = idx(i, j);
            uOld_[k] = exactSolution(xs_[i], ys_[j], t0);
        }
    }

    uOldInit_ = uOld_;
}

void AnisotropicSolver::computeBpq() {

    for (int k = 0; k < gridSize_ * gridSize_; ++k) {

        if (coeffType_ == CoefficientType::DCM) {

            bpq_[k][0] = beta_;          // N
            bpq_[k][1] = gamma_ / 2.0;  // NE
            bpq_[k][2] = alpha_;         // E
            bpq_[k][3] = -gamma_ / 2.0;  // SE
            bpq_[k][4] = beta_;          // S
            bpq_[k][5] = gamma_ / 2.0;  // SW
            bpq_[k][6] = alpha_;         // W
            bpq_[k][7] = -gamma_ / 2.0;  // NW
        }
        else {

            const double bEW = alpha_ + 2.0 * gamma_ * (w1_ - w2_);
            const double bNS = beta_  + 2.0 * gamma_ * (w1_ - w2_);
            const double bNE_SW = 2.0 * gamma_ * w2_;
            const double bSE_NW = -2.0 * gamma_ * w1_;

            bpq_[k][0] = bNS;      // N
            bpq_[k][1] = bNE_SW;   // NE
            bpq_[k][2] = bEW;      // E
            bpq_[k][3] = bSE_NW;   // SE
            bpq_[k][4] = bNS;      // S
            bpq_[k][5] = bNE_SW;   // SW
            bpq_[k][6] = bEW;      // W
            bpq_[k][7] = bSE_NW;   // NW
        }
    }
}



void AnisotropicSolver::run() {
    l2Err_ = 0.0;

    double t = tStart_;
    const double tEnd = tEnd_;

    while (t < tEnd - 1e-12) {
        double tNew = t + tau_;
        if (tNew > tEnd) tNew = tEnd;

        if (schemeType_ == SchemeType::Base) {
            singleTimeStepBase(tNew);
        }
        else if (schemeType_ == SchemeType::S1) {
            singleTimeStepS1(tNew);
        }
        else if (schemeType_ == SchemeType::S2) {
            singleTimeStepS2(tNew);
        }
        else {
            throw std::runtime_error("Unknown scheme type.");
        }

        double err_tn = 0.0;

        for (int j = 1; j <= N_; ++j) {
            for (int i = 1; i <= N_; ++i) {
                const int k = idx(i, j);
                const double uex = exactSolution(xs_[i], ys_[j], tNew);
                const double diff = uex - u_[k];
                err_tn += diff * diff;
            }
        }

        if (std::abs(tNew - tEnd) < 1e-12) {
            for (int j = 0; j < gridSize_; ++j) {
                for (int i = 0; i < gridSize_; ++i) {
                    uExactFinal_[idx(i, j)] = exactSolution(xs_[i], ys_[j], tNew);
                }
            }
        }

        l2Err_ += err_tn;
        uOld_ = u_;
        t = tNew;
    }

    l2Err_ = std::sqrt(tau_ * h_ * h_ * l2Err_);
}

void AnisotropicSolver::applyGhostDirichlet(std::vector<double>& u, double t) const {
    // lave a prave ghost stlpce
    for (int j = 1; j <= N_; ++j) {
        double y = ys_[j];

        // left ghost: u(0,j) = 2*g(-1,y,t) - u(1,j)
        u[idx(0, j)] = 2.0 * exactSolution(-1.0, y, t) - u[idx(1, j)];

        // right ghost: u(N+1,j) = 2*g(1,y,t) - u(N,j)
        u[idx(gridSize_ - 1, j)] =
            2.0 * exactSolution(1.0, y, t) - u[idx(gridSize_ - 2, j)];
    }

    // dolny a horny ghost riadok
    for (int i = 1; i <= N_; ++i) {
        double x = xs_[i];

        u[idx(i, 0)] = 2.0 * exactSolution(x, 1.0, t) - u[idx(i, 1)];

        u[idx(i, gridSize_ - 1)] = 2.0 * exactSolution(x, -1.0, t) - u[idx(i, gridSize_ - 2)];
    }

    // rohy - jednoducho nastav na exact boundary corner values

    u[idx(0, 0)] = exactSolution(-1.0, 1.0, t);
    u[idx(gridSize_ - 1, 0)] = exactSolution(1.0, 1.0, t);
    u[idx(0, gridSize_ - 1)] = exactSolution(-1.0, -1.0, t);   
    u[idx(gridSize_ - 1, gridSize_ - 1)] = exactSolution(1.0, -1.0, t);
}

double AnisotropicSolver::l2Error() const {
    return l2Err_;
}

void AnisotropicSolver::computeEigenData() {
    const double disc =
        std::sqrt((alpha_ - beta_) * (alpha_ - beta_) + 4.0 * gamma_ * gamma_);

    lambda1_ = 0.5 * (alpha_ + beta_ + disc);
    lambda2_ = 0.5 * (alpha_ + beta_ - disc);

    const double denom = lambda1_ + lambda2_; // = alpha + beta

    if (std::abs(denom) < 1e-14) {
        throw std::runtime_error("lambda1 + lambda2 is too small.");
    }

    w1_ = 0.5 * (lambda1_ / denom);
    w2_ = 0.5 * (lambda2_ / denom);

    if (std::abs(gamma_) < 1e-14) {
        theta_ = 0.0;
    } else {
        theta_ = std::atan((lambda1_ - alpha_) / gamma_);
    }
}

void AnisotropicSolver::splitBpq(
    std::vector<std::array<double, 8>>& bpqForw,
    std::vector<std::array<double, 8>>& bpqBack
) const {
    bpqForw.resize(gridSize_ * gridSize_);
    bpqBack.resize(gridSize_ * gridSize_);

    for (int k = 0; k < gridSize_ * gridSize_; ++k) {
        for (int m = 0; m < 8; ++m) {
            bpqForw[k][m] = std::max(0.0, bpq_[k][m]);
            bpqBack[k][m] = std::min(0.0, bpq_[k][m]);
        }
    }
}

void AnisotropicSolver::computeLocalMinMax(
    const std::vector<double>& u,
    std::vector<double>& uMin,
    std::vector<double>& uMax
) const {
    uMin.assign(gridSize_ * gridSize_, 0.0);
    uMax.assign(gridSize_ * gridSize_, 0.0);

    static const int di[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
    static const int dj[8] = {-1,-1, 0, 1, 1, 1, 0,-1 };

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int k = idx(i, j);

            double localMin = u[k];
            double localMax = u[k];

            for (int m = 0; m < 8; ++m) {
                const int q = idx(i + di[m], j + dj[m]);
                localMin = std::min(localMin, u[q]);
                localMax = std::max(localMax, u[q]);
            }

            uMin[k] = localMin;
            uMax[k] = localMax;
        }
    }
}

void AnisotropicSolver::computeThetaPointValues(
    const std::vector<double>& u,
    const std::vector<std::array<double, 8>>& bpqBack,
    double globalMin,
    double globalMax,
    std::vector<double>& thetaPlus,
    std::vector<double>& thetaMinus,
    const std::vector<double>* predictor
) const {
    const int total = gridSize_ * gridSize_;

    thetaPlus.assign(total, 1.0);
    thetaMinus.assign(total, 1.0);

    static const int di[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
    static const int dj[8] = {-1,-1, 0, 1, 1, 1, 0,-1 };

    const double h2 = h_ * h_;

    std::vector<bool> active(total, false);

    // S1: stabilizujeme vsade
    if (predictor == nullptr) {
        for (int j = 1; j <= N_; ++j) {
            for (int i = 1; i <= N_; ++i) {
                active[idx(i, j)] = true;
            }
        }
    }
    // S2: najdi problemove p a aktivuj aj vsetkych susedov q in N'(p)
    else {
        for (int j = 1; j <= N_; ++j) {
            for (int i = 1; i <= N_; ++i) {
                const int k = idx(i, j);
                const double predicted = (*predictor)[k];

                if (predicted > globalMax || predicted < globalMin) {
                    // samotny p
                    active[k] = true;

                    // susedia q in N'(p)
                    for (int m = 0; m < 8; ++m) {
                        const int qi = i + di[m];
                        const int qj = j + dj[m];

                        if (qi >= 1 && qi <= N_ && qj >= 1 && qj <= N_) {
                            active[idx(qi, qj)] = true;
                        }
                    }
                }
            }
        }
    }

    // Vypocitaj theta iba pre aktivne body, ostatne ostavaju theta = 1
    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int k = idx(i, j);

            if (!active[k]) {
                continue;
            }

            const double up = u[k];

            double npPlus = 0.0;
            double npMinus = 0.0;

            for (int m = 0; m < 8; ++m) {
                const int q = idx(i + di[m], j + dj[m]);
                const double uq = u[q];
                const double bBack = bpqBack[k][m];
                const double diff = up - uq;

                if (up > uq) {
                    npPlus += -bBack * diff;
                }
                else if (up < uq) {
                    npMinus += -bBack * diff;
                }
            }

            if (npPlus > 1e-14) {
                thetaPlus[k] = std::min(
                    1.0,
                    (globalMax - up) * h2 / (tau_ * npPlus)
                );
            }

            if (npMinus < -1e-14) {
                thetaMinus[k] = std::min(
                    1.0,
                    (globalMin - up) * h2 / (tau_ * npMinus)
                );
            }

            if (thetaPlus[k] < 0.0) thetaPlus[k] = 0.0;
            if (thetaMinus[k] < 0.0) thetaMinus[k] = 0.0;
        }
    }
}

double AnisotropicSolver::computeThetaPQ(
    double up,
    double uq,
    double thetaPPlus,
    double thetaPMinus,
    double thetaQPlus,
    double thetaQMinus
) const {
    if (up > uq) {
        return std::min(thetaPPlus, thetaQMinus);
    } else {
        return std::min(thetaPMinus, thetaQPlus);
    }
} 

void AnisotropicSolver::singleTimeStepS1(double tNew) {
    std::vector<std::array<double, 8>> bpqForw, bpqBack;
    splitBpq(bpqForw, bpqBack);

    solveSplitSystem(
    tNew,
    bpqForw,
    bpqBack,
    uOld_,
    u_,
    true,
    nullptr
);
}

void AnisotropicSolver::singleTimeStepS2(double tNew) {
    std::vector<std::array<double, 8>> bpqForw, bpqBack;
    splitBpq(bpqForw, bpqBack);

    // 1) predictor bez stabilizacie
    std::vector<double> uTilde;
    solveSplitSystem(
        tNew,
        bpqForw,
        bpqBack,
        uOld_,
        uTilde,
        false,
        nullptr
    );

    // 2) corrector: theta sa pocita podla predictor-a
    solveSplitSystem(
        tNew,
        bpqForw,
        bpqBack,
        uOld_,
        u_,
        true,
        &uTilde
    );
}

void AnisotropicSolver::detectTroubledPoints(
    const std::vector<double>& uTilde,
    const std::vector<double>& uMin,
    const std::vector<double>& uMax,
    std::vector<bool>& troubled
) const {
    troubled.assign(gridSize_ * gridSize_, false);

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            int k = idx(i, j);
            if (uTilde[k] > uMax[k] || uTilde[k] < uMin[k]) {
                troubled[k] = true;
            }
        }
    }
}

void AnisotropicSolver::computeInteriorGlobalMinMax(
    const std::vector<double>& u,
    double& uMin,
    double& uMax
) const {
    uMin = u[idx(1, 1)];
    uMax = uMin;

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const double val = u[idx(i, j)];
            if (val < uMin) uMin = val;
            if (val > uMax) uMax = val;
        }
    }
}

void AnisotropicSolver::singleTimeStepBase(double tNew) {
    const int systemSize = N_ * N_;

    Eigen::VectorXd b(systemSize);
    b.setZero();

    const double factor = tau_ / (h_ * h_);

    static const int di[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
    static const int dj[8] = {-1,-1, 0, 1, 1, 1, 0,-1 };

    // =========================
    // BUILD MATRIX ONLY ONCE
    // =========================
    if (!baseReady_) {
        std::vector<Triplet> trips;
        trips.reserve(systemSize * 9);

        for (int j = 1; j <= N_; ++j) {
            for (int i = 1; i <= N_; ++i) {
                const int fullK = idx(i, j);
                const int row = interiorIdx(i, j);

                const auto& c = bpq_[fullK];

                double sumB = 0.0;
                for (int m = 0; m < 8; ++m) sumB += c[m];

                trips.emplace_back(row, row, 1.0 + factor * sumB);

                for (int m = 0; m < 8; ++m) {
                    const int qi = i + di[m];
                    const int qj = j + dj[m];

                    const bool qIsBoundary =
                        (qi == 0 || qj == 0 ||
                         qi == gridSize_ - 1 || qj == gridSize_ - 1);

                    if (!qIsBoundary) {
                        const int col = interiorIdx(qi, qj);
                        trips.emplace_back(row, col, -factor * c[m]);
                    }
                }
            }
        }

        baseA_.resize(systemSize, systemSize);
        baseA_.setFromTriplets(trips.begin(), trips.end());
        baseA_.makeCompressed();

        baseSolver_.analyzePattern(baseA_);
        baseSolver_.factorize(baseA_);

        if (baseSolver_.info() != Eigen::Success)
            throw std::runtime_error("Base factorization failed.");

        baseReady_ = true;
    }

    // =========================
    // RHS (KAŽDÝ KROK)
    // =========================
    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int fullK = idx(i, j);
            const int row = interiorIdx(i, j);

            const auto& c = bpq_[fullK];

            b(row) = uOld_[fullK];

            for (int m = 0; m < 8; ++m) {
                const int qi = i + di[m];
                const int qj = j + dj[m];

                const bool qIsBoundary =
                    (qi == 0 || qj == 0 ||
                     qi == gridSize_ - 1 || qj == gridSize_ - 1);

                if (qIsBoundary) {
                    b(row) += factor * c[m] *
                        exactSolution(xs_[qi], ys_[qj], tNew);
                }
            }
        }
    }

    Eigen::VectorXd x = baseSolver_.solve(b);

    // zapis
    for (int j = 1; j <= N_; ++j)
        for (int i = 1; i <= N_; ++i)
            u_[idx(i,j)] = x(interiorIdx(i,j));

    // boundary
    for (int j = 0; j < gridSize_; ++j)
        for (int i = 0; i < gridSize_; ++i)
            if (i==0 || j==0 || i==gridSize_-1 || j==gridSize_-1)
                u_[idx(i,j)] = exactSolution(xs_[i], ys_[j], tNew);
}

void AnisotropicSolver::solveSplitSystem(
    double tNew,
    const std::vector<std::array<double, 8>>& bpqForw,
    const std::vector<std::array<double, 8>>& bpqBack,
    const std::vector<double>& uPrev,
    std::vector<double>& uNext,
    bool useLimiter,
    const std::vector<double>* predictor
){
    const int systemSize = N_ * N_;

    Eigen::VectorXd b(systemSize);
    b.setZero();

    const double factor = tau_ / (h_ * h_);

    std::vector<double> thetaPlus, thetaMinus;

    if (useLimiter) {
        double globalMin, globalMax;
        computeInteriorGlobalMinMax(uPrev, globalMin, globalMax);

        computeThetaPointValues(
            uPrev, bpqBack,
            globalMin, globalMax,
            thetaPlus, thetaMinus,
            predictor
        );
    }

    static const int di[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
    static const int dj[8] = {-1,-1, 0, 1, 1, 1, 0,-1 };

    // =========================
    // BUILD MATRIX ONCE
    // =========================
    if (!splitReady_) {
        std::vector<Triplet> trips;
        trips.reserve(systemSize * 9);

        for (int j = 1; j <= N_; ++j) {
            for (int i = 1; i <= N_; ++i) {
                const int k = idx(i, j);
                const int row = interiorIdx(i, j);

                double sumForw = 0.0;

                for (int m = 0; m < 8; ++m) {
                    const int qi = i + di[m];
                    const int qj = j + dj[m];

                    const bool boundary =
                        (qi==0 || qj==0 ||
                         qi==gridSize_-1 || qj==gridSize_-1);

                    double bForw = bpqForw[k][m];
                    sumForw += bForw;

                    if (!boundary) {
                        trips.emplace_back(
                            row,
                            interiorIdx(qi,qj),
                            -factor * bForw
                        );
                    }
                }

                trips.emplace_back(row, row, 1.0 + factor * sumForw);
            }
        }

        splitA_.resize(systemSize, systemSize);
        splitA_.setFromTriplets(trips.begin(), trips.end());
        splitA_.makeCompressed();

        splitSolver_.analyzePattern(splitA_);
        splitSolver_.factorize(splitA_);

        if (splitSolver_.info() != Eigen::Success)
            throw std::runtime_error("Split factorization failed.");

        splitReady_ = true;
    }

    // =========================
    // RHS (KAŽDÝ KROK)
    // =========================
    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int k = idx(i, j);
            const int row = interiorIdx(i, j);

            double rhsExplicit = 0.0;

            for (int m = 0; m < 8; ++m) {
                const int qi = i + di[m];
                const int qj = j + dj[m];
                const int q = idx(qi, qj);

                const bool boundary =
                    (qi==0 || qj==0 ||
                     qi==gridSize_-1 || qj==gridSize_-1);

                double bForw = bpqForw[k][m];
                double bBack = bpqBack[k][m];

                if (useLimiter) {
                    double theta = computeThetaPQ(
                        uPrev[k], uPrev[q],
                        thetaPlus[k], thetaMinus[k],
                        thetaPlus[q], thetaMinus[q]
                    );
                    bBack *= theta;
                }

                if (boundary) {
                    b(row) += factor * bForw *
                        exactSolution(xs_[qi], ys_[qj], tNew);
                }

                rhsExplicit += bBack * (uPrev[k] - uPrev[q]);
            }

            b(row) += uPrev[k] - factor * rhsExplicit;
        }
    }

    Eigen::VectorXd x = splitSolver_.solve(b);

    uNext.assign(gridSize_ * gridSize_, 0.0);

    for (int j = 1; j <= N_; ++j)
        for (int i = 1; i <= N_; ++i)
            uNext[idx(i,j)] = x(interiorIdx(i,j));

    for (int j = 0; j < gridSize_; ++j)
        for (int i = 0; i < gridSize_; ++i)
            if (i==0 || j==0 || i==gridSize_-1 || j==gridSize_-1)
                uNext[idx(i,j)] = exactSolution(xs_[i], ys_[j], tNew);
}