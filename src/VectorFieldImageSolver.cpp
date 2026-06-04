#include "VectorFieldImageSolver.h"

#include <cmath>
#include <algorithm>
#include <random>

VectorFieldImageSolver::VectorFieldImageSolver() {}

int VectorFieldImageSolver::idx(int i, int j) const {
    return j * gridSize_ + i;
}

void VectorFieldImageSolver::setup(int N) {
    if (N <= 0) {
        throw std::runtime_error("N must be positive.");
    }

    N_ = N;
    gridSize_ = N_ + 2;

    h_ = 2.0 / static_cast<double>(N_);
    tau_ = tauFactor_ * h_ * h_;

    matrixReady_ = false;
    A_.resize(0, 0);

    buildGrid();

    const int total = gridSize_ * gridSize_;

    u_.assign(total, 0.0);
    uOld_.assign(total, 0.0);
    uInitial_.assign(total, 0.0);
    bpq_.assign(total, std::array<double, 8>{});

    computeBpqFromVectorField();
}

void VectorFieldImageSolver::setFieldType(FieldType type) {
    fieldType_ = type;
    matrixReady_ = false;

    if (gridSize_ > 0) {
        computeBpqFromVectorField();
    }
}

void VectorFieldImageSolver::setDiffusionStrength(double lambdaAlong, double lambdaAcross) {
    if (lambdaAlong < 0.0 || lambdaAcross < 0.0) {
        throw std::runtime_error("Diffusion strengths must be nonnegative.");
    }

    lambdaAlong_ = lambdaAlong;
    lambdaAcross_ = lambdaAcross;
    matrixReady_ = false;

    if (gridSize_ > 0) {
        computeBpqFromVectorField();
    }
}

void VectorFieldImageSolver::setTauFactor(double tauFactor) {
    if (tauFactor <= 0.0) {
        throw std::runtime_error("Tau factor must be positive.");
    }

    tauFactor_ = tauFactor;

    if (N_ > 0) {
        tau_ = tauFactor_ * h_ * h_;
    }
    matrixReady_ = false;
}

void VectorFieldImageSolver::buildGrid() {
    xs_.resize(gridSize_);
    ys_.resize(gridSize_);

    const double x0 = -1.0 - h_ / 2.0;
    const double y0 = -1.0 - h_ / 2.0;

    for (int i = 0; i < gridSize_; ++i) {
        xs_[i] = x0 + i * h_;
        ys_[i] = -(y0 + i * h_);
    }
}

void VectorFieldImageSolver::vectorField(double x, double y, double& vx, double& vy) const {
    if (fieldType_ == FieldType::Constant11) {
        vx = 1.0;
        vy = 1.0;
    }
    else if (fieldType_ == FieldType::Rotation) {
        vx = -y;
        vy = x;
    }
    else {
    // vortex 1: hore vlavo
    const double x1 = x + 0.5;
    const double y1 = y - 0.5;

    // vortex 2: dole vpravo
    const double x2 = x - 0.5;
    const double y2 = y + 0.5;

    const double eps = 0.02;
    const double eps2 = 0.05;


    vx = -y1 / (x1 * x1 + y1 * y1 + eps)
         + y2 / (x2 * x2 + y2 * y2 + eps);

    vy =  x1 / (x1 * x1 + y1 * y1 + eps2)
         - x2 / (x2 * x2 + y2 * y2 + eps2);
}

    const double norm = std::sqrt(vx * vx + vy * vy);

    if (norm > 1e-14) {
        vx /= norm;
        vy /= norm;
    }
    else {
        vx = 1.0;
        vy = 0.0;
    }
}

void VectorFieldImageSolver::computeBpqFromVectorField() {
    if (gridSize_ <= 0) {
        return;
    }

    static const int di[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
    static const int dj[8] = {-1,-1, 0, 1, 1, 1, 0,-1 };

    bpq_.assign(gridSize_ * gridSize_, std::array<double, 8>{});

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int k = idx(i, j);

            double vp1, vp2;
            vectorField(xs_[i], ys_[j], vp1, vp2);

            for (int m = 0; m < 8; ++m) {
                const int qi = i + di[m];
                const int qj = j + dj[m];

                double vq1, vq2;
                vectorField(xs_[qi], ys_[qj], vq1, vq2);

                // v^sigma = priemer medzi p a q
                double v1 = 0.5 * (vp1 + vq1);
                double v2 = 0.5 * (vp2 + vq2);

                const double denom = v1 * v1 + v2 * v2;

                if (denom < 1e-14) {
                    v1 = 1.0;
                    v2 = 0.0;
                }

                const double s = v1 * v1 + v2 * v2;

                // D(v) = A^{-1} B A
                const double alpha =
                    (lambdaAlong_ * v1 * v1 + lambdaAcross_ * v2 * v2) / s;

                const double beta =
                    (lambdaAlong_ * v2 * v2 + lambdaAcross_ * v1 * v1) / s;

                const double gamma =
                    (lambdaAlong_ - lambdaAcross_) * v1 * v2 / s;

                if (m == 0) bpq_[k][m] = beta;          // N
                if (m == 1) bpq_[k][m] = gamma / 2.0;   // NE
                if (m == 2) bpq_[k][m] = alpha;         // E
                if (m == 3) bpq_[k][m] = -gamma / 2.0;  // SE
                if (m == 4) bpq_[k][m] = beta;          // S
                if (m == 5) bpq_[k][m] = gamma / 2.0;   // SW
                if (m == 6) bpq_[k][m] = alpha;         // W
                if (m == 7) bpq_[k][m] = -gamma / 2.0;  // NW
            }
        }
    }

    matrixReady_ = false;
}

void VectorFieldImageSolver::setInitialImage(const std::vector<double>& image) {
    if (N_ <= 0 || gridSize_ <= 0) {
        throw std::runtime_error("Call setup(N) before setInitialImage.");
    }

    if ((int)image.size() != N_ * N_) {
        throw std::runtime_error("Image size must be N*N.");
    }

    uOld_.assign(gridSize_ * gridSize_, 0.0);

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int src = (j - 1) * N_ + (i - 1);
            const int dst = idx(i, j);
            uOld_[dst] = image[src];
        }
    }

    applyNeumannBoundary(uOld_);

    u_ = uOld_;
    uInitial_ = uOld_;
}

void VectorFieldImageSolver::addRandomNoise(double amplitude) {
    if (uOld_.empty()) {
        throw std::runtime_error("Set initial image before adding noise.");
    }

    std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<double> dist(-amplitude, amplitude);

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int k = idx(i, j);
            uOld_[k] += dist(gen);

            if (uOld_[k] < 0.0) uOld_[k] = 0.0;
            if (uOld_[k] > 1.0) uOld_[k] = 1.0;
        }
    }

    applyNeumannBoundary(uOld_);

    u_ = uOld_;
    uInitial_ = uOld_;
}

void VectorFieldImageSolver::applyNeumannBoundary(std::vector<double>& u) const {
    for (int j = 1; j <= N_; ++j) {
        u[idx(0, j)] = u[idx(1, j)];
        u[idx(gridSize_ - 1, j)] = u[idx(gridSize_ - 2, j)];
    }

    for (int i = 1; i <= N_; ++i) {
        u[idx(i, 0)] = u[idx(i, 1)];
        u[idx(i, gridSize_ - 1)] = u[idx(i, gridSize_ - 2)];
    }

    u[idx(0, 0)] = u[idx(1, 1)];
    u[idx(gridSize_ - 1, 0)] = u[idx(gridSize_ - 2, 1)];
    u[idx(0, gridSize_ - 1)] = u[idx(1, gridSize_ - 2)];
    u[idx(gridSize_ - 1, gridSize_ - 1)] =
        u[idx(gridSize_ - 2, gridSize_ - 2)];
}

void VectorFieldImageSolver::singleStep() {
    if (!matrixReady_) {
        buildImplicitMatrix();
    }

    const int systemSize = N_ * N_;

    Eigen::VectorXd b(systemSize);
    b.setZero();

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int k = idx(i, j);
            const int row = interiorIdx(i, j);

            b(row) = uOld_[k];
        }
    }

    Eigen::VectorXd x = solver_.solve(b);

    if (solver_.info() != Eigen::Success) {
        throw std::runtime_error("Vector field implicit solve failed.");
    }

    std::vector<double> uNew(gridSize_ * gridSize_, 0.0);

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int row = interiorIdx(i, j);
            const int k = idx(i, j);

            uNew[k] = x(row);

            if (uNew[k] < 0.0) uNew[k] = 0.0;
            if (uNew[k] > 1.0) uNew[k] = 1.0;
        }
    }

    applyNeumannBoundary(uNew);

    uOld_ = uNew;
    u_ = uNew;
}

void VectorFieldImageSolver::run(int steps) {
    if (steps < 0) {
        throw std::runtime_error("Number of steps must be nonnegative.");
    }

    if (uOld_.empty()) {
        throw std::runtime_error("Initial image is not set.");
    }

    computeBpqFromVectorField();

    for (int s = 0; s < steps; ++s) {
        singleStep();
    }
}

const std::vector<double>& VectorFieldImageSolver::solution() const {
    return u_;
}

const std::vector<double>& VectorFieldImageSolver::initialImage() const {
    return uInitial_;
}

int VectorFieldImageSolver::gridSize() const {
    return gridSize_;
}

int VectorFieldImageSolver::interiorSize() const {
    return N_;
}

double VectorFieldImageSolver::h() const {
    return h_;
}

double VectorFieldImageSolver::tau() const {
    return tau_;
}

int VectorFieldImageSolver::interiorIdx(int i, int j) const {
    return (j - 1) * N_ + (i - 1);
}

void VectorFieldImageSolver::buildImplicitMatrix() {
    const int systemSize = N_ * N_;
    const double factor = tau_ / (h_ * h_);

    static const int di[8] = { 0, 1, 1, 1, 0,-1,-1,-1 };
    static const int dj[8] = {-1,-1, 0, 1, 1, 1, 0,-1 };

    std::vector<VFTriplet> trips;
    trips.reserve(systemSize * 9);

    for (int j = 1; j <= N_; ++j) {
        for (int i = 1; i <= N_; ++i) {
            const int k = idx(i, j);
            const int row = interiorIdx(i, j);

            double diag = 1.0;

            for (int m = 0; m < 8; ++m) {
                const int qi = i + di[m];
                const int qj = j + dj[m];

                const bool boundary =
                    (qi == 0 || qj == 0 ||
                     qi == gridSize_ - 1 || qj == gridSize_ - 1);

                const double coeff = bpq_[k][m];

                // Neumann: ak sused je ghost/boundary, tok von ignorujeme
                if (!boundary) {
                    diag += factor * coeff;

                    const int col = interiorIdx(qi, qj);
                    trips.emplace_back(row, col, -factor * coeff);
                }
            }

            trips.emplace_back(row, row, diag);
        }
    }

    A_.resize(systemSize, systemSize);
    A_.setFromTriplets(trips.begin(), trips.end());
    A_.makeCompressed();

    solver_.analyzePattern(A_);
    solver_.factorize(A_);

    if (solver_.info() != Eigen::Success) {
        throw std::runtime_error("Vector field implicit factorization failed.");
    }

    matrixReady_ = true;
}