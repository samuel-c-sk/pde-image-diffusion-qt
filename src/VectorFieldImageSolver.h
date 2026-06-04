#pragma once

#include <vector>
#include <array>
#include <stdexcept>
#include <Eigen/Sparse>

using VFSpMat = Eigen::SparseMatrix<double>;
using VFTriplet = Eigen::Triplet<double>;

class VectorFieldImageSolver {
public:
    enum class FieldType {
        Constant11,
        Rotation,
        Custom
    };

    VectorFieldImageSolver();

    void setup(int N);
    void setFieldType(FieldType type);
    void setDiffusionStrength(double lambdaAlong, double lambdaAcross);
    void setTauFactor(double tauFactor);

    void setInitialImage(const std::vector<double>& image);
    void addRandomNoise(double amplitude);

    void run(int steps);

    const std::vector<double>& solution() const;
    const std::vector<double>& initialImage() const;

    int gridSize() const;
    int interiorSize() const;
    double h() const;
    double tau() const;

private:
    int idx(int i, int j) const;

    void buildGrid();
    void vectorField(double x, double y, double& vx, double& vy) const;
    void computeBpqFromVectorField();
    void singleStep();
    void applyNeumannBoundary(std::vector<double>& u) const;

    int interiorIdx(int i, int j) const;

    void buildImplicitMatrix();

    VFSpMat A_;
    Eigen::SparseLU<VFSpMat> solver_;
    bool matrixReady_ = false;

private:
    int N_ = 0;
    int gridSize_ = 0;

    double h_ = 0.0;
    double tau_ = 0.0;
    double tauFactor_ = 0.1;

    double lambdaAlong_ = 1.0;
    double lambdaAcross_ = 0.01;

    FieldType fieldType_ = FieldType::Constant11;

    std::vector<double> xs_;
    std::vector<double> ys_;

    std::vector<double> u_;
    std::vector<double> uOld_;
    std::vector<double> uInitial_;

    std::vector<std::array<double, 8>> bpq_;
};