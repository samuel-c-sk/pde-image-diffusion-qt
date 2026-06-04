#pragma once

#include <vector>
#include <array>
#include <Eigen/Sparse>

using SpMat = Eigen::SparseMatrix<double>;


class AnisotropicSolver {
public:
    enum class TensorType {
        D10,
        D22_5,
        D45,
        D5
    };

    enum class SchemeType {
        Base,
        S1,
        S2
    };

    enum class CoefficientType {
        DCM,
        ADCM
    };

    void setCoefficientType(CoefficientType type);

    void setSchemeType(SchemeType type);

    AnisotropicSolver();

    void setup(int N, TensorType type);
    void initializeU0();      // nastaví u_old = exact(x, y, 0.2)
    void computeBpq();        // nastaví 8 koeficientov pre každý bod
    void run();               // vyrieši od t=0.2 do t=0.3
    double l2Error() const;

    void setTimeInterval(double tStart, double tEnd);

    double tStart() const { return tStart_; }
    double tEnd() const { return tEnd_; }

    const std::vector<double>& solution() const { return u_; }
    const std::vector<double>& initialSolution() const { return uOldInit_; }
    const std::vector<double>& exactFinal() const { return uExactFinal_; }

    int N() const { return N_; }
    double h() const { return h_; }
    double tau() const { return tau_; }
    int gridSize() const { return gridSize_; }
    
private:
    int idx(int i, int j) const;
    int interiorIdx(int i, int j) const;

    void setTensor(TensorType type);
    double exactSolution(double x, double y, double t) const;
    void buildGrid();
    void applyGhostDirichlet(std::vector<double>& u, double t) const;

    double tStart_ = 0.2;
    double tEnd_ = 0.3;

    double lambda1_ = 0.0;
    double lambda2_ = 0.0;
    double theta_ = 0.0;
    double w1_ = 0.0;
    double w2_ = 0.0;

    void computeEigenData();

    CoefficientType coeffType_ = CoefficientType::ADCM;

private:
    int N_ = 0;
    double h_ = 0.0;
    double tau_ = 0.0;
    int gridSize_ = 0;

    // mriežka
    std::vector<double> xs_;
    std::vector<double> ys_;

    // tenzor D = [[alpha, gamma], [gamma, beta]]
    double alpha_ = 1.0;
    double beta_  = 1.0;
    double gamma_ = 0.0;

    double detD_ = 1.0;
    double invD11_ = 1.0;
    double invD12_ = 0.0;
    double invD22_ = 1.0;

    // riešenia
    std::vector<double> u_;
    std::vector<double> uOld_;
    std::vector<double> uOldInit_;
    std::vector<double> uExactFinal_;

    // 8 koeficientov na každý bod:
    // 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW
    std::vector<std::array<double, 8>> bpq_;

    double l2Err_ = 0.0;

    SchemeType schemeType_ = SchemeType::Base;

    void singleTimeStepBase(double tNew);
    void singleTimeStepS1(double tNew);
    void singleTimeStepS2(double tNew);

    void splitBpq(
        std::vector<std::array<double, 8>>& bpqForw,
        std::vector<std::array<double, 8>>& bpqBack
    ) const;

    void computeLocalMinMax(
        const std::vector<double>& u,
        std::vector<double>& uMin,
        std::vector<double>& uMax
    ) const;

    void computeInteriorGlobalMinMax(
        const std::vector<double>& u,
        double& uMin,
        double& uMax
    ) const;

    void computeThetaPointValues(
    const std::vector<double>& u,
    const std::vector<std::array<double, 8>>& bpqBack,
    double globalMin,
    double globalMax,
    std::vector<double>& thetaPlus,
    std::vector<double>& thetaMinus,
    const std::vector<double>* predictor = nullptr
) const;

    double computeThetaPQ(
        double up,
        double uq,
        double thetaPPlus,
        double thetaPMinus,
        double thetaQPlus,
        double thetaQMinus
    ) const;


    void solveSplitSystem(
    double tNew,
    const std::vector<std::array<double, 8>>& bpqForw,
    const std::vector<std::array<double, 8>>& bpqBack,
    const std::vector<double>& uPrev,
    std::vector<double>& uNext,
    bool useLimiter,
    const std::vector<double>* predictor = nullptr
);

    void detectTroubledPoints(
        const std::vector<double>& uTilde,
        const std::vector<double>& uMin,
        const std::vector<double>& uMax,
        std::vector<bool>& troubled
    ) const;

    SpMat baseA_;
Eigen::SparseLU<SpMat> baseSolver_;
bool baseReady_ = false;

SpMat splitA_;
Eigen::SparseLU<SpMat> splitSolver_;
bool splitReady_ = false;
};