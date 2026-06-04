#include "MainWindow.h"
#include "AnisotropicSolver.h"
#include "PlotWidget.h"
#include "VectorFieldImageSolver.h"

#include <QLabel>
#include <QPushButton>
#include <QLineEdit>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QWidget>
#include <QIntValidator>
#include <QFileDialog>
#include <QMessageBox>
#include <cmath>

#include <QTabWidget>
#include <QComboBox>

#include <random>
#include <iostream>
#include <sstream>
#include <fstream>
#include <unordered_map>

#include <Eigen/Sparse>
#include <Eigen/SparseLU>

static inline int idx(int x, int y, int w) { return y * w + x; }

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent)
{
    auto* central = new QWidget(this);
    setCentralWidget(central);

    auto* rootLayout = new QVBoxLayout(central);

    tabs_ = new QTabWidget(this);
    rootLayout->addWidget(tabs_);

    // =========================================================
    // TAB 1: IMAGE RESTORATION
    // =========================================================
    auto* imageTab = new QWidget(this);
    auto* mainLayout = new QVBoxLayout(imageTab);

    imageLabel_ = new QLabel("Najprv Load image", this);
    imageLabel_->setMinimumSize(640, 420);
    imageLabel_->setStyleSheet("QLabel { background: #222; color: #ddd; padding: 12px; }");
    imageLabel_->setAlignment(Qt::AlignCenter);
    mainLayout->addWidget(imageLabel_);

    auto* row = new QHBoxLayout();
    mainLayout->addLayout(row);

    loadBtn_ = new QPushButton("Load image", this);
    row->addWidget(loadBtn_);

    row->addWidget(new QLabel("Percento (%):", this));
    percentEdit_ = new QLineEdit("30", this);
    percentEdit_->setValidator(new QIntValidator(0, 100, percentEdit_));
    percentEdit_->setMaximumWidth(80);
    row->addWidget(percentEdit_);

    noiseBtn_ = new QPushButton("Noise", this);
    row->addWidget(noiseBtn_);

    reconBtn_ = new QPushButton("Reconstruct", this);
    row->addWidget(reconBtn_);

    row->addWidget(new QLabel("Lambda:", this));
    lambdaEdit_ = new QLineEdit("1.0", this);
    lambdaEdit_->setMaximumWidth(80);
    row->addWidget(lambdaEdit_);

    smoothBtn_ = new QPushButton("Smoothing", this);
    row->addWidget(smoothBtn_);

    saveBtn_ = new QPushButton("Save", this);
    row->addWidget(saveBtn_);

    row->addStretch();

    tabs_->addTab(imageTab, "Image Restoration");

    // =========================================================
    // TAB 2: ANISOTROPIC DIFFUSION
    // =========================================================
    auto* anisoTab = new QWidget(this);
    auto* anisoLayout = new QVBoxLayout(anisoTab);

    anisoInfoLabel_ = new QLabel(this);
    anisoInfoLabel_->setMinimumSize(640, 420);
    anisoInfoLabel_->setStyleSheet("QLabel { background: #1f1f1f; color: #ddd; padding: 12px; }");
    anisoInfoLabel_->setAlignment(Qt::AlignCenter);
    anisoInfoLabel_->setText("Anisotropic Diffusion");
    anisoLayout->addWidget(anisoInfoLabel_);

    plotWidget_ = new PlotWidget(this);
    plotWidget_->hide();
    anisoLayout->addWidget(plotWidget_);

    auto* anisoRow = new QHBoxLayout();
    anisoLayout->addLayout(anisoRow);

    auto* anisoRow2 = new QHBoxLayout();
    anisoLayout->addLayout(anisoRow2);

    anisoRow->addWidget(new QLabel("N:", this));
    nCombo_ = new QComboBox(this);
    nCombo_->addItem("20");
    nCombo_->addItem("40");
    nCombo_->addItem("80");
    nCombo_->addItem("160");
    nCombo_->setCurrentText("40");
    nCombo_->setMaximumWidth(100);
    anisoRow->addWidget(nCombo_);

    anisoRow->addWidget(new QLabel("Coeff:", this));
    coeffCombo_ = new QComboBox();
    coeffCombo_->addItem("DCM");
    coeffCombo_->addItem("ADCM");
    anisoRow->addWidget(coeffCombo_);

    anisoRow->addWidget(new QLabel("D:", this));
    dCombo_ = new QComboBox(this);
    dCombo_->addItem("D5");
    dCombo_->addItem("D10");
    dCombo_->addItem("D22.5");
    dCombo_->addItem("D45");
    dCombo_->setMaximumWidth(120);
    anisoRow->addWidget(dCombo_);

    anisoRow->addWidget(new QLabel("Time:", this));
    timeCombo_ = new QComboBox(this);
    timeCombo_->addItem("[0.2, 0.3]");
    timeCombo_->addItem("[1.2, 1.3]");
    timeCombo_->setCurrentText("[0.2, 0.3]");
    timeCombo_->setMaximumWidth(140);  
    anisoRow->addWidget(timeCombo_);

    anisoRow->addWidget(new QLabel("Scheme:", this));
    schemeCombo_ = new QComboBox(this);
    schemeCombo_->addItem("Base");
    schemeCombo_->addItem("S1");
    schemeCombo_->addItem("S2");
    schemeCombo_->setCurrentText("Base");
    schemeCombo_->setMaximumWidth(120);
    anisoRow->addWidget(schemeCombo_);

    anisoRow->addWidget(new QLabel("View:", this));
    viewCombo_ = new QComboBox(this);
    viewCombo_->addItem("Contour plot");
    viewCombo_->addItem("Cross-section");
    viewCombo_->setMaximumWidth(160);
    anisoRow->addWidget(viewCombo_);

    anisoRow->addStretch();

    setU0Btn_ = new QPushButton("Set u0", this);
    anisoRow2->addWidget(setU0Btn_);

    runAnisoBtn_ = new QPushButton("Run diffusion", this);
    anisoRow2->addWidget(runAnisoBtn_);

    tabs_->addTab(anisoTab, "Anisotropic Diffusion");

    runEOCBtn_ = new QPushButton("Run EOC", this);
    anisoRow2->addWidget(runEOCBtn_);

    anisoRow2->addStretch();

    saveAnisoBtn_ = new QPushButton("Save", this);
    anisoRow2->addWidget(saveAnisoBtn_);

    // ===============================
// Vector Field Diffusion TAB
// ===============================

vectorTab_ = new QWidget(this);
QVBoxLayout* vectorLayout = new QVBoxLayout(vectorTab_);

vectorImageLabel_ = new QLabel("Vector Field Diffusion", this);
vectorImageLabel_->setAlignment(Qt::AlignCenter);
vectorImageLabel_->setMinimumSize(500, 500);
vectorLayout->addWidget(vectorImageLabel_, 1);

QHBoxLayout* vectorRow = new QHBoxLayout();

vectorRow->addWidget(new QLabel("N:", this));
vectorNEdit_ = new QLineEdit("100", this);
vectorNEdit_->setFixedWidth(60);
vectorRow->addWidget(vectorNEdit_);

vectorRow->addWidget(new QLabel("Field:", this));
vectorFieldCombo_ = new QComboBox(this);
vectorFieldCombo_->addItems({"(1,1)", "(-y,x)", "custom"});
vectorRow->addWidget(vectorFieldCombo_);

vectorRow->addWidget(new QLabel("tau factor:", this));
vectorTauFactorEdit_ = new QLineEdit("0.1", this);
vectorTauFactorEdit_->setFixedWidth(60);
vectorRow->addWidget(vectorTauFactorEdit_);

vectorRow->addWidget(new QLabel("k1:", this));
vectorK1Edit_ = new QLineEdit("10.0", this);
vectorK1Edit_->setFixedWidth(60);
vectorRow->addWidget(vectorK1Edit_);

vectorRow->addWidget(new QLabel("k2:", this));
vectorK2Edit_ = new QLineEdit("0.01", this);
vectorK2Edit_->setFixedWidth(60);
vectorRow->addWidget(vectorK2Edit_);

vectorRow->addWidget(new QLabel("Steps:", this));
vectorStepsEdit_ = new QLineEdit("50", this);
vectorStepsEdit_->setFixedWidth(60);
vectorRow->addWidget(vectorStepsEdit_);

vectorSetU0Btn_ = new QPushButton("Set u0", this);
vectorSetU0Btn_->setFixedWidth(80);
vectorRow->addWidget(vectorSetU0Btn_);

vectorRunBtn_ = new QPushButton("Run", this);
vectorRunBtn_->setFixedWidth(80);
vectorRow->addWidget(vectorRunBtn_);

vectorLayout->addLayout(vectorRow);

tabs_->addTab(vectorTab_, "Vector Field Diffusion");

connect(vectorSetU0Btn_, &QPushButton::clicked,
        this, &MainWindow::onVectorSetU0Clicked);

connect(vectorRunBtn_, &QPushButton::clicked,
        this, &MainWindow::onVectorRunClicked);

    // =========================================================
    // CONNECTS
    // =========================================================
    connect(loadBtn_, &QPushButton::clicked, this, &MainWindow::onLoadClicked);
    connect(noiseBtn_, &QPushButton::clicked, this, &MainWindow::onNoiseClicked);
    connect(reconBtn_, &QPushButton::clicked, this, &MainWindow::onReconstructClicked);
    connect(smoothBtn_, &QPushButton::clicked, this, &MainWindow::onSmoothClicked);
    connect(saveBtn_, &QPushButton::clicked, this, &MainWindow::onSaveClicked);

    connect(setU0Btn_, &QPushButton::clicked, this, &MainWindow::onSetU0Clicked);
    connect(runAnisoBtn_, &QPushButton::clicked, this, &MainWindow::onRunAnisotropicClicked);
    connect(runEOCBtn_, &QPushButton::clicked, this, &MainWindow::onRunEOCClicked);

    connect(saveAnisoBtn_, &QPushButton::clicked, this, &MainWindow::onSaveAnisotropicClicked);

    setWindowTitle("Numericka analyza - PDE App");
    resize(980, 640);
}

bool MainWindow::ensureImageLoaded() const {
    return !originalImg_.isNull() && w_ > 0 && h_ > 0 && (int)original1D_.size() == w_ * h_;
}

void MainWindow::showImage(const QImage& img) {
    if (img.isNull()) return;

    displayedImg_ = img;

    imageLabel_->setPixmap(QPixmap::fromImage(img).scaled(
        imageLabel_->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
}

void MainWindow::onLoadClicked() {
    const QString path = QFileDialog::getOpenFileName(
        this,
        "Open image",
        QString(),
        "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*.*)"
    );
    if (path.isEmpty()) return;

    QImage img(path);
    if (img.isNull()) {
        QMessageBox::warning(this, "Error", "Nepodarilo sa nacitat obrazok.");
        return;
    }

    // Konverzia na 8-bit grayscale
    if (img.format() != QImage::Format_Grayscale8) {
        img = img.convertToFormat(QImage::Format_Grayscale8);
    }

    originalImg_ = img;
    w_ = img.width();
    h_ = img.height();

    original1D_.assign(w_ * h_, 0);
    noisy1D_.assign(w_ * h_, 0);
    mask_.assign(w_ * h_, 1);

    // QImage grayscale8: bytesPerLine môže byť > w, preto kopíruj po riadkoch
    for (int y = 0; y < h_; ++y) {
        const uchar* line = img.constScanLine(y);
        for (int x = 0; x < w_; ++x) {
            original1D_[idx(x, y, w_)] = line[x];
        }
    }

    noisy1D_ = original1D_;
    noisyImg_ = originalImg_;
    reconImg_ = QImage();
    recon1D_ = original1D_;

    showImage(originalImg_);
}

void MainWindow::onNoiseClicked() {
    if (!ensureImageLoaded()) {
        QMessageBox::information(this, "Info", "Najprv nacitaj obrazok (Load image).");
        return;
    }

    const int pct = percentEdit_->text().toInt();
    const double p = (double)pct / 100.0;

    // maska: 1 keep, 0 removed 
    std::mt19937 rng{std::random_device{}()};
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    mask_.assign(w_ * h_, 1);
    noisy1D_ = original1D_;

    for (int i = 0; i < w_ * h_; ++i) {
        if (uni(rng) < p) {
            mask_[i] = 0;         // removed
            noisy1D_[i] = 0;      // “chýbajúci” pixel zobrazíme ako čierny
        }
    }

    // vyrob QImage z noisy1D_
    noisyImg_ = QImage(w_, h_, QImage::Format_Grayscale8);
    for (int y = 0; y < h_; ++y) {
        uchar* line = noisyImg_.scanLine(y);
        for (int x = 0; x < w_; ++x) {
            line[x] = noisy1D_[idx(x, y, w_)];
        }
    }

    showImage(noisyImg_);
    std::cout << "Noise added!" << std::endl;
}

void MainWindow::onReconstructClicked() {
    if (!ensureImageLoaded()) {
        QMessageBox::information(this, "Info", "Najprv nacitaj obrazok (Load image).");
        return;
    }

int total = w_ * h_;
int removed = 0;

for (int i = 0; i < total; ++i) {
    if (mask_[i] == 0) removed++;
}

double ratio = (double)removed / total;

std::cout << "===== RECONSTRUCT INFO =====" << std::endl;
std::cout << "Total pixels: " << total << std::endl;
std::cout << "Removed pixels: " << removed << std::endl;
std::cout << "Ratio: " << ratio * 100.0 << " %" << std::endl;

    if (noisyImg_.isNull()) {
        QMessageBox::information(this, "Info", "Najprv sprav Noise, aby bola maska (odstranene pixely).");
        return;
    }

    // Zoznam neznámych pixelov: mask == 0
    const int N = w_ * h_;
    std::vector<int> varId(N, -1);
    int unknownCount = 0;
    for (int i = 0; i < N; ++i) {
        if (mask_[i] == 0) {
            varId[i] = unknownCount++;
        }
    }

    if (unknownCount == 0) {
        reconImg_ = noisyImg_;
        showImage(reconImg_);
        return;
    }

    // Sparse systém pre Laplace: pre každý neznámy pixel p:
    // degree * x_p - sum_{q unknown neighbors} x_q = sum_{q known neighbors} I_q
    // (5-point stencil; na okrajoch degree < 4)  

    using SpMat = Eigen::SparseMatrix<double>;
    using Triplet = Eigen::Triplet<double>;

    SpMat A(unknownCount, unknownCount);
    Eigen::VectorXd b(unknownCount);
    b.setZero();

    std::vector<Triplet> trips;
    trips.reserve((size_t)unknownCount * 5); // očakávaj ~5 nenulových na riadok 

        // Mirroring verzia: vzdy 4 susedia, diagonal = 4.0
    auto addNeighbor = [&](int qx, int qy, int row) {
        // mirroring pre x
        if (qx < 0) qx = 1;
        else if (qx >= w_) qx = w_ - 2;

        // mirroring pre y
        if (qy < 0) qy = 1;
        else if (qy >= h_) qy = h_ - 2;

        const int qIndex = idx(qx, qy, w_);

        if (mask_[qIndex] == 0) {
            // neighbor unknown => -1 do matice
            trips.emplace_back(row, varId[qIndex], -1.0);
        } else {
            // neighbor known (Dirichlet) => ide do pravej strany
            b(row) += (double)noisy1D_[qIndex];
        }
    };

    for (int y = 0; y < h_; ++y) {
        for (int x = 0; x < w_; ++x) {
            const int pIndex = idx(x, y, w_);
            if (mask_[pIndex] != 0) continue; // iba neznáme

            const int row = varId[pIndex];

            // 4-neighborhood (vzdy 4, na hranach mirroring)
            addNeighbor(x - 1, y, row);
            addNeighbor(x + 1, y, row);
            addNeighbor(x, y - 1, row);
            addNeighbor(x, y + 1, row);

            // diagonála je vzdy 4 (4u_ij - susedia = RHS)
            trips.emplace_back(row, row, 4.0);
        }
    }
    

    A.setFromTriplets(trips.begin(), trips.end());

    // Solve (SparseLU)
    Eigen::SparseLU<SpMat> solver;
    solver.analyzePattern(A);
    solver.factorize(A);

    if (solver.info() != Eigen::Success) {
        QMessageBox::warning(this, "Error", "SparseLU factorization zlyhala.");
        return;
    }

    Eigen::VectorXd x = solver.solve(b);
    if (solver.info() != Eigen::Success) {
        QMessageBox::warning(this, "Error", "SparseLU solve zlyhal.");
        return;
    }

    // Zlož rekonštruovaný obraz: known nechaj, unknown doplň z riešenia
    recon1D_ = noisy1D_;
    for (int i = 0; i < N; ++i) {
        if (mask_[i] == 0) {
            const double v = x(varId[i]);
            int iv = (int)std::lround(v);
            if (iv < 0) iv = 0;
            if (iv > 255) iv = 255;
            recon1D_[i] = (uint8_t)iv;
        }
    }

    reconImg_ = QImage(w_, h_, QImage::Format_Grayscale8);
    for (int yy = 0; yy < h_; ++yy) {
        uchar* line = reconImg_.scanLine(yy);
        for (int xx = 0; xx < w_; ++xx) {
            line[xx] = recon1D_[idx(xx, yy, w_)];
        }
    }

    showImage(reconImg_);
    std::cout << "Reconstruction done!" << std::endl;
}

void MainWindow::onSmoothClicked() {
    if (!ensureImageLoaded()) {
        QMessageBox::information(this, "Info", "Najprv nacitaj obrazok (Load image).");
        return;
    }

    bool ok = false;
    const double lambda = lambdaEdit_->text().toDouble(&ok);

    if (!ok || lambda <= 0.0) {
        QMessageBox::warning(this, "Error", "Lambda musi byt kladne cislo.");
        return;
    }

    const int N = w_ * h_;

    using SpMat = Eigen::SparseMatrix<double>;
    using Triplet = Eigen::Triplet<double>;

    SpMat A(N, N);
    Eigen::VectorXd b(N);
    b.setZero();

    std::vector<Triplet> trips;
    trips.reserve((size_t)N * 5);

    auto addNeighbor = [&](int qx, int qy, int row) {
        if (qx < 0) qx = 1;
        else if (qx >= w_) qx = w_ - 2;

        if (qy < 0) qy = 1;
        else if (qy >= h_) qy = h_ - 2;

        const int col = idx(qx, qy, w_);
        trips.emplace_back(row, col, -1.0);
    };

    for (int y = 0; y < h_; ++y) {
        for (int x = 0; x < w_; ++x) {
            const int row = idx(x, y, w_);

            addNeighbor(x - 1, y, row);
            addNeighbor(x + 1, y, row);
            addNeighbor(x, y - 1, row);
            addNeighbor(x, y + 1, row);

            trips.emplace_back(row, row, 4.0 + lambda);

            //b(row) = lambda * (double)original1D_[row];
            b(row) = lambda * (double)recon1D_[row];
        }
    }

    A.setFromTriplets(trips.begin(), trips.end());

    Eigen::SparseLU<SpMat> solver;
    solver.analyzePattern(A);
    solver.factorize(A);

    if (solver.info() != Eigen::Success) {
        QMessageBox::warning(this, "Error", "SparseLU factorization zlyhala.");
        return;
    }

    Eigen::VectorXd x = solver.solve(b);

    if (solver.info() != Eigen::Success) {
        QMessageBox::warning(this, "Error", "SparseLU solve zlyhal.");
        return;
    }

    std::vector<uint8_t> smooth1D(N);

    for (int i = 0; i < N; ++i) {
        int iv = (int)std::lround(x(i));
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        smooth1D[i] = (uint8_t)iv;
    }

    reconImg_ = QImage(w_, h_, QImage::Format_Grayscale8);
    for (int y = 0; y < h_; ++y) {
        uchar* line = reconImg_.scanLine(y);
        for (int xCoord = 0; xCoord < w_; ++xCoord) {
            line[xCoord] = smooth1D[idx(xCoord, y, w_)];
        }
    }

    showImage(reconImg_);

    std::cout << "Smoothing done!" << std::endl;
}

void MainWindow::onSaveClicked() {
    if (displayedImg_.isNull()) {
        QMessageBox::information(this, "Info", "Nie je co ulozit.");
        return;
    }

    const QString path = QFileDialog::getSaveFileName(
        this,
        "Save image",
        QString(),
        "PNG Image (*.png);;BMP Image (*.bmp);;JPEG Image (*.jpg *.jpeg);;PGM Image (*.pgm)"
    );

    if (path.isEmpty()) return;

    if (!displayedImg_.save(path)) {
        QMessageBox::warning(this, "Error", "Nepodarilo sa ulozit obrazok.");
        return;
    }

    QMessageBox::information(this, "Info", "Obrazok bol uspesne ulozeny.");
}

void MainWindow::onSetU0Clicked() {
    int N = nCombo_->currentText().toInt();

    QString dText = dCombo_->currentText();

    double tStart = 0.2;
    double tEnd = 0.3;

    QString timeText = timeCombo_->currentText();
    if (timeText == "[1.2, 1.3]") {
        tStart = 1.2;
        tEnd = 1.3;
    }

    AnisotropicSolver::TensorType type = AnisotropicSolver::TensorType::D10;
    if (dText == "D22.5") type = AnisotropicSolver::TensorType::D22_5;
    else if (dText == "D45") type = AnisotropicSolver::TensorType::D45;
    else if (dText == "D5") type = AnisotropicSolver::TensorType::D5;

    try {
        AnisotropicSolver solver;
        solver.setup(N, type);

        QString coeffText = coeffCombo_->currentText();

        if (coeffText == "DCM") {
            solver.setCoefficientType(AnisotropicSolver::CoefficientType::DCM);
        }
        else {
            solver.setCoefficientType(AnisotropicSolver::CoefficientType::ADCM);
        }
        
        QString schemeText = schemeCombo_->currentText();
        if (schemeText == "S1") {
            solver.setSchemeType(AnisotropicSolver::SchemeType::S1);
        }
        else if (schemeText == "S2") {
            solver.setSchemeType(AnisotropicSolver::SchemeType::S2);
        }
        else {
            solver.setSchemeType(AnisotropicSolver::SchemeType::Base);
        }
        solver.setTimeInterval(tStart, tEnd);
        solver.initializeU0();

        anisoInit_ = solver.initialSolution();
        anisoN_ = solver.gridSize();
        std::cout << "Set u0 done!" << std::endl;
    }
    catch (const std::exception& e) {
        QMessageBox::warning(this, "Solver error", e.what());
        return;
    }

    // Set u0 ma VZDY zobrazit initial field
    plotWidget_->hide();
    anisoInfoLabel_->show();
    std::cout << "Time interval = [" << tStart << ", " << tEnd << "]" << std::endl;
    QImage img = makeScalarFieldImage(anisoInit_, anisoN_);
    if (!img.isNull()) {
        anisoInfoLabel_->setPixmap(QPixmap::fromImage(img));
        anisoInfoLabel_->setScaledContents(false);
        anisoInfoLabel_->setAlignment(Qt::AlignCenter);
    }
}

void MainWindow::onRunAnisotropicClicked() {
    int N = nCombo_->currentText().toInt();

    QString dText = dCombo_->currentText();

    double tStart = 0.2;
    double tEnd = 0.3;

    QString timeText = timeCombo_->currentText();
    if (timeText == "[1.2, 1.3]") {
        tStart = 1.2;
        tEnd = 1.3;
    }

    AnisotropicSolver::TensorType type = AnisotropicSolver::TensorType::D10;
    if (dText == "D22.5") type = AnisotropicSolver::TensorType::D22_5;
    else if (dText == "D45") type = AnisotropicSolver::TensorType::D45;
    else if (dText == "D5") type = AnisotropicSolver::TensorType::D5;

    double h = 0.0;
    double tau = 0.0;
    double l2 = 0.0;

    try {
        AnisotropicSolver solver;
        solver.setup(N, type);

        QString coeffText = coeffCombo_->currentText();

        if (coeffText == "DCM") {
            solver.setCoefficientType(AnisotropicSolver::CoefficientType::DCM);
        }
        else {
            solver.setCoefficientType(AnisotropicSolver::CoefficientType::ADCM);
        }

        QString schemeText = schemeCombo_->currentText();

        if (schemeText == "S1") {
            solver.setSchemeType(AnisotropicSolver::SchemeType::S1);
        }
        else if (schemeText == "S2") {
            solver.setSchemeType(AnisotropicSolver::SchemeType::S2);
        }
        else {
            solver.setSchemeType(AnisotropicSolver::SchemeType::Base);
        }
        solver.setTimeInterval(tStart, tEnd);
        solver.initializeU0();
        solver.computeBpq();
        solver.run();

        anisoInit_ = solver.initialSolution();
        anisoNum_ = solver.solution();
        anisoExact_ = solver.exactFinal();
        anisoN_ = solver.gridSize();

        h = solver.h();
        tau = solver.tau();
        l2 = solver.l2Error();
    }
    catch (const std::exception& e) {
        QMessageBox::warning(this, "Solver error", e.what());
        return;
    }

    QString view = viewCombo_->currentText();

    if (view == "Cross-section") {
        showCrossSection();
    }
    else {
        plotWidget_->hide();
        anisoInfoLabel_->show();

        QImage img = makeScalarFieldImage(anisoNum_, anisoN_);
        if (!img.isNull()) {
            anisoInfoLabel_->setPixmap(QPixmap::fromImage(img));
            anisoInfoLabel_->setScaledContents(false);
            anisoInfoLabel_->setAlignment(Qt::AlignCenter);
        }
    }

    std::cout << "Anisotropic diffusion done!" << std::endl;
    
    std::cout << "N = " << N << std::endl;
    std::cout << "h = " << h << std::endl;
    std::cout << "tau = " << tau << std::endl;
    std::cout << "L2 space-time error = " << l2 << std::endl;
    
}


QImage MainWindow::makeScalarFieldImage(const std::vector<double>& u, int N) {
    if ((int)u.size() != N * N || N <= 2) {
        return QImage();
    }

    const int fullSize = N;
    const int innerSize = fullSize - 2;

    double minVal = u[1 * fullSize + 1];
    double maxVal = u[1 * fullSize + 1];

    // min/max len z vnutornych bodov
    for (int j = 0; j < innerSize; ++j) {
        for (int i = 0; i < innerSize; ++i) {
            const double v = u[(j + 1) * fullSize + (i + 1)];
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
        }
    }

    QImage img(innerSize, innerSize, QImage::Format_Grayscale8);
    const double range = maxVal - minVal;

    for (int j = 0; j < innerSize; ++j) {
        uchar* line = img.scanLine(j);
        for (int i = 0; i < innerSize; ++i) {
            const double v = u[(j + 1) * fullSize + (i + 1)];

            int gray = 0;
            if (range > 1e-14) {
                gray = static_cast<int>(255.0 * (v - minVal) / range);
            }

            if (gray < 0) gray = 0;
            if (gray > 255) gray = 255;

            line[i] = static_cast<uchar>(gray);
        }
    }

    return img.scaled(500, 500, Qt::KeepAspectRatio, Qt::FastTransformation);
}

void MainWindow::showCrossSection() {
    if (anisoN_ <= 0 || anisoNum_.empty() || anisoExact_.empty()) return;

    const int midJ = anisoN_ / 2;

    std::vector<double> xvals;
    std::vector<double> yNum;
    std::vector<double> yExact;

    xvals.reserve(anisoN_);
    yNum.reserve(anisoN_);
    yExact.reserve(anisoN_);

    const double h = 2.0 / static_cast<double>(anisoN_ - 1);
    const double x0 = -1.0;

    for (int i = 0; i < anisoN_; ++i) {
        const double x = x0 + i * h;
        const int k = midJ * anisoN_ + i;

        xvals.push_back(x);
        yNum.push_back(anisoNum_[k]);
        yExact.push_back(anisoExact_[k]);
    }

    anisoInfoLabel_->hide();
    plotWidget_->show();
    plotWidget_->setCurves(xvals, yNum, yExact);
}

void MainWindow::onRunEOCClicked() {
    QString dText = dCombo_->currentText();
    QString schemeText = schemeCombo_->currentText();
    QString coeffText = coeffCombo_->currentText();

    double tStart = 0.2;
    double tEnd = 0.3;

    QString timeText = timeCombo_->currentText();
    if (timeText == "[1.2, 1.3]") {
        tStart = 1.2;
        tEnd = 1.3;
    }

    AnisotropicSolver::TensorType type = AnisotropicSolver::TensorType::D10;
    if (dText == "D22.5") type = AnisotropicSolver::TensorType::D22_5;
    else if (dText == "D45") type = AnisotropicSolver::TensorType::D45;
    else if (dText == "D5") type = AnisotropicSolver::TensorType::D5;

    std::vector<int> Ns = {20, 40, 80, 160};
    std::vector<double> errors;


    std::ostringstream report;
    report << "\n===== EOC REPORT =====\n";
    report << "Coeff = " << coeffText.toStdString() << "\n";
    report << "Scheme = " << schemeText.toStdString() << "\n";
    report << "D = " << dText.toStdString() << "\n";
    report << "Time interval = [" << tStart << ", " << tEnd << "]\n";

    std::cout << "\n===== EOC REPORT =====" << std::endl;
    std::cout << "Coeff = " << coeffText.toStdString() << std::endl;
    std::cout << "Scheme = " << schemeText.toStdString() << "\n";
    std::cout << "D = " << dText.toStdString() << std::endl;
    std::cout << "Time interval = [" << tStart << ", " << tEnd << "]" << std::endl;

    try {
        for (int N : Ns) {
            std::cout << "Solving N = " << N << " ..." << std::endl;

            AnisotropicSolver solver;
            solver.setup(N, type);

            QString coeffText = coeffCombo_->currentText();

            if (coeffText == "DCM") {
                solver.setCoefficientType(AnisotropicSolver::CoefficientType::DCM);
            }
            else {
                solver.setCoefficientType(AnisotropicSolver::CoefficientType::ADCM);
            }

            QString schemeText = schemeCombo_->currentText();
            if (schemeText == "S1") {
                solver.setSchemeType(AnisotropicSolver::SchemeType::S1);
            }
            else if (schemeText == "S2") {
                solver.setSchemeType(AnisotropicSolver::SchemeType::S2);
            }
            else {
                solver.setSchemeType(AnisotropicSolver::SchemeType::Base);
            }
            solver.setTimeInterval(tStart, tEnd);
            solver.initializeU0();
            solver.computeBpq();
            solver.run();

            double err = solver.l2Error();
            errors.push_back(err);
        }
    }
    catch (const std::exception& e) {
        QMessageBox::warning(this, "Solver error", e.what());
        return;
    }

    for (int i = 0; i < (int)Ns.size(); ++i) {
        std::cout << "N = " << Ns[i]
                  << "    L2 = " << errors[i];

        report << "N = " << Ns[i]
               << "    L2 = " << errors[i];

        if (i > 0) {
            double eoc = std::log(errors[i - 1] / errors[i]) / std::log(2.0);

            std::cout << "    EOC = " << eoc;
            report << "    EOC = " << eoc;
        }

        std::cout << std::endl;
        report << "\n";
    }

    std::cout << "======================\n" << std::endl;
    report << "======================\n";

    // zapis do suboru
    std::ofstream outFile("eoc_report.txt", std::ios::app);
    if (outFile.is_open()) {
        outFile << report.str();
        outFile.close();
        std::cout << "EOC report saved to eoc_report.txt" << std::endl;
    }
    else {
        std::cout << "Warning: could not open eoc_report.txt for writing." << std::endl;
    }
}

void MainWindow::onSaveAnisotropicClicked() {
    const QString path = QFileDialog::getSaveFileName(
        this,
        "Save current anisotropic view",
        QString(),
        "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;BMP Image (*.bmp)"
    );

    if (path.isEmpty()) return;

    QPixmap pixmap;

    if (plotWidget_->isVisible()) {
        pixmap = plotWidget_->grab();
    }
    else {
        QPixmap labelPixmap = anisoInfoLabel_->pixmap();
        if (!labelPixmap.isNull()) {
            pixmap = labelPixmap;
        }
        else {
            QMessageBox::information(this, "Info", "Nie je co ulozit.");
            return;
        }
    }

    if (!pixmap.save(path)) {
        QMessageBox::warning(this, "Error", "Nepodarilo sa ulozit obrazok.");
        return;
    }

    QMessageBox::information(this, "Info", "Obrazok bol uspesne ulozeny.");
}

void MainWindow::onVectorSetU0Clicked() {
    vectorN_ = vectorNEdit_->text().toInt();
    if (vectorN_ <= 0) {
        QMessageBox::warning(this, "Error", "N must be positive.");
        return;
    }

    vectorNoisy_.assign(vectorN_ * vectorN_, 0.0);

    std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (double& v : vectorNoisy_) {
        v = dist(gen);
    }

    QImage img = makeScalarFieldImage(vectorNoisy_, vectorN_);

    if (!img.isNull()) {
        vectorImageLabel_->setPixmap(QPixmap::fromImage(img));
        vectorImageLabel_->setScaledContents(false);
        vectorImageLabel_->setAlignment(Qt::AlignCenter);
    }

    std::cout << "Vector u0 noise set. N = " << vectorN_ << std::endl;
}

void MainWindow::onVectorRunClicked() {
    if (vectorNoisy_.empty()) {
        QMessageBox::warning(this, "Vector field diffusion", "First click Set u0.");
        return;
    }

    const int N = vectorN_;

    const double tauFactor = vectorTauFactorEdit_->text().toDouble();
    const double k1 = vectorK1Edit_->text().toDouble();
    const double k2 = vectorK2Edit_->text().toDouble();
    const int steps = vectorStepsEdit_->text().toInt();

    try {
        VectorFieldImageSolver solver;

        solver.setTauFactor(tauFactor);
        solver.setup(N);
        solver.setDiffusionStrength(k1, k2);

        QString fieldText = vectorFieldCombo_->currentText();

        if (fieldText == "(1,1)") {
            solver.setFieldType(VectorFieldImageSolver::FieldType::Constant11);
        }
        else if (fieldText == "(-y,x)") {
            solver.setFieldType(VectorFieldImageSolver::FieldType::Rotation);
        }
        else {
            solver.setFieldType(VectorFieldImageSolver::FieldType::Custom);
        }

        solver.setInitialImage(vectorNoisy_);
        solver.run(steps);

        vectorResult_ = solver.solution();

        QImage img = makeScalarFieldImage(vectorResult_, solver.gridSize());

        if (!img.isNull()) {
            vectorImageLabel_->setPixmap(QPixmap::fromImage(img));
            vectorImageLabel_->setScaledContents(false);
            vectorImageLabel_->setAlignment(Qt::AlignCenter);
        }

        std::cout << "Vector field diffusion done!" << std::endl;
        std::cout << "N = " << N << std::endl;
        std::cout << "tauFactor = " << tauFactor << std::endl;
        std::cout << "tau = " << solver.tau() << std::endl;
        std::cout << "h = " << solver.h() << std::endl;
        std::cout << "k1 = " << k1 << std::endl;
        std::cout << "k2 = " << k2 << std::endl;
        std::cout << "steps = " << steps << std::endl;
    }
    catch (const std::exception& e) {
        QMessageBox::warning(this, "Vector solver error", e.what());
        return;
    }
}