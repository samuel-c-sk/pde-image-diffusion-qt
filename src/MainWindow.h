#pragma once

#include <QMainWindow>
#include <QImage>

#include <vector>
#include <cstdint>

class QLabel;
class QPushButton;
class QLineEdit;
class QComboBox;
class QTabWidget;
class PlotWidget;

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);

private slots:
    void onLoadClicked();
    void onNoiseClicked();
    void onReconstructClicked();
    void onSmoothClicked();
    void onSaveClicked();

    void onSetU0Clicked();
    void onRunAnisotropicClicked();
    void onRunEOCClicked();
    void onSaveAnisotropicClicked();

    void onVectorSetU0Clicked();
    void onVectorRunClicked();

private:
    bool ensureImageLoaded() const;
    void showImage(const QImage& img);
    QImage makeScalarFieldImage(const std::vector<double>& u, int N);
    void showCrossSection();

private:
    // ---------- Tabs ----------
    QTabWidget* tabs_ = nullptr;

    // ---------- Image Restoration TAB ----------
    QLabel* imageLabel_ = nullptr;

    QPushButton* loadBtn_ = nullptr;
    QPushButton* noiseBtn_ = nullptr;
    QPushButton* reconBtn_ = nullptr;
    QPushButton* smoothBtn_ = nullptr;
    QPushButton* saveBtn_ = nullptr;

    QLineEdit* percentEdit_ = nullptr;
    QLineEdit* lambdaEdit_ = nullptr;
    QComboBox* schemeCombo_ = nullptr;

    int w_ = 0;
    int h_ = 0;

    QImage originalImg_;
    QImage noisyImg_;
    QImage reconImg_;
    QImage displayedImg_;

    std::vector<uint8_t> original1D_;
    std::vector<uint8_t> noisy1D_;
    std::vector<uint8_t> recon1D_;
    std::vector<uint8_t> mask_;

    // ---------- Anisotropic Diffusion TAB ----------
    QLabel* anisoInfoLabel_ = nullptr;

    QComboBox* nCombo_ = nullptr;
    QComboBox* dCombo_ = nullptr;
    QComboBox* timeCombo_ = nullptr;

    QPushButton* setU0Btn_ = nullptr;
    QPushButton* runAnisoBtn_ = nullptr;

    std::vector<double> anisoInit_;
    std::vector<double> anisoNum_;
    std::vector<double> anisoExact_;
    int anisoN_ = 0;

    PlotWidget* plotWidget_ = nullptr;
    QComboBox* viewCombo_ = nullptr;
    QComboBox* coeffCombo_ = nullptr;

    QPushButton* runEOCBtn_ = nullptr;

    QPushButton* saveAnisoBtn_ = nullptr;

    // Vector field diffusion tab
    QWidget* vectorTab_ = nullptr;
    QLabel* vectorImageLabel_ = nullptr;

    QLineEdit* vectorNEdit_ = nullptr;
    QComboBox* vectorFieldCombo_ = nullptr;

    QLineEdit* vectorTauFactorEdit_ = nullptr;
    QLineEdit* vectorK1Edit_ = nullptr;
    QLineEdit* vectorK2Edit_ = nullptr;
    QLineEdit* vectorStepsEdit_ = nullptr;

    QPushButton* vectorSetU0Btn_ = nullptr;
    QPushButton* vectorRunBtn_ = nullptr;

    std::vector<double> vectorImage_;
    std::vector<double> vectorNoisy_;
    std::vector<double> vectorResult_;

    int vectorN_ = 0;
};