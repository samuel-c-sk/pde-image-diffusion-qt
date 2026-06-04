#pragma once

#include <QWidget>
#include <vector>

class PlotWidget : public QWidget {
    Q_OBJECT

public:
    explicit PlotWidget(QWidget* parent = nullptr);

    void setCurves(const std::vector<double>& x,
                   const std::vector<double>& y1,
                   const std::vector<double>& y2);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::vector<double> x_;
    std::vector<double> y1_; // numerical
    std::vector<double> y2_; // exact
};