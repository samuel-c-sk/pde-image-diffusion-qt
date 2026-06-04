#include "PlotWidget.h"

#include <QPainter>
#include <QPen>
#include <QFontMetrics>
#include <algorithm>
#include <cmath>

PlotWidget::PlotWidget(QWidget* parent)
    : QWidget(parent)
{
    setMinimumSize(640, 420);
    setStyleSheet("background-color: #f5f5f5;");
}

void PlotWidget::setCurves(const std::vector<double>& x,
                           const std::vector<double>& y1,
                           const std::vector<double>& y2)
{
    x_ = x;
    y1_ = y1;
    y2_ = y2;
    update();
}

void PlotWidget::paintEvent(QPaintEvent* /*event*/) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);

    p.fillRect(rect(), QColor(245, 245, 245));

    const int left = 70;
    const int right = 20;
    const int top = 20;
    const int bottom = 60;

    QRect plotRect(left, top, width() - left - right, height() - top - bottom);

    p.setPen(QPen(Qt::black, 1));
    p.drawRect(plotRect);

    if (x_.empty() || y1_.empty() || y2_.empty()) {
        p.drawText(rect(), Qt::AlignCenter, "No plot data");
        return;
    }

    double xmin = *std::min_element(x_.begin(), x_.end());
    double xmax = *std::max_element(x_.begin(), x_.end());

    double ymin = y1_[0];
    double ymax = y1_[0];

    for (double v : y1_) {
        ymin = std::min(ymin, v);
        ymax = std::max(ymax, v);
    }
    for (double v : y2_) {
        ymin = std::min(ymin, v);
        ymax = std::max(ymax, v);
    }

    if (std::abs(ymax - ymin) < 1e-14) {
        ymax = ymin + 1.0;
    }

    auto mapX = [&](double x) {
        return plotRect.left() + (x - xmin) / (xmax - xmin) * plotRect.width();
    };

    auto mapY = [&](double y) {
        return plotRect.bottom() - (y - ymin) / (ymax - ymin) * plotRect.height();
    };

    // axes labels
    p.setPen(Qt::black);
    p.drawText(width()/2 - 20, height() - 20, "x1");

    p.save();
    p.translate(20, height()/2 + 40);
    p.rotate(-90);
    p.drawText(0, 0, "u(x1, x2=0, t=0.3)");
    p.restore();

    // x ticks
    for (int k = 0; k <= 4; ++k) {
        double xv = xmin + (xmax - xmin) * k / 4.0;
        int px = static_cast<int>(mapX(xv));
        p.drawLine(px, plotRect.bottom(), px, plotRect.bottom() + 5);
        p.drawText(px - 18, plotRect.bottom() + 22, QString::number(xv, 'f', 2));
    }

    // y ticks
    for (int k = 0; k <= 4; ++k) {
        double yv = ymin + (ymax - ymin) * k / 4.0;
        int py = static_cast<int>(mapY(yv));
        p.drawLine(plotRect.left() - 5, py, plotRect.left(), py);
        p.drawText(5, py + 5, QString::number(yv, 'f', 2));
    }

    // numerical = red
    p.setPen(QPen(Qt::red, 2));
    for (int i = 1; i < (int)x_.size(); ++i) {
        p.drawLine(
            QPointF(mapX(x_[i-1]), mapY(y1_[i-1])),
            QPointF(mapX(x_[i]),   mapY(y1_[i]))
        );
    }

    // exact = blue
    p.setPen(QPen(Qt::blue, 2));
    for (int i = 1; i < (int)x_.size(); ++i) {
        p.drawLine(
            QPointF(mapX(x_[i-1]), mapY(y2_[i-1])),
            QPointF(mapX(x_[i]),   mapY(y2_[i]))
        );
    }

    // legend
    QRect legendRect(width() - 170, 20, 150, 60);
    p.setPen(Qt::black);
    p.drawRect(legendRect);

    p.setPen(QPen(Qt::red, 2));
    p.drawLine(legendRect.left() + 10, legendRect.top() + 20,
               legendRect.left() + 50, legendRect.top() + 20);
    p.setPen(Qt::black);
    p.drawText(legendRect.left() + 60, legendRect.top() + 25, "Numerical");

    p.setPen(QPen(Qt::blue, 2));
    p.drawLine(legendRect.left() + 10, legendRect.top() + 40,
               legendRect.left() + 50, legendRect.top() + 40);
    p.setPen(Qt::black);
    p.drawText(legendRect.left() + 60, legendRect.top() + 45, "Exact");
}