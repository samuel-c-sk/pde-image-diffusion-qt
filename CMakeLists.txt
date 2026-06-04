cmake_minimum_required(VERSION 3.16)

project(PDEImageDiffusionQt VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)
find_package(Eigen3 REQUIRED NO_MODULE)

add_executable(PDEImageDiffusionQt
    src/main.cpp
    src/MainWindow.cpp
    src/MainWindow.h
    src/PlotWidget.cpp
    src/PlotWidget.h
    src/AnisotropicSolver.cpp
    src/AnisotropicSolver.h
    src/VectorFieldImageSolver.cpp
    src/VectorFieldImageSolver.h
)

target_link_libraries(PDEImageDiffusionQt PRIVATE
    Qt${QT_VERSION_MAJOR}::Widgets
    Eigen3::Eigen
)

if(WIN32)
    set_target_properties(PDEImageDiffusionQt PROPERTIES WIN32_EXECUTABLE TRUE)
endif()
