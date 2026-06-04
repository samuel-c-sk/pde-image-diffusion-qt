# PDE Image Diffusion Qt App

Desktop application written in **C++** and **Qt** for experiments with PDE-based image processing and numerical diffusion methods.

## Features

- Image restoration with random pixel noise and reconstruction.
- Smoothing of grayscale images.
- Anisotropic diffusion experiments with selectable grid size, tensor, coefficient type and numerical scheme.
- Error / EOC experiments for anisotropic diffusion.
- Vector field based image diffusion with configurable vector field and diffusion strengths.
- Simple Qt GUI with plotting support for numerical vs. exact solution cross-sections.

## Tech stack

- C++17
- Qt Widgets
- Eigen sparse linear algebra
- CMake

## Project structure

```text
.
├── CMakeLists.txt
├── README.md
├── .gitignore
└── src/
    ├── main.cpp
    ├── MainWindow.cpp / MainWindow.h
    ├── PlotWidget.cpp / PlotWidget.h
    ├── AnisotropicSolver.cpp / AnisotropicSolver.h
    └── VectorFieldImageSolver.cpp / VectorFieldImageSolver.h
```

## Requirements

Install:

- CMake 3.16+
- C++17 compiler
- Qt 5 or Qt 6 with Widgets module
- Eigen3

### Ubuntu / Debian example

```bash
sudo apt update
sudo apt install build-essential cmake qtbase5-dev libeigen3-dev
```

For Qt 6, install the corresponding Qt 6 development packages instead.

## Build

```bash
cmake -S . -B build
cmake --build build
```

Run the application:

```bash
./build/PDEImageDiffusionQt
```

On Windows, run the generated executable from the build directory or open the folder in Qt Creator and build it there.

## Usage

1. Open the application.
2. Use the **Image Restoration** tab to load an image, add noise, reconstruct or smooth it.
3. Use the **Anisotropic Diffusion** tab to select numerical parameters and run diffusion / EOC experiments.
4. Use the **Vector Field Diffusion** tab to run diffusion driven by a selected vector field.

## Notes

This project was created as a university numerical analysis project focused on PDE-based image processing and diffusion methods.
