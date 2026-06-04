# PDE Image Diffusion Qt App

Desktop application written in C++ and Qt for experimenting with PDE-based image processing and numerical diffusion methods.

The project focuses on image restoration and smoothing using diffusion equations. It provides a graphical interface where the user can add artificial noise to grayscale images, reconstruct damaged pixels, apply smoothing, and experiment with anisotropic and vector-field-driven diffusion models.

The application was created as a university numerical analysis project and combines numerical methods, sparse linear algebra, and interactive visualization in a Qt desktop GUI.

## What the application does

This application demonstrates how diffusion-based partial differential equations can be used for image processing tasks.

In image processing, diffusion methods can be used to smooth images, reduce noise, or reconstruct missing and corrupted parts of an image. Instead of modifying pixels independently, the image is treated as a numerical grid and processed using iterative numerical schemes.

The project includes three main parts:

### 1. Image restoration and smoothing

The application can load a grayscale image, add random pixel noise, and then attempt to reconstruct or smooth the image using numerical diffusion methods.

This part demonstrates how damaged image data can be improved by propagating information from neighbouring pixels.

### 2. Anisotropic diffusion

The anisotropic diffusion module solves diffusion problems where the diffusion strength and direction can vary depending on a selected tensor and coefficient type.

Unlike standard smoothing, anisotropic diffusion can behave differently in different directions. This makes it useful for experiments where direction-dependent behaviour is important.

The module allows the user to configure parameters such as:

- grid size,
- tensor type,
- coefficient type,
- numerical scheme,
- time step,
- number of iterations.

It also includes error and EOC experiments for comparing numerical accuracy.

### 3. Vector field image diffusion

The vector field diffusion module applies diffusion driven by a selected vector field. The user can configure vector field parameters and diffusion strengths to observe how the image evolves under directional diffusion.

This part is useful for visualizing how vector fields can influence image smoothing and reconstruction.

## Features

- Load and process grayscale images.
- Add random pixel noise to images.
- Restore corrupted image pixels.
- Smooth images using diffusion-based methods.
- Run anisotropic diffusion experiments.
- Configure grid size, tensor type, coefficient type and numerical scheme.
- Run error and EOC experiments.
- Apply vector-field-driven image diffusion.
- Visualize numerical and exact solution cross-sections.
- Interactive Qt GUI with plotting support.

## Tech stack

- C++17
- Qt Widgets
- Eigen sparse linear algebra
- CMake

## Project structure

text . ├── CMakeLists.txt ├── README.md ├── .gitignore └── src/     ├── main.cpp     ├── MainWindow.cpp / MainWindow.h     ├── PlotWidget.cpp / PlotWidget.h     ├── AnisotropicSolver.cpp / AnisotropicSolver.h     └── VectorFieldImageSolver.cpp / VectorFieldImageSolver.h 

## Requirements

Install:

- CMake 3.16+
- C++17 compiler
- Qt 5 or Qt 6 with Widgets module
- Eigen3

### Ubuntu / Debian example

bash sudo apt update sudo apt install build-essential cmake qtbase5-dev libeigen3-dev 

For Qt 6, install the corresponding Qt 6 development packages instead.

## Build

bash cmake -S . -B build cmake --build build 

Run the application:

bash ./build/PDEImageDiffusionQt 

On Windows or macOS, the project can also be opened and built using Qt Creator.

## Usage

1. Open the application.
2. Use the Image Restoration tab to load an image, add noise, reconstruct damaged pixels, or smooth the image.
3. Use the Anisotropic Diffusion tab to configure numerical parameters and run diffusion or EOC experiments.
4. Use the Vector Field Diffusion tab to run diffusion influenced by a selected vector field.
5. Use the plots to compare numerical and exact solution cross-sections where available.

## Notes

This project was created as a university numerical analysis project focused on PDE-based image processing, anisotropic diffusion, vector field diffusion, and numerical solution of diffusion equations.
