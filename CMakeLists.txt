cmake_minimum_required(VERSION 3.10)
set(CMAKE_CXX_COMPILER "/usr/bin/g++-13")
project(FenrirEyes)

include(GNUInstallDirs)

set(OpenCV_FIND_REQUIRED_COMPONENTS core imgproc highgui)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(dv-processing REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui viz calib3d)
find_package(cppzmq REQUIRED)
find_package(fmt REQUIRED)

# Find cnpy manually
find_path(cnpy_INCLUDE_DIR NAMES cnpy.h PATHS /usr/local/include)
find_library(cnpy_LIBRARY NAMES cnpy PATHS /usr/local/lib)

if(cnpy_INCLUDE_DIR AND cnpy_LIBRARY)
    add_library(cnpy_imported UNKNOWN IMPORTED)
    set_target_properties(cnpy_imported PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ${cnpy_INCLUDE_DIR}
        IMPORTED_LOCATION ${cnpy_LIBRARY}
    )
else()
    message(FATAL_ERROR "cnpy not found")
endif()

add_library(FenrirEyes
    src/calibData.cpp
    src/cameraCapture.cpp
    src/imageRepresentation.cpp
    src/disparityEstimation.cpp
    include/sender.hpp)
target_include_directories(FenrirEyes PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(FenrirEyes PROPERTIES PUBLIC_HEADER
    include/FenrirEyes.h
    include/calibData.h
    include/cameraCapture.h
    include/disparityEstimation.h
    include/imageRepresentation.h
)

add_executable(Viewer src/viewer.cpp
    src/calibData.cpp
    src/cameraCapture.cpp
    src/imageRepresentation.cpp)
target_include_directories(Viewer PRIVATE include)

add_executable(DepthDemo src/depthDemo.cpp
    src/calibData.cpp
    src/cameraCapture.cpp
    src/imageRepresentation.cpp
    src/disparityEstimation.cpp
    src/visualization.cpp)
target_include_directories(DepthDemo PRIVATE include)

add_executable(VisClient src/visualizationClient.cpp
    src/calibData.cpp
    src/visualization.cpp)
target_include_directories(VisClient PRIVATE include)

add_executable(IMUBias src/printImuBias.cpp)

target_link_libraries(FenrirEyes PUBLIC
    dv::processing
    ${OpenCV_LIBS}    # Changed from opencv_core
    Eigen3::Eigen
    cnpy_imported
    Boost::program_options
    fmt::fmt
)

target_link_libraries(Viewer PUBLIC
    dv::processing
    ${OpenCV_LIBS}    # Changed from opencv_core
    Eigen3::Eigen
    cnpy_imported
    Boost::program_options
    cppzmq
    fmt::fmt
)

target_link_libraries(DepthDemo PUBLIC
    dv::processing
    ${OpenCV_LIBS}    # Changed from opencv_core
    Eigen3::Eigen
    cnpy_imported
    Boost::program_options
    cppzmq
    fmt::fmt
)

target_link_libraries(VisClient PUBLIC
    dv::processing
    ${OpenCV_LIBS}    # Changed from opencv_core
    cnpy_imported
    Boost::program_options
    cppzmq
    fmt::fmt
)

target_link_libraries(IMUBias PUBLIC
    dv::processing
)

install(TARGETS FenrirEyes
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")