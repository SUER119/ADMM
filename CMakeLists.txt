cmake_minimum_required(VERSION 3.24)
add_definitions( -DWIN32)
set(ENV{GMP_DIR} "D:/tool/vcpkg/installed/x64-windows")

project(admm_elasticity LANGUAGES C CXX CUDA)

SET(CUDA_SEPARABLE_COMPILATION ON)

set(CMAKE_CXX_STANDARD 17)
# set(CMAKE_CXX_FLAGS "/O2 /MP /EHsc /openmp:llvm")
set(CMAKE_CXX_FLAGS "/O2 /MP /EHsc /openmp:llvm /favor:INTEL64")
# set(CMAKE_CXX_FLAGS )

add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")

set(CONFIG_IN_DIR "${PROJECT_SOURCE_DIR}/cmake.in")
configure_file(
"${CONFIG_IN_DIR}/src_config.h.in"
${PROJECT_BINARY_DIR}/config/src_config.h)

list(PREPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

set(embree_DIR "D:\\Libs\\embree\\lib\\cmake\\embree-4.4.0")
# set(embree_DIR "C:\\local\\embree-4.3.0.x64.windows")
# set(ZLIB_ROOT "F:\\PBA\\ALIBS\\zlib_install")
set(ZLIB_USE_STATIC_LIBS ON)
set(ZLIB_INCLUDE_DIR "D:/tool/vcpkg/installed/x64-windows/include")
# deps
include(eigen)
include(libigl)
igl_include(predicates)
include(mshio)
include(tomlplusplus)
include(argparse)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/polyscope")
find_package(TBB REQUIRED)
find_package(embree 4 REQUIRED)
find_package(ZLIB REQUIRED)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ccd")


# set(MKL_ARCH intel64)
# set(MKL_INTERFACE lp64)
# find_package(MKL CONFIG REQUIRED PATHS $ENV{MKLROOT})

file(GLOB
SOURCE_FILES
src/solver/*.cpp
src/constraint/*.cpp
src/mutils/*.cpp
src/contact/*.cpp
src/contact/simpleBVH/*.cpp
src/mesh/*.cpp
src/mediator/*.cpp
# src/solver/*.cu
# src/constraint/*.cu
# src/mutils/*.cu
# src/contact/*.cu
# src/mesh/*.cu
# src/mediator/*.cu
)

file(GLOB
HEADER_FILES
src/solver/*.h
src/constraint/*.h
src/mutils/*.h
src/contact/*.h
src/contact/simpleBVH/*.hpp
src/mesh/*.h
src/mediator/*.h
)

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR}
    FILES ${HEADER_FILES} ${SOURCE_FILES} 
)

include_directories(
    ${PROJECT_BINARY_DIR}/config src
    )

# add_executable(triangle
# ${HEADER_FILES} ${SOURCE_FILES} "src/triangle.cpp")
# target_link_libraries(triangle igl::core polyscope TBB::tbb Eigen3::Eigen mshio::mshio embree)

# add_executable(tetrahedral
# ${HEADER_FILES} ${SOURCE_FILES} "src/tetrahedral.cpp")
# target_link_libraries(tetrahedral polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree)

# add_executable(twobody
# ${HEADER_FILES} ${SOURCE_FILES} "src/twobody.cpp")
# target_link_libraries(twobody polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree)

add_executable(${PROJECT_NAME}
${HEADER_FILES} ${SOURCE_FILES} "src/main.cpp")
# target_link_libraries(test polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse )
target_link_libraries(${PROJECT_NAME}
polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse ccd::double ZLIB::ZLIB)
# target_link_libraries(test polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse MKL::MKL)

# find_package(GMP)
# add_executable(aaa
# "src/solver/test.cu" "src/a.cpp")
# # target_link_libraries(test polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse )
# # target_link_libraries(aaa polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse gmp::gmp)
# target_link_libraries(aaa polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse ccd::double)
# # target_link_libraries(aaa polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse igl::predicates)
# # target_link_libraries(test polyscope igl::core TBB::tbb Eigen3::Eigen mshio::mshio embree tomlplusplus::tomlplusplus argparse MKL::MKL)

set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_ARCHITECTURES native)
# set_property(TARGET aaa PROPERTY CUDA_ARCHITECTURES native)
# set_property(TARGET triangle PROPERTY CUDA_ARCHITECTURES native)
# set_property(TARGET tetrahedral PROPERTY CUDA_ARCHITECTURES native)
# set_property(TARGET twobody PROPERTY CUDA_ARCHITECTURES native)
