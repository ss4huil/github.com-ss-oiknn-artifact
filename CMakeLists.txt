cmake_minimum_required(VERSION 3.13)
project(oiknn)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Vendored EzPC FSS dependency
set(EZPC_FSS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/EzPC-FSS/src)

include_directories(${EZPC_FSS_SRC})
include_directories(${EZPC_FSS_SRC}/deps/cryptoTools)

find_package(Threads REQUIRED)
find_package(Eigen3 3.3 REQUIRED)
find_package(OpenMP)

if(OpenMP_CXX_FOUND)
    set(OPENMP_LIBS OpenMP::OpenMP_CXX)
else()
    set(OPENMP_LIBS)
endif()

# EzPC FSS sources + our fixed-key / rank helpers
set(FSS_SOURCES
    ${EZPC_FSS_SRC}/dcf.cpp
    ${EZPC_FSS_SRC}/utils.cpp
    ${EZPC_FSS_SRC}/pubdiv.cpp
    ${EZPC_FSS_SRC}/spline.cpp
    ${EZPC_FSS_SRC}/mult.cpp
    ${EZPC_FSS_SRC}/add.cpp
    ${EZPC_FSS_SRC}/conv.cpp
    ${EZPC_FSS_SRC}/prng.cpp
    ${EZPC_FSS_SRC}/input_prng.cpp
    ${EZPC_FSS_SRC}/comms.cpp
    ${EZPC_FSS_SRC}/lib.cpp
    ${EZPC_FSS_SRC}/api.cpp
    ${EZPC_FSS_SRC}/api_varied.cpp
    ${EZPC_FSS_SRC}/deps/cryptoTools/cryptoTools/Common/Defines.cpp
    ${EZPC_FSS_SRC}/deps/cryptoTools/cryptoTools/Common/Log.cpp
    ${EZPC_FSS_SRC}/deps/cryptoTools/cryptoTools/Crypto/AES.cpp
    ${EZPC_FSS_SRC}/deps/cryptoTools/cryptoTools/Crypto/PRNG.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/fk_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/rank_protocol.cpp
)

add_library(fss_bench STATIC ${FSS_SOURCES})
target_link_libraries(fss_bench PRIVATE Threads::Threads Eigen3::Eigen)
target_compile_options(fss_bench PRIVATE
    -std=c++17
    -march=native
    -O3
    -Wno-parentheses-equality
    -Wno-ignored-attributes
    -maes
    -msse2
    -msse4.1
    -mpclmul
    -fopenmp
    -fPIC
)

add_executable(test_rect_knn_e2e_network src/test_rect_knn_e2e_network.cpp)
target_link_libraries(test_rect_knn_e2e_network fss_bench Threads::Threads Eigen3::Eigen ${OPENMP_LIBS})
target_compile_options(test_rect_knn_e2e_network PRIVATE
    -std=c++17
    -march=native
    -O3
    -maes
    -mpclmul
    -fopenmp
)
