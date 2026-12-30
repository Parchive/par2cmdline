##  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
##  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
##
##  Copyright (c) 2026 Michael Nightingale
##
##  par2cmdline is free software; you can redistribute it and/or modify
##  it under the terms of the GNU General Public License as published by
##  the Free Software Foundation; either version 2 of the License, or
##  (at your option) any later version.
##
##  par2cmdline is distributed in the hope that it will be useful,
##  but WITHOUT ANY WARRANTY; without even the implied warranty of
##  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
##  GNU General Public License for more details.
##
##  You should have received a copy of the GNU General Public License
##  along with this program; if not, write to the Free Software
##  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

cmake_minimum_required(VERSION 3.16)

project(par2cmdline
  VERSION 2.1.0
  DESCRIPTION "A PAR 2.0 compatible file verification and repair tool"
  HOMEPAGE_URL "https://github.com/Parchive/par2cmdline"
  LANGUAGES CXX
)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(PAR2_IS_TOP_LEVEL TRUE)
else()
  set(PAR2_IS_TOP_LEVEL FALSE)
endif()

if(PAR2_IS_TOP_LEVEL AND CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR
    "par2cmdline is built out of source: cmake -B build-cmake")
endif()

option(PAR2_BUILD_TOOL "Build the par2 command line tool" ${PAR2_IS_TOP_LEVEL})
option(PAR2_BUILD_TESTS "Build the test suite" ${PAR2_IS_TOP_LEVEL})
option(PAR2_INSTALL "Generate the install rules" ${PAR2_IS_TOP_LEVEL})
option(PAR2_KEEP_ASSERTS "Keep assert checks in optimised builds" OFF)
option(PAR2_SYSTEM_CXXOPTS "Build against the system's cxxopts rather than the copy in libs" OFF)
option(PAR2_REFERENCE_PROCESSOR "Build the library with its own processor" ON)
option(PAR2_REFERENCE_HASHER "Build the library with its own hasher" ON)
option(PAR2_REFERENCE_MD5 "Build the library with its own MD5 stream" ON)
set(PAR2_DEFAULT_THREADS 0 CACHE STRING "Threads to use where no count is given, 0 for one per CPU")
if(NOT DEFINED PAR2_BACKENDS)
  set(PAR2_BACKENDS "" CACHE STRING "Target which supplies the backends of the par2 tool, empty for the ones built in")
endif()

if(PAR2_BACKENDS AND NOT TARGET ${PAR2_BACKENDS})
  message(FATAL_ERROR "PAR2_BACKENDS must name a target defined before par2cmdline is added, not '${PAR2_BACKENDS}'")
endif()

foreach(backend PROCESSOR HASHER MD5)
  if(NOT PAR2_REFERENCE_${backend} AND NOT PAR2_BACKENDS AND (PAR2_BUILD_TOOL OR PAR2_BUILD_TESTS))
    message(FATAL_ERROR
      "PAR2_REFERENCE_${backend}=OFF leaves the tool and the tests without one: name a target which "
      "supplies it in PAR2_BACKENDS, or turn off PAR2_BUILD_TOOL and PAR2_BUILD_TESTS as well")
  endif()
endforeach()

if(PAR2_REFERENCE_HASHER AND NOT PAR2_REFERENCE_MD5)
  message(FATAL_ERROR
    "The library's own hasher needs its own MD5: turn off PAR2_REFERENCE_HASHER as well as PAR2_REFERENCE_MD5")
endif()

if(NOT PAR2_DEFAULT_THREADS MATCHES "^[0-9]+$")
  message(FATAL_ERROR "PAR2_DEFAULT_THREADS must be a whole number, not '${PAR2_DEFAULT_THREADS}'")
endif()

if(PAR2_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
    Debug Release RelWithDebInfo MinSizeRel)
endif()

# Take NDEBUG out of the optimised builds' flags
if(PAR2_KEEP_ASSERTS)
  foreach(config RELEASE RELWITHDEBINFO MINSIZEREL)
    string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_CXX_FLAGS_${config} "${CMAKE_CXX_FLAGS_${config}}")
  endforeach()
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)

# The language standard the probes and the targets are built with
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()
if(NOT DEFINED CMAKE_CXX_STANDARD_REQUIRED)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(NOT DEFINED CMAKE_CXX_EXTENSIONS)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

include(probes)

configure_file(cmake/config.h.in "${PROJECT_BINARY_DIR}/config.h")
configure_file(cmake/version.h.in "${PROJECT_BINARY_DIR}/include/par2/version.h")

find_package(Threads REQUIRED)

set(PAR2_OPTIMISED "$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>")

# The language and warnings every target is built with
function(par2_add_common_options target)
  target_compile_features(${target} PRIVATE cxx_std_14)

  if(MSVC)
    target_compile_options(${target} PRIVATE /utf-8)
  else()
    target_compile_options(${target} PRIVATE -Wall)
  endif()
endfunction()

# What a target built from the sources in src needs as well: their headers,
# config.h and large file offsets
function(par2_add_internal_options target)
  par2_add_common_options(${target})

  target_include_directories(${target} PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_BINARY_DIR}"
  )

  target_compile_definitions(${target} PRIVATE HAVE_CONFIG_H)

  if(NOT WIN32)
    target_compile_definitions(${target} PRIVATE
      _FILE_OFFSET_BITS=64
      _LARGEFILE_SOURCE
      _LARGE_FILES
    )
  endif()
endfunction()

function(par2_add_size_options target)
  if(MSVC)
    target_compile_options(${target} PRIVATE
      "$<${PAR2_OPTIMISED}:/Gy>"
      "$<${PAR2_OPTIMISED}:/Gw>"
    )
  else()
    target_compile_options(${target} PRIVATE
      "$<${PAR2_OPTIMISED}:-ffunction-sections>"
      "$<${PAR2_OPTIMISED}:-fdata-sections>"
    )
  endif()
endfunction()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
foreach(config ${CMAKE_CONFIGURATION_TYPES})
  string(TOUPPER "${config}" config)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${config} "${PROJECT_BINARY_DIR}")
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${config} "${PROJECT_BINARY_DIR}")
endforeach()

set(PAR2_PUBLIC_HEADERS
  include/par2/backends.h
  include/par2/hasher.h
  include/par2/libpar2.h
  include/par2/md5stream.h
  include/par2/processor.h
  include/par2/storage.h
  include/par2/types.h
)

add_library(libpar2 STATIC
  src/containerlimits.cpp src/containerlimits.h
  src/crc.cpp src/crc.h
  src/creatorpacket.cpp src/creatorpacket.h
  src/criticalpacket.cpp src/criticalpacket.h
  src/datablock.cpp src/datablock.h
  src/descriptionpacket.cpp src/descriptionpacket.h
  src/diskfile.cpp src/diskfile.h
  src/damageplan.cpp src/damageplan.h
  src/erasuresolutions.cpp src/erasuresolutions.h
  src/errorlog.h
  src/factoredprocessor.cpp src/factoredprocessor.h
  src/factormatrix.cpp src/factormatrix.h
  src/filechecksummer.cpp src/filechecksummer.h
  src/filenamematcher.cpp src/filenamematcher.h
  src/galois.cpp src/galois.h
  src/letype.h
  src/mainpacket.cpp src/mainpacket.h
  src/md5.cpp src/md5.h
  src/packetreader.cpp src/packetreader.h
  src/par2creator.cpp src/par2creator.h
  src/par2creatorsourcefile.cpp src/par2creatorsourcefile.h
  src/par2fileformat.cpp src/par2fileformat.h
  src/par2repairer.cpp src/par2repairer.h
  src/par2repairersourcefile.cpp src/par2repairersourcefile.h
  src/foreach_parallel.h
  src/bufferpool.h
  src/taskpool.h
  src/referencebackends.cpp src/referencebackends.h
  src/reference_hasher.h
  src/reference_md5stream.h
  src/reference_processor.h
  src/progressmeter.h
  src/recoverypacket.cpp src/recoverypacket.h
  src/reedsolomon.cpp src/reedsolomon.h
  src/regionrebuild.cpp src/regionrebuild.h
  src/storedfile.cpp src/storedfile.h
  src/unicodedata.h
  src/unicodefilenamepacket.cpp src/unicodefilenamepacket.h
  src/verificationhashtable.cpp src/verificationhashtable.h
  src/verificationpacket.cpp src/verificationpacket.h
  src/libpar2.cpp src/libpar2internal.h
  ${PAR2_PUBLIC_HEADERS}
)

add_library(par2::par2 ALIAS libpar2)

if(WIN32)
  target_sources(libpar2 PRIVATE src/utf8.cpp src/utf8.h)
endif()

set_target_properties(libpar2 PROPERTIES
  OUTPUT_NAME par2
  EXPORT_NAME par2
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(libpar2 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

par2_add_internal_options(libpar2)
par2_add_size_options(libpar2)

foreach(backend PROCESSOR HASHER MD5)
  if(NOT PAR2_REFERENCE_${backend})
    target_compile_definitions(libpar2 PRIVATE PAR2_NO_REFERENCE_${backend})
  endif()
endforeach()

# The language standard a consumer of the public headers needs
target_compile_features(libpar2 PUBLIC cxx_std_14)

target_link_libraries(libpar2 PUBLIC Threads::Threads ${PAR2_ATOMIC_LIBRARY})

add_subdirectory(libs)

add_library(par2cli STATIC
  src/cli.cpp
  src/commandline.cpp src/commandline.h
  src/par1fileformat.cpp src/par1fileformat.h
  src/par1repairer.cpp src/par1repairer.h
  src/par1repairersourcefile.cpp src/par1repairersourcefile.h
  include/par2/cli.h
)

add_library(par2::cli ALIAS par2cli)

if(WIN32)
  target_sources(par2cli PRIVATE src/wargs.cpp src/wargs.h)
endif()

set_target_properties(par2cli PROPERTIES
  OUTPUT_NAME par2cli
  EXPORT_NAME cli
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(par2cli PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

par2_add_internal_options(par2cli)
par2_add_size_options(par2cli)

target_link_libraries(par2cli PUBLIC libpar2 PRIVATE $<BUILD_INTERFACE:par2_cxxopts>)

if(PAR2_BUILD_TOOL)
  add_executable(par2
    src/par2cmdline.cpp
  )

  par2_add_common_options(par2)

  if(MINGW)
    target_link_options(par2 PRIVATE -municode)
  endif()

  par2_add_size_options(par2)

  if(MSVC)
    target_link_options(par2 PRIVATE
      "$<${PAR2_OPTIMISED}:/OPT:REF>"
      "$<${PAR2_OPTIMISED}:/OPT:ICF>"
    )
  elseif(APPLE)
    target_link_options(par2 PRIVATE "$<${PAR2_OPTIMISED}:-Wl,-dead_strip>")
  else()
    target_link_options(par2 PRIVATE "$<${PAR2_OPTIMISED}:-Wl,--gc-sections>")
  endif()

  target_link_libraries(par2 PRIVATE par2cli)

  if(PAR2_BACKENDS)
    target_compile_definitions(par2 PRIVATE PAR2_SUPPLIED_BACKENDS)
    target_link_libraries(par2 PRIVATE ${PAR2_BACKENDS})
  endif()
endif()

if(PAR2_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(PAR2_INSTALL)
  include(CMakePackageConfigHelpers)

  install(TARGETS libpar2 par2cli
    EXPORT par2-targets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  )

  install(DIRECTORY include/par2 DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES "${PROJECT_BINARY_DIR}/include/par2/version.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/par2")

  install(EXPORT par2-targets
    FILE par2-targets.cmake
    NAMESPACE par2::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/par2"
  )

  configure_package_config_file(
    cmake/par2-config.cmake.in
    "${PROJECT_BINARY_DIR}/par2-config.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/par2"
  )

  write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/par2-config-version.cmake"
    COMPATIBILITY SameMajorVersion
  )

  install(FILES
    "${PROJECT_BINARY_DIR}/par2-config.cmake"
    "${PROJECT_BINARY_DIR}/par2-config-version.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/par2"
  )

  if(PAR2_BUILD_TOOL)
    install(TARGETS par2 RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(FILES man/par2.1 DESTINATION "${CMAKE_INSTALL_MANDIR}/man1")

    if(WIN32)
      set(PAR2_SYMLINK_ALIASES OFF)
    else()
      set(PAR2_SYMLINK_ALIASES ON)
    endif()
    configure_file(
      cmake/install-aliases.cmake.in
      "${PROJECT_BINARY_DIR}/install-aliases.cmake"
      @ONLY
    )
    install(SCRIPT "${PROJECT_BINARY_DIR}/install-aliases.cmake")
  endif()
endif()
