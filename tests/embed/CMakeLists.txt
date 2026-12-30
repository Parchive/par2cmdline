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

# Embeds par2cmdline as an application does, and builds the par2 tool with the
# application's own backends. The PAR2_REFERENCE_ options leave the library's out:
#
#   cmake -S tests/embed -B out/embed -DPAR2_REFERENCE_PROCESSOR=OFF
#   cmake --build out/embed
#   ctest --test-dir out/embed

cmake_minimum_required(VERSION 3.16)

project(par2_embed LANGUAGES CXX)

enable_testing()

add_library(own_backends STATIC
  supplied_backends.cpp own_backends.h
  ../../src/md5.cpp
  ../../src/reedsolomon.cpp
)
target_include_directories(own_backends PRIVATE ../../src "${CMAKE_CURRENT_BINARY_DIR}/par2cmdline")
target_compile_definitions(own_backends PRIVATE HAVE_CONFIG_H)
target_link_libraries(own_backends PUBLIC par2::par2)

set(PAR2_BUILD_TOOL ON)
set(PAR2_BUILD_TESTS ON)
set(PAR2_BACKENDS own_backends)
add_subdirectory(../.. par2cmdline)

# The tool reports a matrix only for a processor which does not solve its own
add_test(NAME supplied_backends_setup
  COMMAND "${CMAKE_COMMAND}" -E remove -f supplied.par2 supplied.vol0+2.par2)
add_test(NAME supplied_backends
  COMMAND par2 create -s1024 -c2 -n1 -B "${CMAKE_CURRENT_SOURCE_DIR}" supplied.par2 "${CMAKE_CURRENT_SOURCE_DIR}/own_backends.h")
set_tests_properties(supplied_backends_setup PROPERTIES FIXTURES_SETUP supplied_set)
set_tests_properties(supplied_backends PROPERTIES
  FIXTURES_REQUIRED supplied_set
  FAIL_REGULAR_EXPRESSION "Computing Reed Solomon matrix")

# Uses the library directly, with only the backends left out of it supplied
add_executable(embed_test embed_test.cpp)
target_include_directories(embed_test PRIVATE ../../src "${CMAKE_CURRENT_BINARY_DIR}/par2cmdline")
target_compile_definitions(embed_test PRIVATE HAVE_CONFIG_H)
target_link_libraries(embed_test PRIVATE own_backends)
add_test(NAME embed_test COMMAND embed_test)

set(leftout "")
foreach(backend PROCESSOR HASHER MD5)
  target_compile_definitions(embed_test PRIVATE
    "WITHOUT_${backend}=$<NOT:$<BOOL:${PAR2_REFERENCE_${backend}}>>")
  if(NOT PAR2_REFERENCE_${backend})
    list(APPEND leftout ${backend})
  endif()
endforeach()

if(leftout AND NOT WIN32)
  add_test(NAME embed_symbols
    COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/check_symbols"
      "$<TARGET_FILE:libpar2>" "$<TARGET_FILE:par2cli>" ${leftout})
endif()
