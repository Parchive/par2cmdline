//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2026 Michael Nightingale
//
//  par2cmdline is free software; you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation; either version 2 of the License, or
//  (at your option) any later version.
//
//  par2cmdline is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program; if not, write to the Free Software
//  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

#include <iostream>
#include <vector>

#include "libpar2internal.h"

using namespace par2;

static const u64 MiB = 1024 * 1024;
static const u64 plenty = (u64)1 << 40;

static bool Expect(const char *what, const std::vector<u64> &got, const std::vector<u64> &want)
{
  if (got == want)
    return true;

  std::cerr << what << ": got";
  for (u64 offset : got)
    std::cerr << ' ' << offset;
  std::cerr << ", want";
  for (u64 offset : want)
    std::cerr << ' ' << offset;
  std::cerr << std::endl;

  return false;
}

// A range shorter than two chunks of 4 MiB is searched whole
int test1() {
  const u64 start = 1000;

  if (!Expect("empty range", PlanSearchChunks(start, start, 4096, 8, plenty), {start, start}))
    return 1;
  if (!Expect("one block", PlanSearchChunks(start, start + 4096, 4096, 8, plenty), {start, start + 4096}))
    return 1;
  if (!Expect("just short of two chunks", PlanSearchChunks(start, start + 8 * MiB - 1, 4096, 8, plenty),
              {start, start + 8 * MiB - 1}))
    return 1;

  return 0;
}

// A range is cut into as many chunks of at least 4 MiB as fit, of equal size
// to within a byte
int test2() {
  if (!Expect("two chunks", PlanSearchChunks(0, 8 * MiB, 4096, 8, plenty), {0, 4 * MiB, 8 * MiB}))
    return 1;
  if (!Expect("three chunks", PlanSearchChunks(7, 7 + 12 * MiB + 2, 4096, 8, plenty),
              {7, 7 + 4 * MiB, 7 + 8 * MiB + 1, 7 + 12 * MiB + 2}))
    return 1;
  if (!Expect("four chunks", PlanSearchChunks(0, 16 * MiB, 768000, 8, plenty),
              {0, 4 * MiB, 8 * MiB, 12 * MiB, 16 * MiB}))
    return 1;

  return 0;
}

// A chunk holds at least four blocks
int test3() {
  const u64 blocksize = 3 * MiB;

  if (!Expect("short of two chunks of four blocks", PlanSearchChunks(0, 24 * MiB - 1, blocksize, 8, plenty),
              {0, 24 * MiB - 1}))
    return 1;
  if (!Expect("two chunks of four blocks", PlanSearchChunks(0, 24 * MiB, blocksize, 8, plenty),
              {0, 12 * MiB, 24 * MiB}))
    return 1;

  return 0;
}

// No more chunks are made than asked for, and asking for none makes one
int test4() {
  if (!Expect("capped at 8", PlanSearchChunks(0, 512 * MiB, 4096, 8, plenty),
              {0, 64 * MiB, 128 * MiB, 192 * MiB, 256 * MiB, 320 * MiB, 384 * MiB, 448 * MiB, 512 * MiB}))
    return 1;
  if (!Expect("capped at 3", PlanSearchChunks(0, 30 * MiB, 4096, 3, plenty), {0, 10 * MiB, 20 * MiB, 30 * MiB}))
    return 1;
  if (!Expect("none asked for", PlanSearchChunks(0, 30 * MiB, 4096, 0, plenty), {0, 30 * MiB}))
    return 1;

  return 0;
}

// Fewer chunks are made when that many would not fit in the memory given,
// each needing room for two blocks and for 32 bytes for each of its blocks and
// 1024 more
int test5() {
  const u64 length = 32 * MiB;

  if (!Expect("eight fit", PlanSearchChunks(0, length, 4096, 8, 589824),
              {0, 4 * MiB, 8 * MiB, 12 * MiB, 16 * MiB, 20 * MiB, 24 * MiB, 28 * MiB, 32 * MiB}))
    return 1;
  if (!Expect("seven fit", PlanSearchChunks(0, length, 4096, 8, 589823),
              {0, 4793490, 9586980, 14380470, 19173961, 23967451, 28760941, 32 * MiB}))
    return 1;
  if (!Expect("three fit", PlanSearchChunks(0, length, 4096, 8, 400000),
              {0, 11184810, 22369621, 32 * MiB}))
    return 1;
  if (!Expect("none fit", PlanSearchChunks(0, length, 4096, 8, 0), {0, 32 * MiB}))
    return 1;

  return 0;
}

int main() {
  if (test1()) {
    std::cerr << "FAILED: test1" << std::endl;
    return 1;
  }
  if (test2()) {
    std::cerr << "FAILED: test2" << std::endl;
    return 1;
  }
  if (test3()) {
    std::cerr << "FAILED: test3" << std::endl;
    return 1;
  }
  if (test4()) {
    std::cerr << "FAILED: test4" << std::endl;
    return 1;
  }
  if (test5()) {
    std::cerr << "FAILED: test5" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: searchchunks_test complete." << std::endl;

  return 0;
}
