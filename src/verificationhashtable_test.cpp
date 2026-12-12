//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2026 Safihre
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
#include <random>
#include <vector>

#include "libpar2internal.h"

using namespace par2;


static std::vector<u32> random_crcs(size_t count, unsigned seed)
{
  std::mt19937 rng(seed);
  std::vector<u32> crcs(count);
  for (size_t i = 0; i < count; i++)
    crcs[i] = (u32)rng();
  return crcs;
}

// A filter which has not been sized lets every CRC through
int test1() {
  CrcFilter filter;

  for (u32 crc : random_crcs(1000, 1))
  {
    if (!filter.MayContain(crc))
    {
      std::cerr << "unsized filter refused crc " << crc << std::endl;
      return 1;
    }
  }

  return 0;
}

// Every CRC inserted is reported, at every size including the clamped ones
int test2() {
  const u32 sizes[] = {0, 1, 1000, 32768, 1u << 24};

  for (u32 entries : sizes)
  {
    CrcFilter filter;
    filter.SetSize(entries);

    const std::vector<u32> crcs = random_crcs(entries < 50000 ? entries : 50000, entries + 2);
    for (u32 crc : crcs)
      filter.Insert(crc);

    for (u32 crc : crcs)
    {
      if (!filter.MayContain(crc))
      {
        std::cerr << "filter sized for " << entries << " lost crc " << crc << std::endl;
        return 1;
      }
    }
  }

  return 0;
}

// CRCs which were not inserted are mostly refused. 1000 entries in 2^16 bits
// leave about 1.5% of the bits set.
int test3() {
  CrcFilter filter;
  filter.SetSize(1000);

  for (u32 crc : random_crcs(1000, 3))
    filter.Insert(crc);

  size_t passed = 0;
  const std::vector<u32> others = random_crcs(100000, 4);
  for (u32 crc : others)
    if (filter.MayContain(crc))
      passed++;

  if (passed > others.size() / 20)
  {
    std::cerr << "filter let " << passed << " of " << others.size() << " other crcs through" << std::endl;
    return 1;
  }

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

  std::cout << "SUCCESS: verificationhashtable_test complete." << std::endl;

  return 0;
}
