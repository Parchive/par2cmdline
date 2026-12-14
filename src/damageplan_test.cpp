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
#include <string>

#include "libpar2internal.h"
#include "damageplan.h"

using namespace par2;


// The regions as text, one "offset+length:erased blocks" per region
static std::string Describe(const std::vector<DamageRegion> &regions) {
  std::string text;
  for (const DamageRegion &region : regions) {
    if (!text.empty())
      text += " ";
    text += std::to_string(region.offset) + "+" + std::to_string(region.length) + ":";
    for (size_t index = 0; index < region.present.size(); index++) {
      if (!region.present[index])
        text += std::to_string(index);
    }
  }
  return text;
}

static int Expect(const char *name, const std::vector<DamageRegion> &regions, const std::string &expected) {
  const std::string actual = Describe(regions);
  if (actual == expected)
    return 0;

  std::cerr << name << ": expected \"" << expected << "\", got \"" << actual << "\"" << std::endl;
  return 1;
}

static DamagedFile File(u32 firstblock, u64 filesize, std::vector<std::pair<u64, u64> > ranges) {
  DamagedFile file;
  file.firstblock = firstblock;
  file.filesize = filesize;
  file.ranges = std::move(ranges);
  return file;
}


// One short range erases its block only where it lies
int test1() {
  std::vector<bool> found(4, true);
  found[1] = false;

  return Expect("one range",
                PlanDamagedRegions(16, found, {File(0, 64, {{20, 4}})}),
                "0+4: 4+4:1 8+8:");
}

// Overlapping ranges join, and so do ranges which meet
int test2() {
  std::vector<bool> found(4, true);
  found[1] = false;
  found[2] = false;

  return Expect("overlapping",
                PlanDamagedRegions(16, found, {File(0, 64, {{18, 4}, {20, 6}, {42, 2}})}),
                "0+2: 2+8:1 10+2:2 12+4:")
       | Expect("adjacent",
                PlanDamagedRegions(16, std::vector<bool>{true, false, true, true},
                                   {File(0, 64, {{18, 4}, {22, 4}})}),
                "0+2: 2+8:1 10+6:");
}

// A range across a block boundary damages the end of one and the start of the next
int test3() {
  std::vector<bool> found(4, true);
  found[1] = false;
  found[2] = false;

  return Expect("two blocks",
                PlanDamagedRegions(16, found, {File(0, 64, {{28, 8}})}),
                "0+4:2 4+8: 12+4:1");
}

// A range in the short last block is clipped to the end of the file
int test4() {
  return Expect("short last block",
                PlanDamagedRegions(16, std::vector<bool>{true, true, false},
                                   {File(0, 40, {{36, 10}})}),
                "0+4: 4+4:2 8+8:");
}

// A range wholly past the end of the file touches no block, which leaves the
// block erased throughout
int test5() {
  return Expect("past the end",
                PlanDamagedRegions(16, std::vector<bool>{true, true, false},
                                   {File(0, 40, {{44, 4}})}),
                "0+16:2");
}

// Odd boundaries are rounded out to whole words, the end of an odd short block too
int test6() {
  return Expect("odd boundaries",
                PlanDamagedRegions(16, std::vector<bool>{true, false, true, true},
                                   {File(0, 64, {{19, 2}})}),
                "0+2: 2+4:1 6+10:")
       | Expect("odd short block",
                PlanDamagedRegions(16, std::vector<bool>{true, true, false},
                                   {File(0, 37, {{36, 1}})}),
                "0+4: 4+2:2 6+10:");
}

// The blocks of a missing file are erased in every region, alongside a range
// of another file
int test7() {
  std::vector<bool> found(6, true);
  found[1] = false;
  found[4] = false;
  found[5] = false;

  return Expect("missing file",
                PlanDamagedRegions(16, found, {File(0, 64, {{20, 4}})}),
                "0+4:45 4+4:145 8+8:45");
}

// A block found intact ignores its ranges, and one not found which no range
// touches is erased throughout
int test8() {
  std::vector<bool> found(4, true);
  found[1] = false;
  found[2] = false;

  return Expect("found and untouched",
                PlanDamagedRegions(16, found, {File(0, 64, {{0, 4}, {20, 4}})}),
                "0+4:2 4+4:12 8+8:2");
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
  if (test6()) {
    std::cerr << "FAILED: test6" << std::endl;
    return 1;
  }
  if (test7()) {
    std::cerr << "FAILED: test7" << std::endl;
    return 1;
  }
  if (test8()) {
    std::cerr << "FAILED: test8" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: damageplan_test complete." << std::endl;

  return 0;
}
