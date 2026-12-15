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

static DamagedFile File(u32 firstblock, u64 filesize, std::vector<Par2ByteRange> ranges) {
  DamagedFile file;
  file.firstblock = firstblock;
  file.filesize = filesize;
  file.ranges = std::move(ranges);
  return file;
}

static DamageRegion Region(u64 offset, u64 length, size_t blockcount, std::vector<size_t> erased) {
  DamageRegion region;
  region.offset = offset;
  region.length = length;
  region.present.assign(blockcount, true);
  for (size_t index : erased)
    region.present[index] = false;
  return region;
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


// Regions whose erased sets together need more recovery blocks than are held stay apart
int test9() {
  return Expect("no merge possible",
                MergeDamagedRegions({Region(0, 4, 4, {0, 1}), Region(4, 2, 4, {2}), Region(6, 10, 4, {3, 0})}, 2, 1),
                "0+4:01 4+2:2 6+10:03");
}

// Every region joins into one when the recovery blocks held cover every block
// erased anywhere, intact regions among them
int test10() {
  return Expect("everything merges",
                MergeDamagedRegions({Region(0, 4, 4, {0}), Region(4, 2, 4, {}), Region(6, 10, 4, {1, 3})}, 3, 1),
                "0+16:013");
}

// The narrowest regions join first, until no neighbours fit in the recovery
// blocks held, and a region joins whichever neighbour leaves fewer blocks
// erased, or else the narrower
int test11() {
  return Expect("limited by held",
                MergeDamagedRegions({Region(0, 10, 4, {0}), Region(10, 10, 4, {1}),
                                     Region(20, 2, 4, {2}), Region(22, 2, 4, {1})}, 2, 1),
                "0+10:0 10+14:12")
       | Expect("fewer erased",
                MergeDamagedRegions({Region(0, 10, 4, {0}), Region(10, 2, 4, {1}), Region(12, 10, 4, {1})}, 2, 2),
                "0+10:0 10+12:1")
       | Expect("narrower neighbour",
                MergeDamagedRegions({Region(0, 10, 4, {0}), Region(10, 2, 4, {1}), Region(12, 4, 4, {2})}, 2, 2),
                "0+10:0 10+6:12");
}

// Regions which erase nothing are left out, neither counted against the bound
// nor joined, and two regions either side of one join across it
int test12() {
  const std::vector<DamageRegion> regions = {Region(0, 4, 4, {0}), Region(4, 2, 4, {}), Region(6, 1, 4, {1}),
                                             Region(7, 9, 4, {})};

  return Expect("bound", MergeDamagedRegions(regions, 4, 3), "0+4:0 6+1:1")
       | Expect("across a gap", MergeDamagedRegions(regions, 4, 1), "0+7:01")
       | Expect("gaps not counted",
                MergeDamagedRegions({Region(0, 2, 4, {0}), Region(2, 6, 4, {}), Region(8, 2, 4, {1}),
                                     Region(10, 2, 4, {}), Region(12, 4, 4, {2})}, 2, 2),
                "0+10:01 12+4:2");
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

  if (test9()) {
    std::cerr << "FAILED: test9" << std::endl;
    return 1;
  }

  if (test10()) {
    std::cerr << "FAILED: test10" << std::endl;
    return 1;
  }

  if (test11()) {
    std::cerr << "FAILED: test11" << std::endl;
    return 1;
  }

  if (test12()) {
    std::cerr << "FAILED: test12" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: damageplan_test complete." << std::endl;

  return 0;
}
