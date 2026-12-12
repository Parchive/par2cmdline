//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2019 Michael D. Nahas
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


// This is just a simple set of tests on md5 hash.
// The initial version just showed it was self-consistent, not accurate.

// I compile with:
//    g++ -DHAVE_CONFIG_H -I.. crc_test.cpp crc.cpp


#include "libpar2internal.h"

#include <iostream>
#include <stdlib.h>
#include <set>
#include <vector>

#include "crc_slide.h"

using namespace par2;


// Example usage:
//   u32 checksum = ~0 ^ CRCUpdateBlock(~0, (size_t)blocksize, buffer);


// compares UpdateBlock(crc, length) to UpdateBlock(crc,buffer,buffersize)
int test1() {
  unsigned char buffer[] = {0,0,0,0,0,0,0,0};

  u32 checksum1 = ~0 ^ CRCUpdateBlock(~0, sizeof(buffer), buffer);
  u32 checksum2 = ~0 ^ CRCUpdateBlock(~0, sizeof(buffer));

  if (checksum1 != checksum2) {
    std::cerr << "checksum1 = " << checksum1 << std::endl;
    std::cerr << "checksum2 = " << checksum2 << std::endl;
    return 1;
  }

  return 0;
}


// CRC32 of "123456789" yields 0xCBF43926
// according to http://www.ross.net/crc/download/crc_v3.txt
int test2() {
  unsigned char buffer[] = "123456789";
  size_t buffer_length = 9;
  u32 expected_checksum = 0xCBF43926u;

  u32 checksum1 = ~0 ^ CRCUpdateBlock(~0, buffer_length, buffer);

  if (checksum1 != expected_checksum) {
    std::cerr << "checksum was not precalculated value: " << std::hex << checksum1 << std::dec << std::endl;
    std::cerr << "   expected " << std::hex << expected_checksum << std::dec << std::endl;
    return 1;
  }

  return 0;
}


// generate random data.
// put it into checksum using different length blocks
// make sure output is the same.
int test3() {
  srand(345087209);
  unsigned char buffer[32*1024];

  for (unsigned int i = 0; i < sizeof(buffer); i++) {
    buffer[i] = (unsigned char) (rand() % 256);
  }

  u32 checksum1 = ~0;
  unsigned int offset = 0;
  while (offset < sizeof(buffer)) {
    unsigned int length = (unsigned int) (rand() % 256);
    if (offset + length > sizeof(buffer))
      length = sizeof(buffer) - offset;
    checksum1 = CRCUpdateBlock(checksum1, length, buffer + offset);
    offset += length;
  }
  checksum1 = ~0 ^ checksum1;


  u32 checksum2 = ~0;
  offset = 0;
  while (offset < sizeof(buffer)) {
    unsigned int length = (unsigned int) (rand() % 256);
    if (offset + length > sizeof(buffer))
      length = sizeof(buffer) - offset;
    checksum2 = CRCUpdateBlock(checksum2, length, buffer + offset);
    offset += length;
  }
  checksum2 = ~0 ^ checksum2;

  if (checksum1 != checksum2) {
    std::cerr << "random checksum1 = " << checksum1 << std::endl;
    std::cerr << "random checksum2 = " << checksum2 << std::endl;
    return 1;
  }

  return 0;
}


// generate random data.
// compare char-at-a-time vs block
// make sure output is the same.
int test4() {
  srand(113450911);
  unsigned char buffer[32*1024];

  for (unsigned int i = 0; i < sizeof(buffer); i++) {
    buffer[i] = (unsigned char) (rand() % 256);
  }

  u32 checksum1 = ~0;
  unsigned int offset = 0;
  while (offset < sizeof(buffer)) {
    unsigned int length = (int) (rand() % 256);
    if (offset + length > sizeof(buffer))
      length = sizeof(buffer) - offset;
    checksum1 = CRCUpdateBlock(checksum1, length, buffer + offset);
    offset += length;
  }
  checksum1 = ~0 ^ checksum1;


  u32 checksum2 = ~0;
  for (offset = 0; offset < sizeof(buffer); offset++) {
    checksum2 = CRCUpdateChar(checksum2, *(buffer + offset));
  }
  checksum2 = ~0 ^ checksum2;

  if (checksum1 != checksum2) {
    std::cerr << "random checksum1 = " << checksum1 << std::endl;
    std::cerr << "random checksum2 = " << checksum2 << std::endl;
    return 1;
  }

  return 0;
}



// check windowing on random buffer
int test5() {
  srand(113450911);
  unsigned char buffer[32*1024];

  for (unsigned int i = 0; i < sizeof(buffer); i++) {
    buffer[i] = (unsigned char) (rand() % 256);
  }

  u64 window = 1024;

  u32 windowtable[256];
  GenerateWindowTable(window, windowtable);

  int result = 0;

  u32 crc = ~0 ^ CRCUpdateBlock(~0, window, buffer);
  for (int offset = 0; offset + window < sizeof(buffer) - 1; offset++) {
    // compare against reference
    u32 othercrc = ~0 ^ CRCUpdateBlock(~0, window, buffer + offset);
    if (crc != othercrc) {
      std::cerr << "error in window at offset " << offset << std::endl;
      std::cerr << "  checksum1 = " << crc << std::endl;
      std::cerr << "  checksum2 = " << othercrc << std::endl;
      result = 1;
    }

    // slide window
    crc = CRCSlideChar(crc, buffer[offset + window], buffer[offset], windowtable);
  }

  return result;
}


// Checksum of checksum table
// stolen from:
// http://www.efg2.com/Lab/Mathematics/CRC.htm
int test6() {
  u32 checksum1 = ~0 ^ CRCUpdateBlock(~0, sizeof(ccitttable.table), &ccitttable.table);
  u32 expected = 0x6FCF9E13;
  if (checksum1 != expected) {
      std::cerr << "error when computing checksum of checksum table " << std::endl;
      std::cerr << "  checksum1 = " << checksum1 << std::endl;
      std::cerr << "  expected = " << expected << std::endl;
      return 0;
  }

  return 0;
}


// compare the dispatched block implementation against char-at-a-time,
// over every length and alignment the hardware paths switch on
int test7() {
  srand(987654321);
  unsigned char buffer[1024];

  for (unsigned int i = 0; i < sizeof(buffer); i++) {
    buffer[i] = (unsigned char) (rand() % 256);
  }

  for (size_t offset = 0; offset < 16; offset++) {
    for (size_t length = 0; offset + length <= sizeof(buffer); length++) {
      u32 checksum1 = CRCUpdateBlock(~0, length, buffer + offset);

      u32 checksum2 = ~0;
      for (size_t i = 0; i < length; i++) {
        checksum2 = CRCUpdateChar(checksum2, buffer[offset + i]);
      }

      if (checksum1 != checksum2) {
        std::cerr << "offset " << offset << " length " << length << std::endl;
        std::cerr << "  checksum1 = " << checksum1 << std::endl;
        std::cerr << "  checksum2 = " << checksum2 << std::endl;
        return 1;
      }
    }
  }

  return 0;
}




struct WindowFilter
{
  std::set<u32> crcs;

  bool MayContain(u32 crc) const
  {
    return crcs.count(crc) != 0;
  }
};

// Slide a window along random data with the given span function, stopping at
// windows whose CRC the filter holds, and check each stop and its CRC against
// the CRC of that window computed afresh
template <class SlideWhileRuledOut>
int SlideAndCheck(const char *name, SlideWhileRuledOut slidewhileruledout) {
  srand(24681357);
  std::vector<unsigned char> data(20000);
  for (size_t i = 0; i < data.size(); i++) {
    data[i] = (unsigned char) (rand() % 256);
  }
  const char *buffer = (const char *) &data[0];

  const size_t windows[] = {1, 7, 64, 1001};
  for (size_t w = 0; w < sizeof(windows) / sizeof(windows[0]); w++) {
    const size_t window = windows[w];
    const size_t last = data.size() - window;

    u32 windowtable[256];
    GenerateWindowTable(window, windowtable);

    WindowFilter filter;
    std::vector<size_t> stops;
    for (size_t offset = 1; offset < last; offset += 1 + rand() % 3000) {
      filter.crcs.insert(~0 ^ CRCUpdateBlock(~0, window, buffer + offset));
    }
    for (size_t offset = 1; offset <= last; offset++) {
      if (offset == last || filter.MayContain(~0 ^ CRCUpdateBlock(~0, window, buffer + offset)))
        stops.push_back(offset);
    }

    u32 crc = ~0 ^ CRCUpdateBlock(~0, window, buffer);
    const char *out = buffer;
    for (size_t s = 0; s < stops.size(); s++) {
      out = slidewhileruledout(crc, out + window, out, buffer + last, windowtable, filter);

      const size_t offset = out - buffer;
      const u32 expected = ~0 ^ CRCUpdateBlock(~0, window, out);
      if (offset != stops[s] || crc != expected) {
        std::cerr << name << ": window " << window
                  << " stopped at " << offset << ", expected " << stops[s] << std::endl;
        std::cerr << "  crc = " << crc << ", expected " << expected << std::endl;
        return 1;
      }

      if (offset == last)
        break;
    }
  }

  return 0;
}

struct TableSlide
{
  const char *operator()(u32 &crc, const char *in, const char *out, const char *stop,
                         const u32 (&windowtable)[256], const WindowFilter &filter) const
  {
    return CRCSlideWhileRuledOut(crc, in, out, stop, windowtable, filter);
  }
};

#ifdef PAR2_CRC_ARM
struct ArmSlide
{
  const char *operator()(u32 &crc, const char *in, const char *out, const char *stop,
                         const u32 (&windowtable)[256], const WindowFilter &filter) const
  {
    return CRCSlideWhileRuledOutArm(crc, in, out, stop, windowtable, filter);
  }
};
#endif

// compare the table slide, and the ARM slide where the CPU has it, against
// CRCs computed afresh for each window they stop at
int test8() {
  if (SlideAndCheck("table slide", TableSlide()))
    return 1;

#ifdef PAR2_CRC_ARM
  if (CRCArmAvailable()) {
    if (SlideAndCheck("ARM slide", ArmSlide()))
      return 1;
  } else {
    std::cout << "ARM slide not tested: the CPU lacks the CRC32 instructions" << std::endl;
  }
#endif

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

  std::cout << "SUCCESS: crc_test complete." << std::endl;

  return 0;
}
