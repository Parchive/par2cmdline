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

// The scan window is a whole block wide and slides beyond the end of the
// file, where the data reads as zeros. These tests walk files of every shape
// around the block size with every mixture of Step and Jump, and compare the
// window at each offset against the file data followed by those zeros. They
// also slide the window with StepWhileRuledOut and check that it stops where
// single steps would.

#include <iostream>
#include <set>
#include <vector>

#include "libpar2internal.h"
#include "filechecksummer_slide.h"

using namespace par2;

static const char *testfile = "filechecksummer_test.tmp";

// The data the scan window holds at an offset: the file data, then zeros
static void Window(std::vector<char> &window,
                   const std::vector<char> &data,
                   u64 offset,
                   u64 blocksize)
{
  window.assign((size_t)blocksize, 0);

  for (u64 i = 0; i < blocksize && offset+i < data.size(); i++)
    window[(size_t)i] = data[(size_t)(offset+i)];
}

static bool CheckWindow(FileCheckSummer &checksummer,
                        const std::vector<char> &data,
                        u64 blocksize,
                        std::vector<char> &window)
{
  const u64 offset = checksummer.Offset();
  Window(window, data, offset, blocksize);

  const u32 checksum = ~0 ^ CRCUpdateBlock(~0, (size_t)blocksize, &window[0]);
  if (checksummer.Checksum() != checksum)
  {
    std::cerr << "checksum at offset " << offset << " was " << std::hex
              << checksummer.Checksum() << ", expected " << checksum
              << std::dec << std::endl;
    return false;
  }

  MD5Context context;
  context.Update(&window[0], (size_t)blocksize);
  MD5Hash hash;
  context.Final(hash);
  if (checksummer.Hash() != hash)
  {
    std::cerr << "hash at offset " << offset << " was "
              << checksummer.Hash().print() << ", expected " << hash.print()
              << std::endl;
    return false;
  }

  // The last block of a file is matched by its own length, with the rest of
  // the window taken to be zeros
  const u64 blocklength = checksummer.BlockLength();
  if (checksummer.ShortChecksum(blocklength) != checksum)
  {
    std::cerr << "short checksum at offset " << offset << " was " << std::hex
              << checksummer.ShortChecksum(blocklength) << ", expected "
              << checksum << std::dec << std::endl;
    return false;
  }
  if (checksummer.ShortHash(blocklength) != hash)
  {
    std::cerr << "short hash at offset " << offset << " was "
              << checksummer.ShortHash(blocklength).print() << ", expected "
              << hash.print() << std::endl;
    return false;
  }

  return true;
}

// Walk to the end of the file from startoffset, taking a jump of
// jumpdistance after every steps single byte steps. A jumpdistance of 0
// only steps.
static bool Walk(DiskFile &diskfile,
                 const std::vector<char> &data,
                 const u32 (&windowtable)[256],
                 u64 blocksize,
                 u64 startoffset,
                 u64 steps,
                 u64 jumpdistance,
                 std::vector<char> &window)
{
  FileCheckSummer checksummer(&diskfile, blocksize, windowtable, Backends());
  if (!checksummer.Start(startoffset))
  {
    std::cerr << "could not start at offset " << startoffset << std::endl;
    return false;
  }

  u64 stepstaken = 0;
  while (checksummer.Offset() < data.size())
  {
    if (!CheckWindow(checksummer, data, blocksize, window))
    {
      std::cerr << "  filesize " << data.size()
                << ", blocksize " << blocksize
                << ", startoffset " << startoffset
                << ", steps " << steps
                << ", jumpdistance " << jumpdistance << std::endl;
      return false;
    }

    if (jumpdistance > 0 && ++stepstaken > steps)
    {
      stepstaken = 0;

      if (!checksummer.Jump(jumpdistance))
      {
        std::cerr << "could not jump at offset " << checksummer.Offset() << std::endl;
        return false;
      }
    }
    else if (!checksummer.Step())
    {
      std::cerr << "could not step at offset " << checksummer.Offset() << std::endl;
      return false;
    }
  }

  return true;
}

// Lets through the checksums of the windows at chosen offsets
struct OffsetFilter
{
  std::set<u32> crcs;

  bool MayContain(u32 crc) const
  {
    return crcs.count(crc) != 0;
  }
};

// Let through the window at every spacing'th offset from the start of the
// file. A spacing of 0 lets nothing through.
static void ChooseOffsets(OffsetFilter &filter,
                          const std::vector<char> &data,
                          u64 blocksize,
                          u64 spacing,
                          std::vector<char> &window)
{
  filter.crcs.clear();
  if (spacing == 0)
    return;

  for (u64 offset = 0; offset < data.size(); offset += spacing)
  {
    Window(window, data, offset, blocksize);
    filter.crcs.insert(~0 ^ CRCUpdateBlock(~0, (size_t)blocksize, &window[0]));
  }
}

// Slide to the end of the file from startoffset, at most distance bytes at a
// time, stepping once past each window the filter lets through, or jumping
// jumpdistance past every jumpevery'th, and check each stop against where
// single steps stop, and, with checkwindows, against the file data. A
// jumpevery of 0 never jumps.
static bool Slide(DiskFile &diskfile,
                  const std::vector<char> &data,
                  const u32 (&windowtable)[256],
                  u64 blocksize,
                  u64 startoffset,
                  const OffsetFilter &filter,
                  u64 distance,
                  std::vector<char> &window,
                  bool checkwindows = true,
                  u64 jumpevery = 0,
                  u64 jumpdistance = 0)
{
  u64 stops = 0;

  FileCheckSummer sliding(&diskfile, blocksize, windowtable, Backends());
  FileCheckSummer stepping(&diskfile, blocksize, windowtable, Backends());
  if (!sliding.Start(startoffset) || !stepping.Start(startoffset))
  {
    std::cerr << "could not start at offset " << startoffset << std::endl;
    return false;
  }

  while (sliding.Offset() < data.size())
  {
    const u64 limit = sliding.Offset() + distance;

    while (stepping.Offset() < limit && stepping.Offset() < data.size()
           && !filter.MayContain(stepping.Checksum()))
    {
      if (!stepping.Step())
      {
        std::cerr << "could not step at offset " << stepping.Offset() << std::endl;
        return false;
      }
    }

    if (!sliding.StepWhileRuledOut(filter, limit))
    {
      std::cerr << "could not slide at offset " << sliding.Offset() << std::endl;
      return false;
    }

    if (sliding.Offset() != stepping.Offset()
        || sliding.Checksum() != stepping.Checksum()
        || (checkwindows && sliding.Offset() < data.size()
            && !CheckWindow(sliding, data, blocksize, window)))
    {
      std::cerr << "slide stopped at offset " << sliding.Offset()
                << ", single steps at " << stepping.Offset() << std::endl
                << "  filesize " << data.size()
                << ", blocksize " << blocksize
                << ", startoffset " << startoffset
                << ", distance " << distance << std::endl;
      return false;
    }

    if (sliding.Offset() < data.size() && filter.MayContain(sliding.Checksum()))
    {
      if (jumpevery > 0 && ++stops % jumpevery == 0)
      {
        if (!sliding.Jump(jumpdistance) || !stepping.Jump(jumpdistance))
        {
          std::cerr << "could not jump at offset " << sliding.Offset() << std::endl;
          return false;
        }
      }
      else if (!sliding.Step() || !stepping.Step())
      {
        std::cerr << "could not step at offset " << sliding.Offset() << std::endl;
        return false;
      }
    }
  }

  return true;
}

// Every byte is non zero, so that data left behind in the buffer cannot be
// mistaken for the zeros beyond the end of the file
static bool WriteTestFile(std::vector<char> &data, u64 filesize)
{
  data.resize((size_t)filesize);
  for (u64 i = 0; i < filesize; i++)
    data[(size_t)i] = (char)(1 + (i * 37 + (i >> 3)) % 255);

  DiskFile diskfile(0);
  const bool ok = diskfile.Create(testfile, filesize)
                  && (filesize == 0 || diskfile.Write(0, &data[0], (size_t)filesize));
  diskfile.Close();

  if (!ok)
    std::cerr << "could not write " << testfile << std::endl;

  return ok;
}

static bool TestFileSize(u64 blocksize, u64 filesize)
{
  std::vector<char> data;
  if (!WriteTestFile(data, filesize))
    return false;

  u32 windowtable[256];
  GenerateWindowTable(blocksize, windowtable);

  DiskFile diskfile(0);
  if (!diskfile.Open(testfile, filesize))
  {
    std::cerr << "could not open " << testfile << std::endl;
    return false;
  }

  // Jumps of a whole block are what an undamaged file is scanned with, the
  // rest land the buffer at every offset either side of the block boundary
  const u64 jumpdistances[] = {0, 1, 2, 3, blocksize/2, blocksize-1, blocksize};

  // Let through every window, none, and windows a few bytes apart and either
  // side of a block apart
  const u64 spacings[] = {0, 1, 3, blocksize-1, blocksize+1, 2*blocksize+3};

  // Slides of a byte, and of distances either side of the buffered block
  const u64 distances[] = {1, 2, blocksize-1, blocksize, blocksize+1, 3*blocksize+5};

  std::vector<char> window;
  bool ok = true;

  OffsetFilter filter;
  for (size_t s = 0; ok && s < sizeof(spacings)/sizeof(spacings[0]); s++)
  {
    ChooseOffsets(filter, data, blocksize, spacings[s], window);

    for (u64 startoffset = 0; ok && startoffset <= filesize; startoffset++)
    {
      for (size_t d = 0; ok && d < sizeof(distances)/sizeof(distances[0]); d++)
      {
        ok = Slide(diskfile, data, windowtable, blocksize, startoffset,
                   filter, distances[d], window);
      }
    }
  }

  // Starting at the end of the file leaves nothing to scan
  for (u64 startoffset = 0; ok && startoffset <= filesize; startoffset++)
  {
    for (size_t j = 0; ok && j < sizeof(jumpdistances)/sizeof(jumpdistances[0]); j++)
    {
      for (u64 steps = 0; ok && steps <= 3; steps += 3)
      {
        ok = Walk(diskfile, data, windowtable, blocksize, startoffset,
                  steps, jumpdistances[j], window);
      }
    }
  }

  diskfile.Close();
  remove(testfile);

  return ok;
}

// Blocks large enough for the slide to run several windows side by side.
// The windows let through land at the boundaries between the side by side
// windows, early in a later one and late in an earlier one, at every offset,
// at every other offset, and at offsets chosen at random.
static bool TestSideBySide()
{
  const u64 blocksize = 4096;
  const u64 filesize = 3*blocksize + 1000;

  std::vector<char> data;
  if (!WriteTestFile(data, filesize))
    return false;

  u32 windowtable[256];
  GenerateWindowTable(blocksize, windowtable);

  DiskFile diskfile(0);
  if (!diskfile.Open(testfile, filesize))
  {
    std::cerr << "could not open " << testfile << std::endl;
    return false;
  }

  std::vector<std::vector<u64>> offsetsets;
  offsetsets.push_back({});
  offsetsets.push_back({1000, 1030, 2050, 3070, 5100, 6150, 7170, 9000});

  std::vector<u64> all, alternate, boundaries, random;
  for (u64 offset = 0; offset < filesize; offset++)
  {
    all.push_back(offset);
    if (offset & 1)
      alternate.push_back(offset);
  }
  for (u64 offset = 0; offset < filesize; offset += 1023)
  {
    boundaries.push_back(offset);
    boundaries.push_back(offset + 1);
  }
  u64 seed = 12345;
  for (u64 offset = 0; offset < filesize; offset += 1 + seed % 200)
  {
    random.push_back(offset);
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    seed ^= seed >> 29;
  }
  offsetsets.push_back(all);
  offsetsets.push_back(alternate);
  offsetsets.push_back(boundaries);
  offsetsets.push_back(random);

  const u64 startoffsets[] = {0, 1, 2, 3, 4, 1022, 1023, 1024, 2047,
                              blocksize-1, blocksize, blocksize+1,
                              2*blocksize+5, filesize-blocksize, filesize-2};
  const u64 distances[] = {1, 1000, blocksize-1, blocksize, 3*blocksize+5};
  const u64 jumps[][2] = {{0, 0}, {1, blocksize}, {3, 1}, {5, 777}};

  std::vector<char> window;
  bool ok = true;

  OffsetFilter filter;
  for (size_t o = 0; ok && o < offsetsets.size(); o++)
  {
    filter.crcs.clear();
    for (const u64 offset : offsetsets[o])
    {
      Window(window, data, offset, blocksize);
      filter.crcs.insert(~0 ^ CRCUpdateBlock(~0, (size_t)blocksize, &window[0]));
    }

    for (const u64 startoffset : startoffsets)
      for (const u64 distance : distances)
        for (const auto &jump : jumps)
          if (ok)
            ok = Slide(diskfile, data, windowtable, blocksize, startoffset,
                       filter, distance, window, false, jump[0], jump[1]);
  }

  diskfile.Close();
  remove(testfile);

  return ok;
}

int main()
{
  if (!TestSideBySide())
  {
    std::cerr << "FAILED: side by side windows" << std::endl;
    return 1;
  }

  static constexpr u64 blocksizes[] = {4, 8, 12, 20};

  for (const auto blocksize : blocksizes)
  {
    // Every size from a fraction of a block up to three whole blocks, which
    // covers a short last block at each offset in the two block buffer
    for (u64 filesize = 0; filesize <= 3*blocksize+2; filesize++)
    {
      if (!TestFileSize(blocksize, filesize))
      {
        std::cerr << "FAILED: blocksize " << blocksize
                  << ", filesize " << filesize << std::endl;
        return 1;
      }
    }
  }

  std::cout << "SUCCESS: filechecksummer_test complete." << std::endl;

  return 0;
}
