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

#include "libpar2internal.h"
#include "damageplan.h"

namespace par2
{

std::vector<DamageRegion> PlanDamagedRegions(u64                             blocksize,
                                             const std::vector<bool>        &found,
                                             const std::vector<DamagedFile> &files)
{
  const size_t blockcount = found.size();

  // The byte ranges within each block not found that its file's ranges cover
  std::vector<std::vector<std::pair<u64, u64> > > spans(blockcount);

  for (const DamagedFile &file : files)
  {
    for (const Par2ByteRange &range : file.ranges)
    {
      const u64 start = range.offset;
      if (0 == range.length || start >= file.filesize)
        continue;

      const u64 end = range.length > file.filesize - start ? file.filesize : start + range.length;

      for (u64 blocknumber = start / blocksize; blocknumber <= (end - 1) / blocksize; blocknumber++)
      {
        const u64 index = file.firstblock + blocknumber;
        if (index >= blockcount || found[(size_t)index])
          continue;

        const u64 blockstart = blocknumber * blocksize;
        const u64 from = std::max(start, blockstart) - blockstart;
        const u64 to = std::min(end, blockstart + blocksize) - blockstart;

        spans[(size_t)index].push_back(std::make_pair(from & ~(u64)1, std::min(blocksize, (to + 1) & ~(u64)1)));
      }
    }
  }

  std::set<u64> boundaries;
  boundaries.insert(0);
  boundaries.insert(blocksize);
  for (const auto &blockspans : spans)
  {
    for (const std::pair<u64, u64> &span : blockspans)
    {
      boundaries.insert(span.first);
      boundaries.insert(span.second);
    }
  }

  std::vector<DamageRegion> regions;

  for (auto boundary = boundaries.begin(); std::next(boundary) != boundaries.end(); ++boundary)
  {
    const u64 from = *boundary;
    const u64 to = *std::next(boundary);

    std::vector<bool> present(blockcount);
    for (size_t index = 0; index < blockcount; index++)
    {
      if (found[index])
      {
        present[index] = true;
      }
      else if (!spans[index].empty())
      {
        // Every span edge is a boundary, so a span covers all of this region or none of it
        present[index] = std::none_of(spans[index].begin(), spans[index].end(),
                                      [from, to](const std::pair<u64, u64> &span) {
                                        return span.first <= from && to <= span.second;
                                      });
      }
    }

    if (!regions.empty() && regions.back().present == present)
    {
      regions.back().length += to - from;
      continue;
    }

    DamageRegion region;
    region.offset = from;
    region.length = to - from;
    region.present = std::move(present);
    regions.push_back(std::move(region));
  }

  return regions;
}

std::vector<DamageRegion> MergeDamagedRegions(std::vector<DamageRegion> regions,
                                              u32                       held,
                                              size_t                    maxregions)
{
  // The regions which erase blocks, and the blocks each erases, in order
  std::vector<std::vector<size_t> > erased;
  std::vector<DamageRegion> damaged;
  for (DamageRegion &region : regions)
  {
    std::vector<size_t> blocks;
    for (size_t index = 0; index < region.present.size(); index++)
    {
      if (!region.present[index])
        blocks.push_back(index);
    }

    if (blocks.empty())
      continue;

    erased.push_back(std::move(blocks));
    damaged.push_back(std::move(region));
  }
  regions = std::move(damaged);

  auto joined = [&erased](size_t first) {
    std::vector<size_t> blocks;
    std::set_union(erased[first].begin(), erased[first].end(),
                   erased[first + 1].begin(), erased[first + 1].end(),
                   std::back_inserter(blocks));
    return blocks;
  };

  while (regions.size() > maxregions)
  {
    // The pair to join: the narrowest region with a neighbour it can join,
    // and of its neighbours the one which leaves the fewest blocks erased, or
    // else the narrower
    size_t chosen = regions.size();
    u64    narrowest = 0;
    size_t fewest = 0;
    u64    width = 0;

    for (size_t index = 0; index < regions.size(); index++)
    {
      if (chosen < regions.size() && regions[index].length >= narrowest)
        continue;

      for (size_t first = index > 0 ? index - 1 : index; first <= index && first + 1 < regions.size(); first++)
      {
        const size_t count = joined(first).size();
        if (count > held)
          continue;

        const u64 joinedwidth = regions[first + 1].offset + regions[first + 1].length - regions[first].offset;
        if (chosen == regions.size() || regions[index].length < narrowest ||
            count < fewest || (count == fewest && joinedwidth < width))
        {
          chosen = first;
          narrowest = regions[index].length;
          fewest = count;
          width = joinedwidth;
        }
      }
    }

    if (chosen == regions.size())
      break;

    std::vector<size_t> blocks = joined(chosen);

    DamageRegion &region = regions[chosen];
    region.length = regions[chosen + 1].offset + regions[chosen + 1].length - region.offset;
    for (size_t index : blocks)
      region.present[index] = false;

    erased[chosen] = std::move(blocks);
    regions.erase(regions.begin() + (std::ptrdiff_t)chosen + 1);
    erased.erase(erased.begin() + (std::ptrdiff_t)chosen + 1);
  }

  return regions;
}

} // namespace par2
