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

#ifndef __DAMAGEPLAN_H__
#define __DAMAGEPLAN_H__

#include <utility>
#include <vector>

#include <par2/libpar2.h>

namespace par2
{

// The byte ranges of one file known to be damaged
struct DamagedFile
{
  u32                                firstblock = 0; // Its block 0 among every source block
  u64                                filesize = 0;
  std::vector<Par2ByteRange>         ranges;
};

// A byte range within every block, and which source blocks are erased in it
struct DamageRegion
{
  u64               offset;
  u64               length;
  std::vector<bool> present;
};

// Cut [0, blocksize) into the regions a repair works through. found holds one
// entry per source block. A block not found is erased only where a range of
// its file covers it, when its file is among files and a range touches the
// block, and in every region otherwise. Ranges are clipped to the file and
// rounded out to whole 16 bit words. Neighbouring regions erase different sets.
std::vector<DamageRegion> PlanDamagedRegions(u64                             blocksize,
                                             const std::vector<bool>        &found,
                                             const std::vector<DamagedFile> &files);

// Leave out the regions which erase no block, and join neighbouring regions
// of those left, the narrowest first, until there are no more than maxregions
// or no two neighbours together erase no more than held blocks. A joined
// region runs from the start of the first to the end of the second, and erases
// every block either of them erased.
std::vector<DamageRegion> MergeDamagedRegions(std::vector<DamageRegion> regions,
                                              u32                       held,
                                              size_t                    maxregions);

} // namespace par2

#endif // __DAMAGEPLAN_H__
