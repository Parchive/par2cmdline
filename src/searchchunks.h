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

#ifndef __SEARCHCHUNKS_H__
#define __SEARCHCHUNKS_H__

namespace par2
{

// Where a search of the window offsets in [start, end) is cut into chunks that
// threads search on their own: at most maxchunks chunks of equal size, each at
// least four blocks and 4 MiB long. Returns the first offset of each chunk
// followed by end.
inline std::vector<u64> PlanSearchChunks(u64 start, u64 end, u64 blocksize, u32 maxchunks)
{
  const u64 minchunk = std::max<u64>(4 * blocksize, (u64)4 << 20);
  const u64 length = end - start;
  const u64 count = std::max<u64>(1, std::min<u64>(maxchunks, length / minchunk));

  std::vector<u64> bounds;
  bounds.reserve((size_t)count + 1);
  for (u64 chunk = 0; chunk < count; ++chunk)
    bounds.push_back(start + length / count * chunk + length % count * chunk / count);
  bounds.push_back(end);

  return bounds;
}

} // namespace par2

#endif // __SEARCHCHUNKS_H__
