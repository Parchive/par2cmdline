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

#ifndef __FILECHECKSUMMER_SLIDE_H__
#define __FILECHECKSUMMER_SLIDE_H__

#include "crc_slide.h"

namespace par2
{

template <class Filter>
bool FileCheckSummer::StepWhileRuledOut(const Filter &filter, u64 limit)
{
  limit = std::min(limit, filesize);

  while (currentoffset < limit && !filter.MayContain(checksum))
  {
    // Past the end of the file the buffer holds zeros up to its end
    const char *end = readoffset >= filesize ? &buffer[2*blocksize] : tailpointer;

    // Steps which need no read, leave the window short of the end of the
    // buffer's first block, and stop short of the end of the file
    u64 span = std::min(limit - currentoffset, filesize - 1 - currentoffset);
    span = std::min(span, (u64)(end - inpointer));
    span = std::min(span, (u64)(&buffer[blocksize] - outpointer) - 1);

    if (span == 0)
    {
      if (!Step())
        return false;

      continue;
    }

    const char *const stop = outpointer + span;
    const char *out;
#ifdef PAR2_CRC_ARM
    if (CRCArmAvailable())
      out = CRCSlideWhileRuledOutArm(checksum, inpointer, outpointer, stop, windowtable, filter);
    else
#endif
      out = CRCSlideWhileRuledOut(checksum, inpointer, outpointer, stop, windowtable, filter);

    currentoffset += out - outpointer;
    inpointer += out - outpointer;
    outpointer += out - outpointer;
  }

  return true;
}

} // namespace par2

#endif // __FILECHECKSUMMER_SLIDE_H__
