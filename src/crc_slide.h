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

#ifndef __CRC_SLIDE_H__
#define __CRC_SLIDE_H__

#include "crc_arm_target.h"

namespace par2
{

// Slide the CRC along a buffer, taking characters in at in and out at out,
// until out reaches stop or the filter lets the CRC through. Slides at least
// once, and returns where out stopped.
template <class Filter>
inline const char *CRCSlideWhileRuledOut(u32 &crc, const char *in, const char *out, const char *stop,
                                         const u32 (&windowtable)[256], const Filter &filter)
{
  u32 c = crc;
  do
  {
    c = CRCSlideChar(c, *in++, *out++, windowtable);
  } while (out < stop && !filter.MayContain(c));
  crc = c;
  return out;
}

#ifdef PAR2_CRC_ARM
// Whether the CPU has the ARM CRC32 instructions
bool CRCArmAvailable();

// CRCSlideWhileRuledOut, adding the new character with the ARM CRC32
// instruction. Only for a CPU where CRCArmAvailable.
template <class Filter>
PAR2_CRC_ARM_TARGET
inline const char *CRCSlideWhileRuledOutArm(u32 &crc, const char *in, const char *out, const char *stop,
                                            const u32 (&windowtable)[256], const Filter &filter)
{
  u32 c = crc;
  do
  {
    c = __crc32b(c ^ ~0u, (u8)*in++) ^ windowtable[(u8)*out++];
  } while (out < stop && !filter.MayContain(c));
  crc = c;
  return out;
}
#endif

} // namespace par2

#endif // __CRC_SLIDE_H__
