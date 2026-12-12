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

// Windows slid side by side over equal shares of a span, each starting from a
// CRC computed afresh, and each recording the windows the filter lets through
// in its own share of a list of candidates
struct CRCSlideLanes
{
  static const size_t count = 4;

  // The most steps taken between checks that each lane has room for a
  // candidate at every step
  static const size_t maxrun = 64;

  // Whether to slide side by side over span positions with a window this long
  static bool Worthwhile(size_t window, size_t span)
  {
    return span >= 1024 && span >= window / 2 && span < ((size_t)1 << 31);
  }

  // Steps each lane takes
  size_t length;

  // The candidates each lane's share can hold: one for every 8 steps, and a
  // run more
  size_t room;

  u32 crc[count];
  CRCSlideCandidate *first[count];

  // The CRCs of the lanes after the first are left for the caller to set
  CRCSlideLanes(u32 crcatout, size_t span, std::vector<CRCSlideCandidate> &candidates)
  : length(span / count)
  , room(length / 8 + maxrun)
  {
    if (candidates.size() < count * room)
      candidates.resize(count * room);

    crc[0] = crcatout;
    for (size_t j = 0; j < count; j++)
      first[j] = &candidates[j * room];
  }

  // How many steps can be taken after step steps before the next check, or
  // 0 when the lanes are done or a lane's share is full
  size_t Run(size_t steps, CRCSlideCandidate *const (&next)[count]) const
  {
    const size_t left = length - steps;
    const size_t n = left < maxrun ? left : maxrun;
    for (size_t j = 0; j < count; j++)
      if ((size_t)(next[j] - first[j]) + n > room)
        return 0;
    return n;
  }

  // Gather the lanes' candidates, which end at next, into one list after
  // steps steps each. Returns how many positions the list covers, and sets
  // crcatend to the CRC at the last of them.
  size_t Finish(size_t steps, CRCSlideCandidate *const (&next)[count], const u32 (&crcs)[count],
                u32 &crcatend, size_t &found) const
  {
    CRCSlideCandidate *end = next[0];
    if (steps < length)
    {
      found = next[0] - first[0];
      crcatend = crcs[0];
      return steps;
    }

    for (size_t j = 1; j < count; j++)
    {
      assert(crcs[j - 1] == crc[j]);
      const size_t n = next[j] - first[j];
      memmove(end, first[j], n * sizeof(CRCSlideCandidate));
      end += n;
    }

    found = end - first[0];
    crcatend = crcs[count - 1];
    return count * length;
  }
};

// Slide CRCSlideLanes::count windows side by side over the positions 1 to
// span after out, recording every window the filter lets through in
// candidates, in order, and found how many there are. Returns how many
// positions were covered, which is span rounded down to a whole number of
// lanes, or fewer when a lane runs out of room; crc becomes the CRC there.
template <class Filter>
inline size_t CRCSlideCollect(u32 &crc, const char *out, size_t window, size_t span,
                              const u32 (&windowtable)[256], const Filter &filter,
                              std::vector<CRCSlideCandidate> &candidates, size_t &found)
{
  CRCSlideLanes lanes(crc, span, candidates);
  const size_t count = CRCSlideLanes::count;
  for (size_t j = 1; j < count; j++)
    lanes.crc[j] = ~0 ^ CRCUpdateBlock(~0, window, out + j * lanes.length);

  u32 c[count];
  CRCSlideCandidate *next[count];
  for (size_t j = 0; j < count; j++)
  {
    c[j] = lanes.crc[j];
    next[j] = lanes.first[j];
  }

  size_t i = 0;
  while (const size_t n = lanes.Run(i, next))
  {
    for (const size_t stop = i + n; i < stop; i++)
    {
      for (size_t j = 0; j < count; j++)
      {
        const char *o = out + j * lanes.length + i;
        c[j] = CRCSlideChar(c[j], o[window], o[0], windowtable);
        next[j]->position = (u32)(j * lanes.length + i + 1);
        next[j]->crc = c[j];
        next[j] += filter.MayContain(c[j]);
      }
    }
  }

  return lanes.Finish(i, next, c, crc, found);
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

// Set the CRCs of the lanes after the first, each computed afresh from the
// window where its lane starts, side by side with the ARM CRC32 instructions.
// Only for a CPU where CRCArmAvailable.
PAR2_CRC_ARM_TARGET
inline void CRCLaneStartsArm(CRCSlideLanes &lanes, const char *out, size_t window)
{
  static_assert(CRCSlideLanes::count == 4, "one chain for each lane after the first");

  const char *a = out + lanes.length;
  const char *b = a + lanes.length;
  const char *c = b + lanes.length;
  u32 ca = ~0u, cb = ~0u, cc = ~0u;

  size_t i = 0;
#ifdef PAR2_CRC_ARM64
  for (; i + sizeof(u64) <= window; i += sizeof(u64))
  {
    u64 va, vb, vc;
    memcpy(&va, a + i, sizeof(va));
    memcpy(&vb, b + i, sizeof(vb));
    memcpy(&vc, c + i, sizeof(vc));
    ca = __crc32d(ca, va);
    cb = __crc32d(cb, vb);
    cc = __crc32d(cc, vc);
  }
#endif
  for (; i < window; i++)
  {
    ca = __crc32b(ca, (u8)a[i]);
    cb = __crc32b(cb, (u8)b[i]);
    cc = __crc32b(cc, (u8)c[i]);
  }

  lanes.crc[1] = ~ca;
  lanes.crc[2] = ~cb;
  lanes.crc[3] = ~cc;
}

// CRCSlideCollect, adding the new characters with the ARM CRC32 instruction.
// Only for a CPU where CRCArmAvailable.
template <class Filter>
PAR2_CRC_ARM_TARGET
inline size_t CRCSlideCollectArm(u32 &crc, const char *out, size_t window, size_t span,
                                 const u32 (&windowtable)[256], const Filter &filter,
                                 std::vector<CRCSlideCandidate> &candidates, size_t &found)
{
  CRCSlideLanes lanes(crc, span, candidates);
  const size_t count = CRCSlideLanes::count;
  CRCLaneStartsArm(lanes, out, window);

  u32 c[count];
  CRCSlideCandidate *next[count];
  for (size_t j = 0; j < count; j++)
  {
    c[j] = lanes.crc[j];
    next[j] = lanes.first[j];
  }

  size_t i = 0;
  while (const size_t n = lanes.Run(i, next))
  {
    for (const size_t stop = i + n; i < stop; i++)
    {
      for (size_t j = 0; j < count; j++)
      {
        const char *o = out + j * lanes.length + i;
        c[j] = __crc32b(c[j] ^ ~0u, (u8)o[window]) ^ windowtable[(u8)o[0]];
        next[j]->position = (u32)(j * lanes.length + i + 1);
        next[j]->crc = c[j];
        next[j] += filter.MayContain(c[j]);
      }
    }
  }

  return lanes.Finish(i, next, c, crc, found);
}
#endif

} // namespace par2

#endif // __CRC_SLIDE_H__
