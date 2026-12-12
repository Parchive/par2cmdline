//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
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

#ifndef PAR2_STREAMHASHER_H
#define PAR2_STREAMHASHER_H

#include <cstddef>

#include <par2/types.h>

namespace par2
{

// Takes the MD5 of bytes of any length, a piece at a time: the hash of each
// packet in a PAR2 file, recovery data included. Each hash is a Reset, any
// number of Updates and a Final. One instance is used by one thread at a time.
class StreamHasher
{
public:
  virtual ~StreamHasher(void) {}

  // Start a new hash
  virtual void Reset(void) = 0;

  // Add the next length bytes at data to the hash
  virtual void Update(const void *data, size_t length) = 0;

  // Write the 16 bytes of the hash of everything added since Reset to out
  virtual void Final(void *out) = 0;
};

} // namespace par2

#endif // PAR2_STREAMHASHER_H
