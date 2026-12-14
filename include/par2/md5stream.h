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

#ifndef PAR2_MD5STREAM_H
#define PAR2_MD5STREAM_H

#include <cstddef>

namespace par2
{

// Takes the MD5 of a stream of bytes of any length, given in parts. The library
// takes every MD5 it needs through one, apart from those a Hasher takes: the
// packets it reads and writes, the 16k and full hashes of files it scans, and
// the windows of a file it searches for blocks.
//
//   Reset
//   Update, any number of times
//   Final
//
// A new instance is ready to take a stream without Reset. Reset starts a new
// stream and discards any that was not ended, so a stream may be abandoned at
// any point. After Final, the instance takes nothing more until Reset.
//
// It is used by one thread at a time, but not always the same one.
class MD5Stream
{
public:
  virtual ~MD5Stream(void) {}

  // Start a new stream, discarding any that was not ended
  virtual void Reset(void) = 0;

  // Add the next length bytes at data to the stream
  virtual void Update(const void *data, size_t length) = 0;

  // Write the 16 bytes of the MD5 of the stream to out
  virtual void Final(void *out) = 0;
};

} // namespace par2

#endif // PAR2_MD5STREAM_H
