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

#ifndef __REFERENCE_MD5STREAM_H__
#define __REFERENCE_MD5STREAM_H__

namespace par2
{

class ReferenceMD5Stream : public MD5Stream
{
public:
  void Reset(void)
  {
    context.Reset();
  }

  void Update(const void *data, size_t length)
  {
    context.Update(data, length);
  }

  void Final(void *out)
  {
    MD5Hash hash;
    context.Final(hash);

    memcpy(out, hash.hash, 16);
  }

private:
  MD5Context context;
};

// The MD5 stream the application supplied, or the reference one
inline std::unique_ptr<MD5Stream> NewMD5Stream(const Backends &backends)
{
  std::unique_ptr<MD5Stream> stream = backends.md5stream ? backends.md5stream() : nullptr;
  if (!stream)
    stream.reset(new ReferenceMD5Stream());

  return stream;
}

// Add length zero bytes to the stream
inline void UpdateZeros(MD5Stream &stream, size_t length)
{
  static const u8 zeros[4096] = {0};

  while (length > 0)
  {
    const size_t part = std::min(length, sizeof(zeros));
    stream.Update(zeros, part);
    length -= part;
  }
}

// End the stream and return its MD5
inline MD5Hash FinalMD5(MD5Stream &stream)
{
  MD5Hash hash;
  stream.Final(hash.hash);

  return hash;
}

// Reset the stream and return the MD5 of length bytes at data
inline MD5Hash MD5Of(MD5Stream &stream, const void *data, size_t length)
{
  stream.Reset();
  stream.Update(data, length);

  return FinalMD5(stream);
}

} // namespace par2

#endif // __REFERENCE_MD5STREAM_H__
