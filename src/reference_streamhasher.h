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

#ifndef __REFERENCE_STREAMHASHER_H__
#define __REFERENCE_STREAMHASHER_H__

namespace par2
{

// Hashes with the MD5 built into par2cmdline
class ReferenceStreamHasher : public StreamHasher
{
public:
  void Reset(void) override
  {
    context.Reset();
  }

  void Update(const void *data, size_t length) override
  {
    context.Update(data, length);
  }

  void Final(void *out) override
  {
    MD5Hash hash;
    context.Final(hash);
    memcpy(out, hash.hash, sizeof(hash.hash));
  }

private:
  MD5Context context;
};

} // namespace par2

#endif // __REFERENCE_STREAMHASHER_H__
