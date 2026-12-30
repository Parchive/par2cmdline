//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2003 Peter Brian Clements
//  Copyright (c) 2019 Michael D. Nahas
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

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

// Convert hash values to hex

// Write length bytes into buffer as hex digits, and return where that left off
static char* PrintBytes(const u8 *bytes, size_t length, char *buffer)
{
  static const char hexdigits[] = "0123456789ABCDEF";

  for (size_t index = 0; index < length; index++)
  {
    *buffer++ = hexdigits[bytes[index] >> 4];
    *buffer++ = hexdigits[bytes[index] & 0xf];
  }

  return buffer;
}

// Write the 32 hex digits of a 16 byte hash, in the order its bytes are stored,
// into buffer, which must have room for them and a terminating null
static void PrintHash(const u8 *hash, char *buffer)
{
  *PrintBytes(hash, 16, buffer) = 0;
}

std::ostream& operator<<(std::ostream &result, const MD5Hash &h)
{
  char buffer[33];

  PrintHash(h.hash, buffer);

  return result << buffer;
}

std::string MD5Hash::print(void) const
{
  char buffer[33];

  PrintHash(hash, buffer);

  return buffer;
}

#ifndef PAR2_NO_REFERENCE_MD5

// Update the state using 64 bytes of new data
inline void MD5Context::UpdateState(const unsigned char* current)
{
#if __BYTE_ORDER != __LITTLE_ENDIAN
  u32 wordblock[16];
  for (int i=0; i<16; i++)
  {
    // Convert source data from little endian format to internal format if different
    wordblock[i] = ( ((u32)current[i*4+3]) << 24 ) |
                   ( ((u32)current[i*4+2]) << 16 ) |
                   ( ((u32)current[i*4+1]) <<  8 ) |
                   ( ((u32)current[i*4+0]) <<  0 );
  }
#  define ROUND(f,w,x,y,z,k,s,ti)   w = x + ROL(w + f(x,y,z) + wordblock[k] + ti, s)
#else
  u32 input;
#  define ROUND(f,w,x,y,z,k,s,ti)   memcpy(&input, &current[(k)*4], 4); w = x + ROL(w + f(x,y,z) + input + ti, s)
#endif

  // Primitive operations
#define F1(x,y,z)    ( (((y) ^ (z)) & (x)) ^ (z) )
#define F2(x,y,z)    ((x) & (z)) + ((~(z)) & (y))
#define F3(x,y,z)    ( (x) ^ (y) ^ (z) )
#define F4(x,y,z)    ( (y) ^ ( (x) | ~(z) ) )

// The first version of ROL does not work on an Alpha CPU!
//#define ROL(x,y)   ( ((x) << (y)) | (((unsigned int)x) >> (32-y)) )
#define ROL(x,y)     ( ((x) << (y)) | (((x) >> (32-y)) & ((1<<y)-1)))


  u32 a = state[0];
  u32 b = state[1];
  u32 c = state[2];
  u32 d = state[3];

  ROUND(F1, a, b, c, d,  0,  7, 0xd76aa478);
  ROUND(F1, d, a, b, c,  1, 12, 0xe8c7b756);
  ROUND(F1, c, d, a, b, 2, 17, 0x242070db);
  ROUND(F1, b, c, d, a,  3, 22, 0xc1bdceee);

  ROUND(F1, a, b, c, d,  4,  7, 0xf57c0faf);
  ROUND(F1, d, a, b, c,  5, 12, 0x4787c62a);
  ROUND(F1, c, d, a, b,  6, 17, 0xa8304613);
  ROUND(F1, b, c, d, a,  7, 22, 0xfd469501);

  ROUND(F1, a, b, c, d,  8,  7, 0x698098d8);
  ROUND(F1, d, a, b, c,  9, 12, 0x8b44f7af);
  ROUND(F1, c, d, a, b, 10, 17, 0xffff5bb1);
  ROUND(F1, b, c, d, a, 11, 22, 0x895cd7be);

  ROUND(F1, a, b, c, d, 12,  7, 0x6b901122);
  ROUND(F1, d, a, b, c, 13, 12, 0xfd987193);
  ROUND(F1, c, d, a, b, 14, 17, 0xa679438e);
  ROUND(F1, b, c, d, a, 15, 22, 0x49b40821);

  ROUND(F2, a, b, c, d,  1,  5, 0xf61e2562);
  ROUND(F2, d, a, b, c,  6,  9, 0xc040b340);
  ROUND(F2, c, d, a, b, 11, 14, 0x265e5a51);
  ROUND(F2, b, c, d, a,  0, 20, 0xe9b6c7aa);

  ROUND(F2, a, b, c, d,  5,  5, 0xd62f105d);
  ROUND(F2, d, a, b, c, 10,  9, 0x02441453);
  ROUND(F2, c, d, a, b, 15, 14, 0xd8a1e681);
  ROUND(F2, b, c, d, a,  4, 20, 0xe7d3fbc8);

  ROUND(F2, a, b, c, d,  9,  5, 0x21e1cde6);
  ROUND(F2, d, a, b, c, 14,  9, 0xc33707d6);
  ROUND(F2, c, d, a, b,  3, 14, 0xf4d50d87);
  ROUND(F2, b, c, d, a,  8, 20, 0x455a14ed);

  ROUND(F2, a, b, c, d, 13,  5, 0xa9e3e905);
  ROUND(F2, d, a, b, c,  2,  9, 0xfcefa3f8);
  ROUND(F2, c, d, a, b,  7, 14, 0x676f02d9);
  ROUND(F2, b, c, d, a, 12, 20, 0x8d2a4c8a);

  ROUND(F3, a, b, c, d,  5,  4, 0xfffa3942);
  ROUND(F3, d, a, b, c,  8, 11, 0x8771f681);
  ROUND(F3, c, d, a, b, 11, 16, 0x6d9d6122);
  ROUND(F3, b, c, d, a, 14, 23, 0xfde5380c);

  ROUND(F3, a, b, c, d,  1,  4, 0xa4beea44);
  ROUND(F3, d, a, b, c,  4, 11, 0x4bdecfa9);
  ROUND(F3, c, d, a, b,  7, 16, 0xf6bb4b60);
  ROUND(F3, b, c, d, a, 10, 23, 0xbebfbc70);

  ROUND(F3, a, b, c, d, 13,  4, 0x289b7ec6);
  ROUND(F3, d, a, b, c,  0, 11, 0xeaa127fa);
  ROUND(F3, c, d, a, b,  3, 16, 0xd4ef3085);
  ROUND(F3, b, c, d, a,  6, 23, 0x04881d05);

  ROUND(F3, a, b, c, d,  9,  4, 0xd9d4d039);
  ROUND(F3, d, a, b, c, 12, 11, 0xe6db99e5);
  ROUND(F3, c, d, a, b, 15, 16, 0x1fa27cf8);
  ROUND(F3, b, c, d, a,  2, 23, 0xc4ac5665);

  ROUND(F4, a, b, c, d,  0,  6, 0xf4292244);
  ROUND(F4, d, a, b, c,  7, 10, 0x432aff97);
  ROUND(F4, c, d, a, b, 14, 15, 0xab9423a7);
  ROUND(F4, b, c, d, a,  5, 21, 0xfc93a039);

  ROUND(F4, a, b, c, d, 12,  6, 0x655b59c3);
  ROUND(F4, d, a, b, c,  3, 10, 0x8f0ccc92);
  ROUND(F4, c, d, a, b, 10, 15, 0xffeff47d);
  ROUND(F4, b, c, d, a, 1, 21, 0x85845dd1);

  ROUND(F4, a, b, c, d,  8,  6, 0x6fa87e4f);
  ROUND(F4, d, a, b, c, 15, 10, 0xfe2ce6e0);
  ROUND(F4, c, d, a, b,  6, 15, 0xa3014314);
  ROUND(F4, b, c, d, a, 13, 21, 0x4e0811a1);

  ROUND(F4, a, b, c, d,  4,  6, 0xf7537e82);
  ROUND(F4, d, a, b, c, 11, 10, 0xbd3af235);
  ROUND(F4, c, d, a, b,  2, 15, 0x2ad7d2bb);
  ROUND(F4, b, c, d, a,  9, 21, 0xeb86d391);

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
}

MD5Context::MD5Context(void)
: used(0)
, bytes(0)
{
  memset(block, 0, buffersize);
  Reset();
}

// Initialise the 16 byte state
void MD5Context::Reset(void)
{
  state[0] = 0x67452301;
  state[1] = 0xefcdab89;
  state[2] = 0x98badcfe;
  state[3] = 0x10325476;
  used = 0;
  bytes = 0;
}

// Update using 0 bytes
void MD5Context::Update(size_t length)
{
  // Update the total amount of data processed.
  bytes += length;

  // If there is already some data in the buffer, update
  // enough 0 bytes to take us to a whole buffer
  if (used > 0)
  {
    if (used + length >= buffersize)
    {
      size_t have = buffersize - used;
      memset(&block[used], 0, have);
      length -= have;
      UpdateState(block);
      used = 0;
    }
    else
    {
      // Don't have enough 0 bytes for a whole buffer
      memset(&block[used], 0, length);
      used += length;
      return;
    }
  }

  // Update as many whole buffers as possible
  memset(&block[0], 0, buffersize);
  while (length >= buffersize)
  {
    UpdateState(block);

    length -= buffersize;
  }

  // Note down the remainder
  used = length;
}

// Update using data from a buffer
void MD5Context::Update(const void *buffer, size_t length)
{
  const unsigned char *current = (const unsigned char *)buffer;

  // Update the total amount of data processed.
  bytes += length;

  // Process first whole block if we have something in the buffer
  if (used && used + length >= buffersize)
  {
    size_t have = buffersize - used;

    memcpy(&block[used], current, have);

    current += have;
    length -= have;

    UpdateState(block);

    used = 0;
  }

  // Process all subsequent whole blocks
  while (length >= buffersize)
  {
    UpdateState(current);
    current += buffersize;
    length -= buffersize;
  }

  // Store any remainder
  if (length > 0)
  {
    memcpy(&block[used], current, length);
    used += length;
  }
}

// Finalise the computation and extract the Hash value
void MD5Context::Final(MD5Hash &output)
{
  // Temporary work buffer
  u8 buffer[64];

  // How many bits were processed
  u64 bits = bytes << 3;

  // Pad as much as needed so that there are exactly 8 bytes needed to fill the buffer
  size_t padding;
  if (used >= buffersize-8)
  {
    padding = buffersize-8 + buffersize - used;
  }
  else
  {
    padding = buffersize-8              - used;
  }
  memset(buffer, 0, padding);
  buffer[0] = 0x80;
  Update(buffer, padding);

  // Pad with an additional 8 bytes containing the bit count in little endian format
  buffer[7] = (unsigned char)((bits >> 56) & 0xFF);
  buffer[6] = (unsigned char)((bits >> 48) & 0xFF);
  buffer[5] = (unsigned char)((bits >> 40) & 0xFF);
  buffer[4] = (unsigned char)((bits >> 32) & 0xFF);
  buffer[3] = (unsigned char)((bits >> 24) & 0xFF);
  buffer[2] = (unsigned char)((bits >> 16) & 0xFF);
  buffer[1] = (unsigned char)((bits >>  8) & 0xFF);
  buffer[0] = (unsigned char)((bits >>  0) & 0xFF);
  Update(buffer, 8);

  for (int i = 0; i < 4; i++)
  {
    // Read out the state and convert it from internal format to little endian format
    output.hash[4*i+3] = (u8)((state[i] >> 24) & 0xFF);
    output.hash[4*i+2] = (u8)((state[i] >> 16) & 0xFF);
    output.hash[4*i+1] = (u8)((state[i] >>  8) & 0xFF);
    output.hash[4*i+0] = (u8)((state[i] >>  0) & 0xFF);
  }
}

// Return the Hash value
MD5Hash MD5Context::Hash(void) const
{
  MD5Hash output;

  for (unsigned int i = 0; i < 4; i++)
  {
    // Read out the state and convert it from internal format to little endian format
    output.hash[4*i+3] = (unsigned char)((state[i] >> 24) & 0xFF);
    output.hash[4*i+2] = (unsigned char)((state[i] >> 16) & 0xFF);
    output.hash[4*i+1] = (unsigned char)((state[i] >>  8) & 0xFF);
    output.hash[4*i+0] = (unsigned char)((state[i] >>  0) & 0xFF);
  }

  return output;
}

// Write the state, in the order Final stores its bytes, followed by the number of
// bytes processed, into buffer, which must have room for 49 characters and a
// terminating null
static void PrintContext(const u32 *state, u64 bytes, char *buffer)
{
  u8 hash[16];

  for (size_t index = 0; index < 4; index++)
  {
    // Convert the state from internal format to little endian format, as Final does
    hash[4*index+3] = (u8)((state[index] >> 24) & 0xFF);
    hash[4*index+2] = (u8)((state[index] >> 16) & 0xFF);
    hash[4*index+1] = (u8)((state[index] >>  8) & 0xFF);
    hash[4*index+0] = (u8)((state[index] >>  0) & 0xFF);
  }

  u8 count[8];

  for (size_t index = 0; index < 8; index++)
  {
    // Most significant byte first, so the count reads as a number
    count[index] = (u8)((bytes >> (56 - 8*index)) & 0xFF);
  }

  buffer = PrintBytes(hash, sizeof(hash), buffer);
  *buffer++ = ':';
  *PrintBytes(count, sizeof(count), buffer) = 0;
}

std::ostream& operator<<(std::ostream &result, const MD5Context &c)
{
  char buffer[50];

  PrintContext(c.state, c.bytes, buffer);

  return result << buffer;
}

std::string MD5Context::print(void) const
{
  char buffer[50];

  PrintContext(state, bytes, buffer);

  return buffer;
}

#endif // PAR2_NO_REFERENCE_MD5

} // namespace par2
