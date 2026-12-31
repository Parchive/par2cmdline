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

#ifndef __OWN_BACKENDS_H__
#define __OWN_BACKENDS_H__

#include "libpar2internal.h"
#include "reference_md5stream.h"

// Backends an application might have of its own, made from the library's sources

namespace par2
{

// Solves its own matrix, and so is given no factors
class OwnProcessor : public Processor
{
public:
  bool Init(size_t maxlength, u32 count) override
  {
    outputs.assign(count, std::vector<u8>((maxlength + 3) & ~(size_t)3));
    return true;
  }

  void SetChunkLength(size_t _length) override {length = _length;}

  void ResetOutput(void) override
  {
    for (auto &output : outputs)
      std::fill(output.begin(), output.end(), (u8)0);
  }

  bool OfferRecoveryExponents(u32 inputcount, const u16 *exponents, u32 count) override
  {
    matrix.reset(new ReedSolomon<Galois16>);
    bool solved = matrix->SetInput(inputcount);
    for (u32 index=0; index<count; index++)
      solved = solved && matrix->SetOutput(false, exponents[index]);
    return solved && matrix->Compute(0, vbNone);
  }

  bool OfferErasures(const std::vector<bool> &present, std::vector<u16> &exponents) override
  {
    matrix.reset(new ReedSolomon<Galois16>);
    bool solved = matrix->SetInput(present);
    for (u16 exponent : exponents)
      solved = solved && matrix->SetOutput(true, exponent);
    if (!solved || !matrix->Compute(0, vbNone))
      return false;

    exponents = matrix->UsedExponents();
    return true;
  }

  void WaitForAdd(void) override {}

  std::future<void> AddInput(const void *data, size_t datalength, u32 inputindex, const u16 *) override
  {
    for (u32 index=0; index<outputs.size(); index++)
      matrix->MultiplyAdd(matrix->GetFactor(inputindex, index), datalength, data, outputs[index].data());

    std::promise<void> done;
    done.set_value();
    return done.get_future();
  }

  void EndInput(void) override {}

  bool GetOutput(u32 index, void *out) override
  {
    memcpy(out, outputs[index].data(), length);
    return true;
  }

private:
  size_t                                  length = 0;
  std::unique_ptr<ReedSolomon<Galois16> > matrix;
  std::vector<std::vector<u8> >           outputs;
};

class OwnHasher : public Hasher
{
public:
  bool Init(u64, size_t _blocklength, bool) override
  {
    blocklength = _blocklength;
    return true;
  }

  void SubmitBlocks(const void *data, u32 count, size_t filelength) override
  {
    for (u32 block=0; block<count; block++)
    {
      hashes.resize(hashes.size() + 20);
      HashBlock((const u8*)data + block * blocklength, &hashes[hashes.size() - 20]);
    }

    full.Update(data, filelength);
    first16k.Update(data, (size_t)std::min<u64>(filelength, 16384 - std::min<u64>(16384, hashed)));
    hashed += filelength;
  }

  void CollectBlocks(void *out, u32 count) override
  {
    memcpy(out, hashes.data(), (size_t)count * 20);
    hashes.erase(hashes.begin(), hashes.begin() + (size_t)count * 20);
  }

  void CheckBlocks(const void *data, u32 count, size_t, const void *expected, char *matched) override
  {
    for (u32 block=0; block<count; block++)
    {
      u8 hash[20];
      HashBlock((const u8*)data + block * blocklength, hash);
      matched[block] = memcmp(hash, (const u8*)expected + block * 20, 20) == 0;
    }
  }

  void EndFile(void *hashfull, void *hash16k) override
  {
    MD5Hash hash;
    full.Final(hash);
    memcpy(hashfull, hash.hash, 16);
    first16k.Final(hash);
    memcpy(hash16k, hash.hash, 16);
  }

private:
  void HashBlock(const u8 *data, u8 *out)
  {
    MD5Context context;
    context.Update(data, blocklength);
    MD5Hash hash;
    context.Final(hash);
    memcpy(out, hash.hash, 16);

    const u32 crc = ~0 ^ CRCUpdateBlock(~0, blocklength, data);
    for (int index=0; index<4; index++)
      out[16 + index] = (u8)(crc >> (8 * index));
  }

  size_t          blocklength = 0;
  u64             hashed = 0;
  MD5Context      full;
  MD5Context      first16k;
  std::vector<u8> hashes;
};

} // namespace par2

#endif // __OWN_BACKENDS_H__
