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

#ifndef __FACTOREDPROCESSOR_H__
#define __FACTOREDPROCESSOR_H__

#include <functional>
#include <future>
#include <memory>
#include <vector>

#include <par2/backends.h>
#include <par2/libpar2.h>

#include "erasuresolutions.h"
#include "errorlog.h"
#include "galois.h"
#include "reedsolomon.h"

namespace par2
{

// Multiplies input blocks with a Processor, and gives it the factors it needs
// with each of them. The Reed Solomon matrix they come from is solved only once
// the processor has declined to work them out for itself.
//
// For each chunk, start it, skip or submit every input block in turn, end the
// input, and take the output blocks. SetRecoveryExponents is called after
// starting each chunk of a create, and SetErasures before the first chunk of a
// region. No more than NUM_TRANSFER_BUFFERS submissions may be unfinished at
// once, and they are to be waited for in the order they were made.
class FactoredProcessor
{
public:
  // solutions is shared by the processors of one region rebuild
  FactoredProcessor(Par2Observer                     *observer,
                    Verbosity                         verbosity,
                    ErrorLog                         &errorlog,
                    std::shared_ptr<ErasureSolutions> solutions = std::make_shared<ErasureSolutions>());

  // Build the processor, which is the reference processor where factory is
  // empty, to accumulate outputcount blocks of up to maxlength bytes each
  bool Build(const std::function<std::unique_ptr<Processor>(const ProcessorConfig &)> &factory,
             const ProcessorConfig &config,
             size_t maxlength,
             u32 outputcount);

  // Start a chunk of this length, with every output block at zero
  void StartChunk(size_t length);

  // The output blocks are the recovery blocks with these exponents, made from
  // inputcount source blocks. Both are the same for every chunk.
  bool SetRecoveryExponents(u32 inputcount, const std::vector<u16> &exponents);

  // The output blocks are the source blocks present marks missing, made from
  // those which were found and then from recovery blocks. exponents holds those
  // of every recovery block available, lowest first, and is left holding the
  // ones to submit, in order. Returns eRepairNotPossible when they cannot make
  // the missing blocks.
  Result SetErasures(const std::vector<bool> &present, std::vector<u16> &exponents);

  // Skip the next input block of the chunk, of which only the first datalength
  // bytes may not be zero, if the processor can do without it. False when it has
  // to be submitted.
  bool SkipInput(u64 datalength);

  // Submit the next input block of the chunk, once the processor has room for
  // it. data is as long as the chunk, and only its first datalength bytes may
  // not be zero. The future is ready once data may be overwritten.
  std::future<void> AddInput(const void *data, u64 datalength);

  // Wait for every submitted input block to be processed
  void EndInput(void);

  // An output block, which is copied into buffer unless the processor keeps it
  // where it can be read, or null when the processor could not produce it
  const void *GetOutput(u32 index, void *buffer);

private:
  // How much of an input block the processor is given. The reference processor
  // is given whole words of its data, and an application's the whole chunk.
  size_t SubmittedLength(u64 datalength) const;

  // Take factors from a matrix, or give the processor none where it is null
  void UseMatrix(const ReedSolomon<Galois16> *matrix);

  Par2Observer                     *observer;     // Notified of progress, or 0
  Verbosity                         verbosity;    // How much detail it is given
  ErrorLog                         &errorlog;     // Given the reason for a failure

  u32                               outputcount;  // How many output blocks there are
  size_t                            chunklength;  // The length of each block in this chunk
  u32                               inputs;       // How many input blocks there have been in this chunk
  u32                               submissions;  // How many of them were submitted
  bool                              reference;    // Whether the processor is the reference processor

  std::shared_ptr<ErasureSolutions> solutions;    // The matrices of a region rebuild, and the reference processor's multiply table
  ReedSolomon<Galois16>             creatematrix; // The matrix of a create
  bool                              solved;       // Whether creatematrix has been
  const ReedSolomon<Galois16>      *matrix;       // The matrix in use, or null when the processor has its own factors
  std::vector<u16>                  factors;      // A matrix column for each submission which can be unfinished

  // Destroyed before the factors and multiply table it reads
  std::unique_ptr<Processor>        processor;
};

} // namespace par2

#endif // __FACTOREDPROCESSOR_H__
