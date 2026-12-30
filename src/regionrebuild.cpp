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

#include "libpar2internal.h"
#include "regionrebuild.h"
#include "erasuresolutions.h"

#include <deque>

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

namespace
{

// A region, and what it takes to rebuild the blocks erased in it
struct RepairRegion
{
  u64                          offset = 0;
  u64                          length = 0;
  std::vector<bool>            present;         // Whether each source block is read here or rebuilt
  std::vector<DataBlock*>      outputblocks;    // Which DataBlocks have to be calculated using RS
  std::vector<DataBlock*>      recoveryblocks;  // The recovery blocks read, in the order they are submitted
  const ReedSolomon<Galois16> *matrix = 0;      // The coefficients, or null when the processor has its own
  std::vector<u16>             factors;         // A matrix column for each transfer buffer

  // Multiplies the input blocks by the region's matrix, and is destroyed before
  // the factors it reads
  std::unique_ptr<Processor>   processor;
};

// One call of RebuildRegions
class RegionRebuild
{
public:
  RegionRebuild(u64                              blocksize,
                std::vector<DataBlock>          &sourceblocks,
                std::vector<DataBlock>          &targetblocks,
                const std::map<u32, DataBlock*> &recoveryblocks,
                const RegionRebuildSettings     &settings)
    : blocksize(blocksize)
    , sourceblockcount((u32)sourceblocks.size())
    , sourceblocks(sourceblocks)
    , targetblocks(targetblocks)
    , recoveryblocks(recoveryblocks)
    , settings(settings)
    , chunksize(0)
    , transferbuffer()
    , outputbuffer()
    , readblocks()
    , copyblocks()
    , erasuresolutions()
    , rs()
    , regions()
  {
  }

  Result Run(std::vector<DamageRegion> damaged, RegionRebuildOutcome &outcome);

private:
  void PlanRegions(std::vector<DamageRegion> damaged);
  Result SolveRegion(RepairRegion &region);
  bool AllocateBuffers(void);
  std::vector<u32> ThreadShares(void) const;
  bool BuildProcessor(RepairRegion &region, u32 threads);
  bool ProcessData(u64 blockoffset, size_t blocklength, ProgressMeter<u64> &progress);
  void CountWritten(std::map<const DiskFile*, u64> &byteswritten) const;

  bool IsCancelled(void) const {return settings.cancelled.load(std::memory_order_relaxed);}

  const u64                        blocksize;
  const u32                        sourceblockcount;
  std::vector<DataBlock>          &sourceblocks;      // Where each source block was found
  std::vector<DataBlock>          &targetblocks;      // Where each source block is written
  const std::map<u32, DataBlock*> &recoveryblocks;    // The recovery blocks by exponent
  const RegionRebuildSettings     &settings;

  u64                              chunksize;         // How much of a block can be processed.
  std::unique_ptr<u8[]>            transferbuffer;    // Input blocks in flight (chunksize * NUM_TRANSFER_BUFFERS)
  std::unique_ptr<u8[]>            outputbuffer;      // Buffer for writing DataBlocks (chunksize)

  std::vector<DataBlock*>          readblocks;        // Where each source block is read from, null for nowhere
  std::vector<DataBlock*>          copyblocks;        // Where each source block is copied to, null for nowhere
  ErasureSolutions                 erasuresolutions;  // The matrix for each erased set
  ReedSolomon<Galois16>            rs;                // Multiplies for the reference processor

  // What the rebuild works through, in order. The processors use the members
  // above, so they are destroyed first.
  std::vector<RepairRegion>        regions;
};

Result RegionRebuild::Run(std::vector<DamageRegion> damaged, RegionRebuildOutcome &outcome)
{
  // Work out which data blocks each region reads, which need to be copied
  // directly to the output, and which need to be recreated.
  PlanRegions(std::move(damaged));

  u32 outputcount = 0;
  for (const RepairRegion &region : regions)
    outputcount = std::max(outputcount, (u32)region.outputblocks.size());

  // Whether any region rebuilds more blocks than there are recovery blocks
  if (outputcount > recoveryblocks.size())
    return eRepairNotPossible;

  // Allocate memory buffers for reading and writing data to disk
  if (!AllocateBuffers())
    return eMemoryError;

  // Build a processor for each region, with its share of the threads, offer it
  // the region's erasures, and solve every matrix before anything is written
  const std::vector<u32> shares = ThreadShares();
  for (size_t index = 0; index < regions.size(); index++)
  {
    RepairRegion &region = regions[index];
    if (!BuildProcessor(region, shares[index]))
      return eMemoryError;

    const Result computed = SolveRegion(region);
    if (computed != eSuccess)
      return computed;
  }

  // Blocks copied to the output are copied whole, and otherwise only what
  // the regions span is read
  const bool copies = std::any_of(copyblocks.begin(), copyblocks.end(),
                                  [](const DataBlock *block) {return 0 != block && block->IsSet();});
  u64 blockoffset = 0;
  u64 regionsend = 0;
  if (copies)
  {
    regionsend = blocksize;
  }
  else if (!regions.empty())
  {
    blockoffset = regions.front().offset;
    regionsend = regions.back().offset + regions.back().length;
  }

  // Every block read is read once over each chunk, for every region at once
  u64 totaldata = 0;
  for (const DataBlock *block : readblocks)
    totaldata += 0 != block ? regionsend - blockoffset : 0;
  for (const RepairRegion &region : regions)
    totaldata += region.length * region.recoveryblocks.size();

  // Set the total amount of data to be processed.
  ProgressMeter<u64> progress(totaldata, phProcessing, settings.observer);

  outcome.writing = true;

  while (blockoffset < regionsend)
  {
    // Work out how much data to process this time.
    size_t blocklength = (size_t)std::min((u64)chunksize, regionsend-blockoffset);

    // Read source data, process it through the RS matrix and write it to disk.
    if (!ProcessData(blockoffset, blocklength, progress))
    {
      if (IsCancelled())
        return eCancelled;

      settings.errorlog.RecordIfNone(ecProcessorFailed, "Could not rebuild the missing blocks");
      return eFileIOError;
    }

    // Advance to the next offset within each block
    blockoffset += blocklength;

    // Stopping before the last chunk leaves every file partly written
    if (blockoffset < regionsend && IsCancelled())
      return eCancelled;
  }

  CountWritten(outcome.byteswritten);

  return eSuccess;
}

// Divide the blocks into the regions a repair works through, each of which
// rebuilds at least one block, and work out where each block is read from,
// which blocks are copied directly to the output, and which each region
// rebuilds.
void RegionRebuild::PlanRegions(std::vector<DamageRegion> damaged)
{
  readblocks.assign(sourceblockcount, 0);
  copyblocks.assign(sourceblockcount, 0);

  std::vector<DamageRegion> planned = MergeDamagedRegions(std::move(damaged),
                                                         (u32)recoveryblocks.size(),
                                                         MAX_REPAIR_REGIONS);

  for (u32 index = 0; index < sourceblockcount; index++)
  {
    if (sourceblocks[index].IsSet())
    {
      // The block is read as input, and might also need to be copied
      readblocks[index] = &sourceblocks[index];
      copyblocks[index] = &targetblocks[index];
    }
  }

  for (DamageRegion &damage : planned)
  {
    RepairRegion region;
    region.offset = damage.offset;
    region.length = damage.length;
    region.present = std::move(damage.present);

    for (u32 index = 0; index < sourceblockcount; index++)
    {
      if (!region.present[index])
      {
        region.outputblocks.push_back(&targetblocks[index]);
      }
      else if (!sourceblocks[index].IsSet())
      {
        // Damaged elsewhere, the block is read where it is being repaired
        assert(targetblocks[index].IsSet());
        readblocks[index] = &targetblocks[index];
      }
    }

    regions.push_back(std::move(region));
  }
}

// Offer a region's erasures to its processor, solve the Reed Solomon matrix
// when it declines them, and note the recovery blocks the region reads.
Result RegionRebuild::SolveRegion(RepairRegion &region)
{
  std::vector<u16> available;
  for (const auto &recoveryblock : recoveryblocks)
    available.push_back((u16)recoveryblock.first);

  ErasureSolution solution;
  const Result solved = erasuresolutions.Solve(region.present, available, *region.processor,
                                               settings.observer, settings.verbosity,
                                               settings.errorlog, solution);
  if (solved != eSuccess)
    return solved;

  region.matrix = solution.matrix;
  region.factors.resize(region.matrix ? region.outputblocks.size() * NUM_TRANSFER_BUFFERS : 0);

  for (u16 exponent : solution.exponents)
  {
    auto recoveryblock = recoveryblocks.find(exponent);
    if (recoveryblock == recoveryblocks.end())
    {
      settings.errorlog.Record(ecInternalError, "The Reed Solomon matrix used a recovery block which was not loaded");
      return eLogicError;
    }

    region.recoveryblocks.push_back(recoveryblock->second);
  }

  return eSuccess;
}

// Allocate memory buffers for reading and writing data to disk.
bool RegionRebuild::AllocateBuffers(void)
{
  // The output the processors of every region hold together, for chunks of a
  // given size
  const auto held = [this](u64 size)
  {
    u64 bytes = 0;
    for (const RepairRegion &region : regions)
      bytes += region.outputblocks.size() * std::min(size, region.length);
    return bytes;
  };

  // The largest chunk, in whole words, whose output fits the memory limit
  u64 low = 1;
  u64 high = std::max<u64>(1, blocksize / 4);
  while (low < high)
  {
    const u64 middle = low + (high - low + 1) / 2;
    if (held(middle * 4) <= settings.memorylimit)
      low = middle;
    else
      high = middle - 1;
  }
  chunksize = held(blocksize) <= settings.memorylimit ? blocksize : low * 4;

  if (MAX_CHUNK_SIZE != 0 && chunksize > MAX_CHUNK_SIZE)
    chunksize = MAX_CHUNK_SIZE;

  // Allocate the two buffers
  transferbuffer.reset(AllocateBytes((size_t)chunksize * NUM_TRANSFER_BUFFERS));
  outputbuffer.reset(AllocateBytes((size_t)chunksize));

  if (settings.observer && settings.verbosity >= vbDebug)
    settings.observer->OnDetail(vbDebug, "[DEBUG] Process chunk size: " + std::to_string(chunksize));

  if (!transferbuffer || !outputbuffer)
  {
    settings.errorlog.Record(ecOutOfMemory, "Could not allocate the transfer buffers");
    return false;
  }

  return true;
}

// The threads each region's processor works with: one for each region, and
// those left over shared among them by the bytes each rebuilds, the largest
// remainders first
std::vector<u32> RegionRebuild::ThreadShares(void) const
{
  const u32 threads = std::max(1u, settings.threads);
  std::vector<u32> shares(regions.size(), 1);

  if (regions.empty() || regions.size() >= threads)
    return shares;

  u64 work = 0;
  for (const RepairRegion &region : regions)
    work += region.length * region.outputblocks.size();

  const u32 spare = threads - (u32)regions.size();
  u32 given = 0;
  std::vector<std::pair<u64, size_t> > remainders;
  for (size_t index = 0; index < regions.size(); index++)
  {
    const RepairRegion &region = regions[index];

    const u64 scaled = spare * region.length * region.outputblocks.size();
    shares[index] += (u32)(scaled / work);
    given += (u32)(scaled / work);
    remainders.push_back(std::make_pair(scaled % work, index));
  }

  std::stable_sort(remainders.begin(), remainders.end(),
            [](const std::pair<u64, size_t> &a, const std::pair<u64, size_t> &b) {return a.first > b.first;});
  for (size_t next = 0; given < spare; next++, given++)
    shares[remainders[next].second]++;

  return shares;
}

// Build the processor for a region, with threads to work with, for chunks of
// the size AllocateBuffers chose cut to the region
bool RegionRebuild::BuildProcessor(RepairRegion &region, u32 threads)
{
  ProcessorConfig config;
  config.numthreads = threads;
  config.memorylimit = settings.memorylimit;

  region.processor = settings.processor
    ? settings.processor(config)
    : std::unique_ptr<Processor>(new ReferenceProcessor(rs, threads));

  if (!region.processor)
  {
    settings.errorlog.Record(ecProcessorFailed, "The processor the application supplied built nothing");
    return false;
  }

  if (!region.processor->Init((size_t)std::min((u64)chunksize, region.length), (u32)region.outputblocks.size()))
  {
    settings.errorlog.Record(ecOutOfMemory, "The processor could not allocate its buffers");
    return false;
  }

  return true;
}

// Read the chunk of every block once, process the part of it each region
// covers through that region's matrix, and write what is rebuilt to disk.
bool RegionRebuild::ProcessData(u64 blockoffset, size_t blocklength, ProgressMeter<u64> &progress)
{
  // A region which covers part of this chunk, and how far it has got
  struct Active
  {
    RepairRegion *region;
    size_t        skip;        // Where it starts in the chunk
    size_t        length;      // How much of the chunk it covers
    u32           inputindex;  // Next input column (counting skipped zero-padding blocks too)
  };

  std::vector<Active> active;
  for (RepairRegion &region : regions)
  {
    const u64 from = std::max(blockoffset, region.offset);
    const u64 to = std::min(blockoffset + blocklength, region.offset + region.length);
    if (from >= to)
      continue;

    Active part;
    part.region = &region;
    part.skip = (size_t)(from - blockoffset);
    part.length = (size_t)(to - from);
    part.inputindex = 0;

    region.processor->SetChunkLength(part.length);
    region.processor->ResetOutput();

    active.push_back(part);
  }

  DiskFile *lastopenfile = NULL;
  bool failed = false;

  // Whether a cancel stopped the work before the whole chunk was read
  bool stopped = false;

  // Whether the last file was opened here, rather than for update beforehand
  bool lastopenedbyus = false;

  // Every buffer starts free, and comes free again once each region given it
  // has finished with it
  std::vector<std::shared_future<void> > bufferfree[NUM_TRANSFER_BUFFERS];
  u32 bufferindex = 0;

  // With more regions than threads, no more submissions are multiplied at once
  // than there are threads, the oldest finishing before another is made
  const size_t inflightlimit = active.size() > std::max(1u, settings.threads) ? std::max(1u, settings.threads) : 0;
  std::deque<std::shared_future<void> > inflight;

  // Read length bytes from offset in block into the next free buffer
  auto read = [&](DataBlock *block, u64 offset, size_t length) -> void* {
    if (IsCancelled())
    {
      stopped = true;
      return 0;
    }

    // Are we reading from a new file?
    if (lastopenfile != block->GetDiskFile())
    {
      // Close the last file
      if (lastopenfile != NULL && lastopenedbyus)
      {
        lastopenfile->Close();
      }

      // Open the new file
      lastopenfile = block->GetDiskFile();
      lastopenedbyus = !lastopenfile->IsOpen();
      if (lastopenedbyus && !lastopenfile->Open())
      {
        settings.errorlog.RecordIfNone(ecFileOpenFailed, "Could not reopen the file to read from",
                              lastopenfile->FileName());
        failed = true;
        return 0;
      }
    }

    // Wait for the next input buffer to come free
    void *inputbuffer = &transferbuffer[(size_t)chunksize * bufferindex];
    for (std::shared_future<void> &free : bufferfree[bufferindex])
      free.get();
    bufferfree[bufferindex].clear();

    if (!block->ReadData(offset, length, inputbuffer))
    {
      failed = true;
      return 0;
    }

    return inputbuffer;
  };

  // Process data against every output block of a region
  auto submit = [&](Active &part, const void *data, size_t length) {
    RepairRegion &region = *part.region;
    const u32 outputcount = (u32)region.outputblocks.size();

    // Look up the matrix column, unless the processor has its own
    u16 *column = region.matrix ? &region.factors[(size_t)bufferindex * outputcount] : NULL;
    if (region.matrix)
    {
      for (u32 outputindex=0; outputindex<outputcount; outputindex++)
        column[outputindex] = region.matrix->GetFactor(part.inputindex, outputindex);
    }

    for (; inflightlimit != 0 && inflight.size() >= inflightlimit; inflight.pop_front())
      inflight.front().wait();

    region.processor->WaitForAdd();
    std::shared_future<void> processed = region.processor->AddInput(data, length, part.inputindex, column).share();
    bufferfree[bufferindex].push_back(processed);
    if (inflightlimit != 0)
      inflight.push_back(processed);
    part.inputindex++;
  };

  // For each source block, read once for every region it is present in
  for (u32 index = 0; index < sourceblockcount && !failed && !stopped; index++)
  {
    if (0 == readblocks[index])
      continue;

    DataBlock *copyblock = copyblocks[index];
    // Only the built-in processor can omit or shorten zero-padded submissions.
    // An application processor expects full chunks and contiguous input indices.
    auto active_length = [&](const Active &part) -> size_t {
      if (settings.processor)
        return part.length;
      const u64 start = blockoffset + part.skip;
      const u64 len = readblocks[index]->GetLength();
      if (len <= start)
        return 0;
      const size_t have = (size_t)std::min<u64>(part.length, len - start);
      return std::min(part.length, (have + 3) & ~(size_t)3);
    };
    const bool copies = 0 != copyblock && copyblock->IsSet() && copyblock->GetLength() > blockoffset;
    const bool used = std::any_of(active.begin(), active.end(), [&](const Active &part) {
      return part.region->present[index] && active_length(part) > 0;
    });

    if (!copies && !used)
    {
      for (Active &part : active)
      {
        if (part.region->present[index])
          part.inputindex++;
      }
      progress.Add(blocklength);
      continue;
    }

    void *inputbuffer = read(readblocks[index], blockoffset, blocklength);
    if (0 == inputbuffer)
      break;

    // Does this block need to be copied to the target file
    size_t wrote;
    if (copies && !copyblock->WriteData(blockoffset, blocklength, inputbuffer, wrote))
    {
      failed = true;
      break;
    }

    for (Active &part : active)
    {
      if (!part.region->present[index])
        continue;

      const size_t len = active_length(part);
      if (len == 0)
        part.inputindex++;
      else
        submit(part, (const u8*)inputbuffer + part.skip, len);
    }

    bufferindex = (bufferindex + 1) % NUM_TRANSFER_BUFFERS;

    progress.Add(blocklength);
  }

  // Then the recovery blocks each region uses, over its own part of the chunk
  for (Active &part : active)
  {
    for (DataBlock *recoveryblock : part.region->recoveryblocks)
    {
      if (failed || stopped)
        break;

      void *inputbuffer = read(recoveryblock, blockoffset + part.skip, part.length);
      if (0 == inputbuffer)
        break;

      submit(part, inputbuffer, part.length);
      bufferindex = (bufferindex + 1) % NUM_TRANSFER_BUFFERS;

      progress.Add(part.length);
    }
  }

  for (Active &part : active)
    part.region->processor->EndInput();

  // Close the last file
  if (lastopenfile != NULL && lastopenedbyus)
  {
    lastopenfile->Close();
  }

  if (failed || stopped)
    return false;

  // The submissions still in the buffers have not been checked
  for (std::vector<std::shared_future<void> > &submitted : bufferfree)
  {
    for (std::shared_future<void> &processed : submitted)
      ThrowIfFailed(processed);
  }

  // For each output block that has been recomputed
  for (Active &part : active)
  {
    Processor &processor = *part.region->processor;
    const u64 offset = blockoffset + part.skip;

    for (u32 outputindex=0; outputindex<part.region->outputblocks.size(); outputindex++)
    {
      // Take the accumulated output block from the processor
      const void *outbuf = processor.PeekOutput(outputindex);
      if (outbuf == NULL)
      {
        if (!processor.GetOutput(outputindex, outputbuffer.get()))
        {
          settings.errorlog.Record(ecProcessorFailed, "The processor could not return the rebuilt data");
          return false;
        }
        outbuf = outputbuffer.get();
      }

      // Write the data to the target file
      size_t wrote;
      if (!part.region->outputblocks[outputindex]->WriteData(offset, part.length, outbuf, wrote))
        return false;
    }
  }

  return true;
}

// Add up the bytes copied and rebuilt into each target file
void RegionRebuild::CountWritten(std::map<const DiskFile*, u64> &byteswritten) const
{
  for (const DataBlock *block : copyblocks)
  {
    if (0 != block && block->IsSet())
      byteswritten[block->GetDiskFile()] += block->GetLength();
  }

  for (const RepairRegion &region : regions)
  {
    for (const DataBlock *block : region.outputblocks)
    {
      if (block->IsSet() && block->GetLength() > region.offset)
        byteswritten[block->GetDiskFile()] += std::min(region.length, block->GetLength() - region.offset);
    }
  }
}

} // namespace

Result RebuildRegions(std::vector<DamageRegion>        regions,
                      u64                              blocksize,
                      std::vector<DataBlock>          &sourceblocks,
                      std::vector<DataBlock>          &targetblocks,
                      const std::map<u32, DataBlock*> &recoveryblocks,
                      const RegionRebuildSettings     &settings,
                      RegionRebuildOutcome            &outcome)
{
  RegionRebuild rebuild(blocksize, sourceblocks, targetblocks, recoveryblocks, settings);

  return rebuild.Run(std::move(regions), outcome);
}

} // namespace par2
