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

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "libpar2internal.h"
#include "reference_processor.h"
#include "regionrebuild.h"

#include "failingnew.h"

using namespace par2;


static const u64 BLOCKSIZE = 4096;
static const u32 BLOCKCOUNT = 4;
static const u64 FILESIZE = 3 * BLOCKSIZE + 1000;
static const u32 RECOVERYCOUNT = 2;

// What a test asks of the processors a rebuild is given, and what became of them
struct Hooks
{
  u32                built = 0;
  size_t             held = 0;          // The most output they hold together
  bool               builds = true;     // Whether a processor is built at all
  bool               inits = true;      // Whether Init succeeds
  bool               outputs = true;    // Whether GetOutput succeeds
  u32                submissions = 0;   // How many submissions have been made
  u32                failing = 0;       // The submission whose future holds an exception
  u32                unfinished = 0;    // The first submission whose future is never ready
  bool               deferred = false;  // Whether the futures do nothing until they are waited for
  u32                chunks = 0;        // How many chunks have ended
  u32                cancelafter = 0;   // Cancel at the end of this chunk
  std::atomic<bool>  cancelled{false};
};

// A reference processor which follows the hooks
class HookedProcessor : public Processor
{
public:
  HookedProcessor(u32 threads, Hooks &hooks) : rs(), inner(rs, threads), hooks(hooks) {}

  bool Init(size_t maxlength, u32 outputcount) override
  {
    hooks.held += maxlength * outputcount;
    return hooks.inits && inner.Init(maxlength, outputcount);
  }
  void SetChunkLength(size_t length) override {inner.SetChunkLength(length);}
  void ResetOutput(void) override {inner.ResetOutput();}
  void WaitForAdd(void) override {inner.WaitForAdd();}
  std::future<void> AddInput(const void *data, size_t length, u32 inputindex, const u16 *factors) override
  {
    std::future<void> processed = Submit(data, length, inputindex, factors);
    if (!hooks.deferred)
      return processed;

    return std::async(std::launch::deferred, [processed = std::move(processed)]() mutable {processed.get();});
  }
  void EndInput(void) override
  {
    inner.EndInput();
    if (++hooks.chunks == hooks.cancelafter)
      hooks.cancelled = true;
  }
  bool GetOutput(u32 index, void *out) override {return hooks.outputs && inner.GetOutput(index, out);}

private:
  std::future<void> Submit(const void *data, size_t length, u32 inputindex, const u16 *factors)
  {
    std::future<void> processed = inner.AddInput(data, length, inputindex, factors);
    hooks.submissions++;

    std::promise<void> promise;
    if (hooks.submissions == hooks.failing)
    {
      promise.set_exception(std::make_exception_ptr(std::runtime_error("the submission failed")));
      return promise.get_future();
    }
    if (hooks.unfinished != 0 && hooks.submissions >= hooks.unfinished)
    {
      promises.push_back(std::move(promise));
      return promises.back().get_future();
    }
    return processed;
  }

  ReedSolomon<Galois16>            rs;
  ReferenceProcessor               inner;
  Hooks                           &hooks;
  std::vector<std::promise<void> > promises;
};

// A processor which solves the erasures it is offered itself, counting them
class SolvingProcessor : public Processor
{
public:
  SolvingProcessor(u32 threads, u32 &offered) : rs(), inner(rs, threads), offered(offered) {}

  bool OfferErasures(const std::vector<bool> &present, std::vector<u16> &exponents) override
  {
    offered++;
    rs.SetInput(present);
    for (u16 exponent : exponents)
      rs.SetOutput(true, exponent);
    if (!rs.Compute(0))
      return false;
    exponents = rs.UsedExponents();
    return true;
  }

  bool Init(size_t maxlength, u32 _outputcount) override
  {
    outputcount = _outputcount;
    return inner.Init(maxlength, outputcount);
  }
  void SetChunkLength(size_t length) override {inner.SetChunkLength(length);}
  void ResetOutput(void) override {inner.ResetOutput();}
  void WaitForAdd(void) override {inner.WaitForAdd();}
  std::future<void> AddInput(const void *data, size_t length, u32 inputindex, const u16 *factors) override
  {
    // Given factors, the matrix was solved for a processor which has its own
    given += factors ? 1 : 0;

    std::vector<u16> &column = columns[inputindex];
    column.clear();
    for (u32 output = 0; output < outputcount; output++)
      column.push_back(rs.GetFactor(inputindex, output));
    return inner.AddInput(data, length, inputindex, column.data());
  }
  void EndInput(void) override {inner.EndInput();}
  bool GetOutput(u32 index, void *out) override {return given == 0 && inner.GetOutput(index, out);}

private:
  ReedSolomon<Galois16>             rs;
  std::map<u32, std::vector<u16> >  columns;
  ReferenceProcessor                inner;
  u32                              &offered;
  u32                               outputcount = 0;
  u32                               given = 0;
};

// A processor which multiplies each submission on a thread of its own, one at
// a time, and counts the submissions being multiplied across every processor
class OverlappingProcessor : public Processor
{
public:
  OverlappingProcessor(std::atomic<u32> &active, std::atomic<u32> &most) : active(active), most(most) {}

  bool Init(size_t maxlength, u32 outputcount) override
  {
    outputs.assign(outputcount, std::vector<u8>((maxlength + 3) & ~(size_t)3));
    return true;
  }
  void SetChunkLength(size_t length) override {chunklength = length;}
  void ResetOutput(void) override {for (auto &output : outputs) std::fill(output.begin(), output.end(), 0);}
  void WaitForAdd(void) override {}
  std::future<void> AddInput(const void *data, size_t length, u32, const u16 *factors) override
  {
    std::shared_future<void> done = std::async(std::launch::async, [this, data, length, factors] {
      std::lock_guard<std::mutex> lock(mutex);
      const u32 now = ++active;
      for (u32 seen = most; now > seen && !most.compare_exchange_weak(seen, now);) {}
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      for (size_t output = 0; output < outputs.size(); output++)
        rs.MultiplyAdd(factors[output], length, data, outputs[output].data());
      --active;
    }).share();
    pending.push_back(done);
    return std::async(std::launch::deferred, [done] {done.get();});
  }
  void EndInput(void) override
  {
    for (std::shared_future<void> &done : pending)
      done.get();
    pending.clear();
  }
  bool GetOutput(u32 index, void *out) override
  {
    memcpy(out, outputs[index].data(), chunklength);
    return true;
  }

private:
  ReedSolomon<Galois16>                  rs;
  std::mutex                             mutex;
  std::atomic<u32>                      &active;
  std::atomic<u32>                      &most;
  size_t                                 chunklength = 0;
  std::vector<std::vector<u8> >          outputs;
  std::vector<std::shared_future<void> > pending;
};

// A processor which works on a submission until it is destroyed, throws when
// given another, and notes whether what it was given lasted
class BusyProcessor : public Processor
{
public:
  explicit BusyProcessor(u32 &lasted) : lasted(lasted) {}
  ~BusyProcessor(void)
  {
    if (data && data[0] == firstbyte && std::equal(expected.begin(), expected.end(), factors))
      lasted++;
  }

  bool Init(size_t, u32 _outputcount) override {outputcount = _outputcount; return true;}
  void SetChunkLength(size_t) override {}
  void ResetOutput(void) override {}
  void WaitForAdd(void) override {}
  std::future<void> AddInput(const void *_data, size_t, u32, const u16 *_factors) override
  {
    if (data)
      throw std::runtime_error("the processor is busy");

    data = (const u8*)_data;
    firstbyte = data[0];
    factors = _factors;
    expected.assign(factors, factors + outputcount);
    return processed.get_future();
  }
  void EndInput(void) override {}
  bool GetOutput(u32, void *) override {return false;}

private:
  u32                &lasted;
  u32                 outputcount = 0;
  const u8           *data = 0;
  u8                  firstbyte = 0;
  const u16          *factors = 0;
  std::vector<u16>    expected;
  std::promise<void>  processed;
};

// A processor which takes the erasures it is offered with the recovery blocks it
// was told to choose, and multiplies nothing
class ChoosingProcessor : public Processor
{
public:
  explicit ChoosingProcessor(const std::vector<u16> &chosen) : chosen(chosen) {}

  bool Init(size_t, u32) override {return true;}
  void SetChunkLength(size_t length) override {chunklength = length;}
  void ResetOutput(void) override {}
  bool OfferErasures(const std::vector<bool> &, std::vector<u16> &exponents) override {exponents = chosen; return true;}
  void WaitForAdd(void) override {}
  std::future<void> AddInput(const void *, size_t, u32, const u16 *) override
  {
    std::promise<void> processed;
    processed.set_value();
    return processed.get_future();
  }
  void EndInput(void) override {}
  bool GetOutput(u32, void *out) override {memset(out, 0, chunklength); return true;}

private:
  const std::vector<u16> chosen;
  size_t                 chunklength = 0;
};

// Do work, and return how many multiply tables were built meanwhile
template<typename Work>
static u32 TablesBuilt(const Work &work)
{
  countedsize = sizeof(GaloisLongMultiplyTable<Galois16>);
  countedallocations = 0;
  work();
  countedsize = 0;
  return countedallocations;
}

// Counts the progress reported on solving a matrix, and the matrices solved
class SolvingObserver : public Par2Observer
{
public:
  void OnProgress(Phase phase, u32 thousandths) override
  {
    reports += phase == phConstructing || phase == phSolving ? 1 : 0;
    matrices += phase == phConstructing && thousandths == 1000 ? 1 : 0;
  }

  u32 reports = 0;
  u32 matrices = 0;
};

// A file of four blocks, the last of them short, and two recovery blocks for it
class BlockSet
{
public:
  explicit BlockSet(const std::string &name)
    : datafile(name + ".data")
    , recoveryfile(name + ".recovery")
    , targetfile(name + ".target")
    , original()
    , hooks()
    , processor()
    , threads(2)
    , memorylimit(1048576)
    , observer(0)
    , errorlog()
    , data(&errorlog)
    , recovery(&errorlog)
    , target(&errorlog)
    , sourceblocks(BLOCKCOUNT)
    , targetblocks(BLOCKCOUNT)
    , recoverydata(RECOVERYCOUNT)
    , recoveryblocks()
  {
    Clean();

    processor = [this](const ProcessorConfig &config)
    {
      hooks.built++;
      return std::unique_ptr<Processor>(hooks.builds ? new HookedProcessor(config.numthreads, hooks) : 0);
    };

    for (u64 i = 0; i < FILESIZE; ++i)
      original.push_back((char)(i * 31 + i / 256 + i / 4099));
    Write(datafile, original);

    ReedSolomon<Galois16> rs;
    rs.SetInput(BLOCKCOUNT);
    rs.SetOutput(false, 0, (u16)(RECOVERYCOUNT - 1));
    rs.Compute(0);

    std::vector<char> parity(RECOVERYCOUNT * BLOCKSIZE);
    for (u32 input = 0; input < BLOCKCOUNT; ++input)
    {
      std::vector<char> block(original.begin() + (std::ptrdiff_t)(input * BLOCKSIZE),
                              original.begin() + (std::ptrdiff_t)std::min(FILESIZE, (input + 1) * BLOCKSIZE));
      block.resize(BLOCKSIZE);
      for (u32 output = 0; output < RECOVERYCOUNT; ++output)
        rs.MultiplyAdd(rs.GetFactor(input, output), BLOCKSIZE, block.data(), &parity[output * BLOCKSIZE]);
    }
    Write(recoveryfile, parity);

    recovery.Open(recoveryfile);
    recovery.Close();
    for (u32 exponent = 0; exponent < RECOVERYCOUNT; ++exponent)
    {
      Place(recoverydata[exponent], recovery, exponent * BLOCKSIZE, BLOCKSIZE);
      recoveryblocks[exponent] = &recoverydata[exponent];
    }
  }

  ~BlockSet()
  {
    for (DiskFile *file : {&data, &recovery, &target})
    {
      if (file->IsOpen())
        file->Close();
    }
    Clean();
  }

  // Overwrite the ranges with zeroes
  void Damage(const std::vector<Par2ByteRange> &ranges)
  {
    std::fstream file(datafile, std::ios::binary | std::ios::in | std::ios::out);
    for (const Par2ByteRange &range : ranges)
    {
      file.seekp((std::streamoff)range.offset);
      file.write(std::string((size_t)range.length, '\0').data(), (std::streamsize)range.length);
    }
  }

  // Every block but those missing was found, and is written to a new file
  bool IntoNewFile(const std::vector<u32> &missing)
  {
    if (!data.Open(datafile) || !data.Close() || !target.Create(targetfile, FILESIZE))
      return false;

    for (u32 index = 0; index < BLOCKCOUNT; ++index)
    {
      if (std::find(missing.begin(), missing.end(), index) == missing.end())
        Place(sourceblocks[index], data, index * BLOCKSIZE, Length(index));
      Place(targetblocks[index], target, index * BLOCKSIZE, Length(index));
    }
    return true;
  }

  // Every block but those missing was found, and the rest are written back
  // where they belong
  bool InPlace(const std::vector<u32> &missing)
  {
    if (!data.Open(datafile) || !data.Close() || !data.OpenForUpdate())
      return false;

    for (u32 index = 0; index < BLOCKCOUNT; ++index)
    {
      const bool found = std::find(missing.begin(), missing.end(), index) == missing.end();
      Place(found ? sourceblocks[index] : targetblocks[index], data, index * BLOCKSIZE, Length(index));
    }
    return true;
  }

  // Rebuild, with the ranges damaged when there are any
  Result Rebuild(RegionRebuildOutcome &outcome, const std::vector<Par2ByteRange> &ranges = {})
  {
    std::vector<bool> found;
    for (const DataBlock &block : sourceblocks)
      found.push_back(block.IsSet());

    std::vector<DamagedFile> files;
    if (!ranges.empty())
    {
      files.resize(1);
      files[0].filesize = FILESIZE;
      files[0].ranges = ranges;
    }

    const RegionRebuildSettings settings = {processor, threads, memorylimit, observer, vbNone,
                                            hooks.cancelled, errorlog};
    return RebuildRegions(PlanDamagedRegions(BLOCKSIZE, found, files), BLOCKSIZE,
                          sourceblocks, targetblocks, recoveryblocks, settings, outcome);
  }

  ErrorCode Error(void) const
  {
    Par2Error error;
    return errorlog.First(&error) ? error.code : ecNone;
  }

  // Close a file and read back what it holds
  static std::vector<char> Contents(DiskFile &diskfile)
  {
    if (diskfile.IsOpen())
      diskfile.Close();

    std::ifstream file(diskfile.FileName(), std::ifstream::in | std::ifstream::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  }

  const std::string         datafile;
  const std::string         recoveryfile;
  const std::string         targetfile;
  std::vector<char>         original;
  Hooks                     hooks;

  // What a rebuild is given, with processors which follow the hooks unless
  // others are asked for
  std::function<std::unique_ptr<Processor>(const ProcessorConfig &)> processor;
  u32                       threads;
  size_t                    memorylimit;
  Par2Observer             *observer;

  ErrorLog                  errorlog;
  DiskFile                  data;
  DiskFile                  recovery;
  DiskFile                  target;
  std::vector<DataBlock>    sourceblocks;
  std::vector<DataBlock>    targetblocks;
  std::vector<DataBlock>    recoverydata;
  std::map<u32, DataBlock*> recoveryblocks;

private:
  static u64 Length(u32 index) {return std::min(BLOCKSIZE, FILESIZE - index * BLOCKSIZE);}

  static void Place(DataBlock &block, DiskFile &file, u64 offset, u64 length)
  {
    block.SetLocation(&file, offset);
    block.SetLength(length);
  }

  static void Write(const std::string &filename, const std::vector<char> &contents)
  {
    std::ofstream file(filename, std::ofstream::out | std::ofstream::binary);
    file.write(contents.data(), (std::streamsize)contents.size());
  }

  void Clean(void) const
  {
    for (const std::string &filename : {datafile, recoveryfile, targetfile})
      remove(filename.c_str());
  }
};


// The blocks found are copied to a new file and the others rebuilt there, the
// short last block among them, by one processor
int test1() {
  BlockSet set("regionrebuild_test1");
  RegionRebuildOutcome outcome;

  if (!set.IntoNewFile({1, 3}) || set.Rebuild(outcome) != eSuccess)
  {
    std::cerr << "test1: the file could not be rebuilt" << std::endl;
    return 1;
  }

  if (!set.target.IsOpen() || set.data.IsOpen() || set.recovery.IsOpen())
  {
    std::cerr << "test1: only the target file should have been left open" << std::endl;
    return 1;
  }

  if (BlockSet::Contents(set.target) != set.original)
  {
    std::cerr << "test1: the new file does not match the original" << std::endl;
    return 1;
  }

  if (!outcome.writing || outcome.byteswritten.size() != 1 || outcome.byteswritten[&set.target] != FILESIZE)
  {
    std::cerr << "test1: " << outcome.byteswritten[&set.target] << " bytes were counted as written" << std::endl;
    return 1;
  }

  if (set.hooks.built != 1)
  {
    std::cerr << "test1: " << set.hooks.built << " processors were built" << std::endl;
    return 1;
  }

  return 0;
}


// Three blocks damaged at offsets of their own are rebuilt in place from fewer
// recovery blocks, writing only the ranges, and each is read where it is intact
int test2() {
  const std::vector<Par2ByteRange> ranges = {{100, 200}, {1 * BLOCKSIZE + 200, 200}, {2 * BLOCKSIZE + 3000, 50}};

  BlockSet set("regionrebuild_test2");
  RegionRebuildOutcome outcome;

  set.Damage(ranges);
  if (!set.InPlace({0, 1, 2}) || set.Rebuild(outcome, ranges) != eSuccess)
  {
    std::cerr << "test2: the file could not be rebuilt in place" << std::endl;
    return 1;
  }

  if (BlockSet::Contents(set.data) != set.original)
  {
    std::cerr << "test2: the file does not match the original" << std::endl;
    return 1;
  }

  if (!outcome.writing || outcome.byteswritten.size() != 1 || outcome.byteswritten[&set.data] != 450)
  {
    std::cerr << "test2: " << outcome.byteswritten[&set.data] << " bytes were counted as written" << std::endl;
    return 1;
  }

  // The regions erase block 0, blocks 0 and 1, block 1, and block 2
  if (set.hooks.built != 4)
  {
    std::cerr << "test2: " << set.hooks.built << " processors were built" << std::endl;
    return 1;
  }

  return 0;
}


// Too few recovery blocks is a repair that is not possible, with nothing built
// or written
int test3() {
  BlockSet set("regionrebuild_test3");
  RegionRebuildOutcome outcome;

  if (!set.IntoNewFile({0, 1, 2}) || set.Rebuild(outcome) != eRepairNotPossible)
  {
    std::cerr << "test3: three missing blocks were rebuilt from two recovery blocks" << std::endl;
    return 1;
  }

  if (outcome.writing || !outcome.byteswritten.empty() || set.hooks.built != 0)
  {
    std::cerr << "test3: the rebuild started with too few recovery blocks" << std::endl;
    return 1;
  }

  if (BlockSet::Contents(set.target) != std::vector<char>((size_t)FILESIZE))
  {
    std::cerr << "test3: the new file was written to" << std::endl;
    return 1;
  }

  return 0;
}


// A file whose every block was found is only copied, which needs neither a
// processor nor a recovery block
int test4() {
  BlockSet set("regionrebuild_test4");
  RegionRebuildOutcome outcome;

  set.recoveryblocks.clear();
  if (!set.IntoNewFile({}) || set.Rebuild(outcome) != eSuccess)
  {
    std::cerr << "test4: the file could not be copied" << std::endl;
    return 1;
  }

  if (BlockSet::Contents(set.target) != set.original || outcome.byteswritten[&set.target] != FILESIZE)
  {
    std::cerr << "test4: the copy does not match the original" << std::endl;
    return 1;
  }

  if (set.hooks.built != 0)
  {
    std::cerr << "test4: a processor was built to copy blocks" << std::endl;
    return 1;
  }

  return 0;
}


// A cancel stops the rebuild between chunks, and one which arrives once the
// last chunk has been read leaves it complete
int test5() {
  {
    BlockSet set("regionrebuild_test5");
    RegionRebuildOutcome outcome;

    set.memorylimit = 1024;
    set.hooks.cancelafter = 1;
    if (!set.IntoNewFile({1}) || set.Rebuild(outcome) != eCancelled)
    {
      std::cerr << "test5: the rebuild was not cancelled" << std::endl;
      return 1;
    }

    if (!outcome.writing || !outcome.byteswritten.empty() || set.hooks.chunks != 1)
    {
      std::cerr << "test5: the rebuild stopped after " << set.hooks.chunks << " chunks" << std::endl;
      return 1;
    }

    if (set.Error() != ecNone)
    {
      std::cerr << "test5: the cancel was recorded as error " << set.Error() << std::endl;
      return 1;
    }
  }

  BlockSet set("regionrebuild_test5");
  RegionRebuildOutcome outcome;

  set.memorylimit = 1024;
  set.hooks.cancelafter = 4;
  if (!set.IntoNewFile({1}) || set.Rebuild(outcome) != eSuccess || set.hooks.chunks != 4)
  {
    std::cerr << "test5: a cancel in the last of " << set.hooks.chunks << " chunks stopped the rebuild" << std::endl;
    return 1;
  }

  if (BlockSet::Contents(set.target) != set.original || outcome.byteswritten[&set.target] != FILESIZE)
  {
    std::cerr << "test5: the new file does not match the original" << std::endl;
    return 1;
  }

  return 0;
}


// A processor which cannot be built or started fails before anything is
// written, and one which cannot give its output fails after
int test6() {
  struct Case
  {
    const char *name;
    bool        builds;
    bool        inits;
    Result      result;
    ErrorCode   error;
    bool        writing;
  };
  const Case cases[] = {
    {"builds nothing",    false, true,  eMemoryError, ecProcessorFailed, false},
    {"does not start",    true,  false, eMemoryError, ecOutOfMemory,     false},
    {"gives no output",   true,  true,  eFileIOError, ecProcessorFailed, true},
  };

  for (const Case &test : cases)
  {
    BlockSet set("regionrebuild_test6");
    RegionRebuildOutcome outcome;

    set.hooks.builds = test.builds;
    set.hooks.inits = test.inits;
    set.hooks.outputs = false;

    const Result result = set.IntoNewFile({1}) ? set.Rebuild(outcome) : eLogicError;
    if (result != test.result || set.Error() != test.error)
    {
      std::cerr << "test6: a processor which " << test.name << " returned " << result
                << " with error " << set.Error() << std::endl;
      return 1;
    }

    if (outcome.writing != test.writing || !outcome.byteswritten.empty())
    {
      std::cerr << "test6: a processor which " << test.name << " left the wrong outcome" << std::endl;
      return 1;
    }
  }

  return 0;
}


// Every processor is offered the blocks its region erases, and one which solves
// them itself is given no factors and has no matrix solved for it
int test7() {
  const std::vector<Par2ByteRange> ranges = {{100, 100}, {1 * BLOCKSIZE + 150, 100}, {2 * BLOCKSIZE + 3000, 100}};

  for (const bool solves : {false, true})
  {
    BlockSet set("regionrebuild_test7");
    RegionRebuildOutcome outcome;
    SolvingObserver solving;
    u32 offered = 0;

    set.observer = &solving;
    if (solves)
    {
      set.processor = [&offered](const ProcessorConfig &config)
      {
        return std::unique_ptr<Processor>(new SolvingProcessor(config.numthreads, offered));
      };
    }

    set.Damage(ranges);
    if (!set.InPlace({0, 1, 2}) || set.Rebuild(outcome, ranges) != eSuccess
        || BlockSet::Contents(set.data) != set.original)
    {
      std::cerr << "test7: the file could not be rebuilt by processors which "
                << (solves ? "solve" : "do not solve") << " their own erasures" << std::endl;
      return 1;
    }

    if (offered != (solves ? 4u : 0u))
    {
      std::cerr << "test7: four processors were offered " << offered << " erasures" << std::endl;
      return 1;
    }

    if ((solving.reports != 0) == solves)
    {
      std::cerr << "test7: " << solving.reports << " reports of solving a matrix, with processors which "
                << (solves ? "solve" : "do not solve") << " their own erasures" << std::endl;
      return 1;
    }
  }

  return 0;
}


// The threads are shared among the processors, one each when there are no more
// threads than regions and those left over by the bytes each rebuilds
// otherwise, and no more submissions are multiplied at once than there are
// threads
int test8() {
  const std::vector<Par2ByteRange> ranges = {{100, 100}, {1 * BLOCKSIZE + 150, 100}, {2 * BLOCKSIZE + 3000, 100}};

  struct Case
  {
    u32              threads;
    std::vector<u32> shares;
  };
  const Case cases[] = {
    {2, {1, 1, 1, 1}},
    {6, {1, 2, 1, 2}},
    {9, {2, 3, 2, 2}},
  };

  for (const Case &test : cases)
  {
    BlockSet set("regionrebuild_test8");
    RegionRebuildOutcome outcome;
    std::vector<u32> shares;
    std::atomic<u32> active(0), most(0);

    set.threads = test.threads;
    set.processor = [&](const ProcessorConfig &config)
    {
      shares.push_back(config.numthreads);
      return std::unique_ptr<Processor>(new OverlappingProcessor(active, most));
    };

    set.Damage(ranges);
    if (!set.InPlace({0, 1, 2}) || set.Rebuild(outcome, ranges) != eSuccess
        || BlockSet::Contents(set.data) != set.original)
    {
      std::cerr << "test8: the file could not be rebuilt with " << test.threads << " threads" << std::endl;
      return 1;
    }

    if (shares != test.shares)
    {
      std::cerr << "test8: " << test.threads << " threads were shared as";
      for (u32 share : shares)
        std::cerr << " " << share;
      std::cerr << std::endl;
      return 1;
    }

    if (most > test.threads)
    {
      std::cerr << "test8: " << most << " submissions were multiplied at once with "
                << test.threads << " threads" << std::endl;
      return 1;
    }
  }

  return 0;
}


// The processors of every region together hold no more output than the memory
// limit allows
int test9() {
  const std::vector<Par2ByteRange> ranges = {{0, BLOCKSIZE / 2}, {1 * BLOCKSIZE + BLOCKSIZE / 2, BLOCKSIZE / 2}};

  BlockSet set("regionrebuild_test9");
  RegionRebuildOutcome outcome;

  set.memorylimit = BLOCKSIZE / 2;
  set.Damage(ranges);
  if (!set.InPlace({0, 1}) || set.Rebuild(outcome, ranges) != eSuccess
      || BlockSet::Contents(set.data) != set.original)
  {
    std::cerr << "test9: the file could not be rebuilt under a memory limit" << std::endl;
    return 1;
  }

  if (set.hooks.built != 2 || set.hooks.held > set.memorylimit)
  {
    std::cerr << "test9: " << set.hooks.built << " processors held " << set.hooks.held
              << " bytes of output, with a limit of " << set.memorylimit << std::endl;
    return 1;
  }

  return 0;
}


// A submission which fails stops the rebuild, whichever of its chunk's
// submissions it is and whether or not its future says so before it is waited
// for, and one still not finished when the input ends is not waited for
int test10() {
  const u32 submissions = 2 * 4;

  for (u32 run = 0; run < 2 * submissions; ++run)
  {
    const u32 failing = 1 + run % submissions;
    BlockSet set("regionrebuild_test10");
    RegionRebuildOutcome outcome;

    set.memorylimit = BLOCKSIZE / 2;
    set.hooks.failing = failing;
    set.hooks.deferred = run >= submissions;

    bool thrown = false;
    try
    {
      if (set.IntoNewFile({1}))
        set.Rebuild(outcome);
    }
    catch (const std::runtime_error &)
    {
      thrown = true;
    }

    if (!thrown || !outcome.writing || !outcome.byteswritten.empty())
    {
      std::cerr << "test10: submission " << failing << " of " << submissions
                << (set.hooks.deferred ? " failed in a deferred future" : " failed")
                << " and the rebuild carried on" << std::endl;
      return 1;
    }
  }

  BlockSet set("regionrebuild_test10");
  RegionRebuildOutcome outcome;

  set.hooks.unfinished = 3;
  if (!set.IntoNewFile({1}) || set.Rebuild(outcome) != eSuccess
      || BlockSet::Contents(set.target) != set.original)
  {
    std::cerr << "test10: submissions not finished when the input ended stopped the rebuild" << std::endl;
    return 1;
  }

  return 0;
}


// When a processor throws, what every processor was given lasts until they have
// been destroyed
int test11() {
  const std::vector<Par2ByteRange> ranges = {{2 * BLOCKSIZE + 100, 100}, {3 * BLOCKSIZE + 500, 100}};

  BlockSet set("regionrebuild_test11");
  RegionRebuildOutcome outcome;

  u32 built = 0;
  u32 lasted = 0;
  set.processor = [&](const ProcessorConfig &)
  {
    built++;
    return std::unique_ptr<Processor>(new BusyProcessor(lasted));
  };

  bool thrown = false;
  try
  {
    if (set.InPlace({2, 3}))
      set.Rebuild(outcome, ranges);
  }
  catch (const std::runtime_error &)
  {
    thrown = true;
  }

  if (!thrown || built != 2 || lasted != built)
  {
    std::cerr << "test11: what " << lasted << " of " << built
              << " processors were given lasted, and the rebuild "
              << (thrown ? "threw" : "did not throw") << std::endl;
    return 1;
  }

  return 0;
}


// Regions which erase the same blocks share one matrix, whether or not a
// processor between them solves its own, and the reference processors of every
// region share one multiply table
int test12() {
  // The regions erase block 0, block 1, and block 0 again
  const std::vector<Par2ByteRange> ranges = {{100, 100}, {500, 100}, {1 * BLOCKSIZE + 300, 100}};

  struct Case
  {
    const char        *name;
    std::vector<bool>  solves;    // By region, or empty for the reference processor
    u32                matrices;
    u32                offered;   // How many of those which solve their own were offered them
  };
  const Case cases[] = {
    {"the reference processor", {}, 2, 0},
    {"processors of which only the first does not", {false, true, true}, 1, 2},
  };

  for (const Case &test : cases)
  {
    BlockSet set("regionrebuild_test12");
    RegionRebuildOutcome outcome;
    SolvingObserver solving;
    u32 offered = 0;
    size_t region = 0;

    set.observer = &solving;
    set.processor = nullptr;
    if (!test.solves.empty())
    {
      set.processor = [&](const ProcessorConfig &config)
      {
        return test.solves[region++] ? std::unique_ptr<Processor>(new SolvingProcessor(config.numthreads, offered))
                                     : std::unique_ptr<Processor>(new HookedProcessor(config.numthreads, set.hooks));
      };
    }

    set.Damage(ranges);
    Result result = eLogicError;
    const u32 tables = TablesBuilt([&] {
      if (set.InPlace({0, 1}))
        result = set.Rebuild(outcome, ranges);
    });

    if (result != eSuccess || BlockSet::Contents(set.data) != set.original)
    {
      std::cerr << "test12: the file could not be rebuilt by " << test.name << std::endl;
      return 1;
    }

    if (solving.matrices != test.matrices || offered != test.offered || (test.solves.empty() && tables != 1))
    {
      std::cerr << "test12: " << test.name << " solved " << solving.matrices << " matrices, was offered "
                << offered << " erasures and built " << tables << " multiply tables" << std::endl;
      return 1;
    }
  }

  return 0;
}


// The recovery blocks a processor chooses must be as many as the blocks missing
// and among those loaded, which is found before anything is written, and one
// which chooses well needs neither a matrix nor a multiply table
int test13() {
  struct Case
  {
    std::vector<u16> chosen;
    const char      *message;   // The error, or null for none
  };
  const Case cases[] = {
    {{1}, 0},
    {{0, 1}, "The Reed Solomon matrix did not use one recovery block for each missing block"},
    {{RECOVERYCOUNT}, "The Reed Solomon matrix used a recovery block which was not loaded"},
  };

  for (const Case &test : cases)
  {
    BlockSet set("regionrebuild_test13");
    RegionRebuildOutcome outcome;
    SolvingObserver solving;

    set.observer = &solving;
    set.processor = [&test](const ProcessorConfig &)
    {
      return std::unique_ptr<Processor>(new ChoosingProcessor(test.chosen));
    };

    Result result = eMemoryError;
    const u32 tables = TablesBuilt([&] {
      if (set.IntoNewFile({1}))
        result = set.Rebuild(outcome);
    });

    Par2Error error;
    set.errorlog.First(&error);
    if (result != (test.message ? eLogicError : eSuccess) || error.code != (test.message ? ecInternalError : ecNone)
        || (test.message && error.message != test.message) || outcome.writing != !test.message)
    {
      std::cerr << "test13: a processor which chose " << test.chosen.size() << " recovery blocks returned "
                << result << ": " << error.message << std::endl;
      return 1;
    }

    if (solving.matrices != 0 || tables != 0)
    {
      std::cerr << "test13: " << solving.matrices << " matrices and " << tables
                << " multiply tables were built for a processor which needs neither" << std::endl;
      return 1;
    }
  }

  return 0;
}


// Recovery blocks which cannot rebuild the blocks missing, though there are
// enough of them, make a repair that is not possible, with nothing written
int test14() {
  BlockSet set("regionrebuild_test14");
  RegionRebuildOutcome outcome;

  // The logs of the constants of blocks 0 and 2 are 3 apart, and 3 * 21845 is
  // the order of the field
  set.recoveryblocks.erase(1);
  set.recoveryblocks[21845] = &set.recoverydata[1];

  const Result result = set.IntoNewFile({0, 2}) ? set.Rebuild(outcome) : eLogicError;
  if (result != eRepairNotPossible || set.Error() != ecRecoveryUnsolvable || outcome.writing)
  {
    std::cerr << "test14: a set which cannot be solved returned " << result << " with error " << set.Error()
              << (outcome.writing ? ", having started to write" : "") << std::endl;
    return 1;
  }

  return 0;
}


int main() {
  if (test1()) {
    std::cerr << "FAILED: test1" << std::endl;
    return 1;
  }
  if (test2()) {
    std::cerr << "FAILED: test2" << std::endl;
    return 1;
  }
  if (test3()) {
    std::cerr << "FAILED: test3" << std::endl;
    return 1;
  }
  if (test4()) {
    std::cerr << "FAILED: test4" << std::endl;
    return 1;
  }
  if (test5()) {
    std::cerr << "FAILED: test5" << std::endl;
    return 1;
  }
  if (test6()) {
    std::cerr << "FAILED: test6" << std::endl;
    return 1;
  }
  if (test7()) {
    std::cerr << "FAILED: test7" << std::endl;
    return 1;
  }
  if (test8()) {
    std::cerr << "FAILED: test8" << std::endl;
    return 1;
  }
  if (test9()) {
    std::cerr << "FAILED: test9" << std::endl;
    return 1;
  }
  if (test10()) {
    std::cerr << "FAILED: test10" << std::endl;
    return 1;
  }
  if (test11()) {
    std::cerr << "FAILED: test11" << std::endl;
    return 1;
  }
  if (test12()) {
    std::cerr << "FAILED: test12" << std::endl;
    return 1;
  }
  if (test13()) {
    std::cerr << "FAILED: test13" << std::endl;
    return 1;
  }
  if (test14()) {
    std::cerr << "FAILED: test14" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: regionrebuild_test complete." << std::endl;

  return 0;
}
