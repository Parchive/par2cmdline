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

#include <fstream>
#include <iostream>
#include <iterator>

#include "libpar2internal.h"
#include "regionrebuild.h"

using namespace par2;


static const u64 BLOCKSIZE = 4096;
static const u32 BLOCKCOUNT = 4;
static const u64 FILESIZE = 3 * BLOCKSIZE + 1000;
static const u32 RECOVERYCOUNT = 2;

// What a test asks of the processors a rebuild is given, and what became of them
struct Hooks
{
  u32                built = 0;
  bool               builds = true;     // Whether a processor is built at all
  bool               inits = true;      // Whether Init succeeds
  bool               outputs = true;    // Whether GetOutput succeeds
  u32                chunks = 0;        // How many chunks have ended
  u32                cancelafter = 0;   // Cancel at the end of this chunk
  std::atomic<bool>  cancelled{false};
};

// A reference processor which follows the hooks
class HookedProcessor : public Processor
{
public:
  HookedProcessor(u32 threads, Hooks &hooks) : rs(), inner(rs, threads), hooks(hooks) {}

  bool Init(size_t maxlength, u32 outputcount) override {return hooks.inits && inner.Init(maxlength, outputcount);}
  void SetChunkLength(size_t length) override {inner.SetChunkLength(length);}
  void ResetOutput(void) override {inner.ResetOutput();}
  void WaitForAdd(void) override {inner.WaitForAdd();}
  std::future<void> AddInput(const void *data, size_t length, u32 inputindex, const u16 *factors) override
  {
    return inner.AddInput(data, length, inputindex, factors);
  }
  void EndInput(void) override
  {
    inner.EndInput();
    if (++hooks.chunks == hooks.cancelafter)
      hooks.cancelled = true;
  }
  bool GetOutput(u32 index, void *out) override {return hooks.outputs && inner.GetOutput(index, out);}

private:
  ReedSolomon<Galois16> rs;
  ReferenceProcessor    inner;
  Hooks                &hooks;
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

  // Rebuild, with the ranges damaged when there are any, and with processors
  // which follow the hooks
  Result Rebuild(RegionRebuildOutcome &outcome, const std::vector<Par2ByteRange> &ranges = {},
                 size_t memorylimit = 1048576)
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

    const std::function<std::unique_ptr<Processor>(const ProcessorConfig &)> processor =
      [this](const ProcessorConfig &config)
      {
        hooks.built++;
        return std::unique_ptr<Processor>(hooks.builds ? new HookedProcessor(config.numthreads, hooks) : 0);
      };

    const RegionRebuildSettings settings = {processor, 2, memorylimit, 0, vbNone, hooks.cancelled, errorlog};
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

    set.hooks.cancelafter = 1;
    if (!set.IntoNewFile({1}) || set.Rebuild(outcome, {}, 1024) != eCancelled)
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

  set.hooks.cancelafter = 4;
  if (!set.IntoNewFile({1}) || set.Rebuild(outcome, {}, 1024) != eSuccess || set.hooks.chunks != 4)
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

  std::cout << "SUCCESS: regionrebuild_test complete." << std::endl;

  return 0;
}
