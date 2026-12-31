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


#include <iostream>
#include <fstream>
#include <iterator>

#include "libpar2internal.h"
#include "reference_hasher.h"
#include "reference_processor.h"

#include "failingnew.h"

using namespace par2;


static const size_t smallestlimit = 1048576;

static void WriteTestFile(const std::string &name, size_t size) {
  std::string data(size, 0);
  u32 value = (u32)size;
  for (char &byte : data) {
    value = value * 1664525u + 1013904223u;
    byte = (char)(value >> 24);
  }

  std::ofstream file(name, std::ofstream::out | std::ofstream::binary);
  file.write(data.data(), (std::streamsize)data.size());
}

// Read and delete the files of a set with one recovery file, which are empty
// where they were not created
static std::vector<std::string> TakeSet(const std::string &name, u32 recoveryblocks) {
  std::vector<std::string> contents;
  for (const std::string &filename : {name + ".par2", name + ".vol0+" + std::to_string(recoveryblocks) + ".par2"}) {
    {
      std::ifstream file(filename, std::ifstream::in | std::ifstream::binary);
      contents.push_back(std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()));
    }
    remove(filename.c_str());
  }
  return contents;
}

// Records the steps of the work in the order they first report
class PhaseRecorder : public Par2Observer
{
public:
  void OnProgress(Phase phase, u32) override
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (std::find(phases.begin(), phases.end(), phase) == phases.end())
      phases.push_back(phase);
  }

  std::vector<Phase> phases;

private:
  std::mutex mutex;
};

// Works its coefficients out from the exponents in the chunks it takes the
// offer in, and uses the factors it is given in the others
class OfferedProcessor : public Processor
{
public:
  OfferedProcessor(u32 numthreads, std::vector<bool> _takes, std::atomic<u32> *_mistakes)
    : rs(), inner(rs, numthreads), takes(_takes), mistakes(_mistakes) {}

  bool Init(size_t maxlength, u32 outputcount) override {return inner.Init(maxlength, outputcount);}
  void SetChunkLength(size_t length) override {inner.SetChunkLength(length);}
  void ResetOutput(void) override {inner.ResetOutput();}

  bool OfferRecoveryExponents(u32 inputcount, const u16 *exponents, u32 exponentcount) override
  {
    taken = takes[std::min(chunk++, takes.size() - 1)];

    if (taken && columns.empty()) {
      ReedSolomon<Galois16> solver;
      solver.SetInput(inputcount);
      for (u32 output = 0; output < exponentcount; ++output)
        solver.SetOutput(false, exponents[output]);
      solver.Compute(0, vbNone);

      columns.resize(inputcount);
      for (u32 input = 0; input < inputcount; ++input) {
        for (u32 output = 0; output < exponentcount; ++output)
          columns[input].push_back(solver.GetFactor(input, output));
      }
    }

    return taken;
  }

  void WaitForAdd(void) override {inner.WaitForAdd();}
  std::future<void> AddInput(const void *data, size_t length, u32 inputindex, const u16 *factors) override
  {
    if (taken != (factors == 0))
      ++*mistakes;
    return inner.AddInput(data, length, inputindex, taken ? columns[inputindex].data() : factors);
  }
  void EndInput(void) override {inner.EndInput();}
  bool GetOutput(u32 index, void *out) override {return inner.GetOutput(index, out);}

private:
  ReedSolomon<Galois16> rs;
  std::vector<std::vector<u16> > columns;
  ReferenceProcessor inner;
  std::vector<bool> takes;
  std::atomic<u32> *mistakes;
  size_t chunk = 0;
  bool taken = false;
};

// The matrix is built only for a processor which declines the exponents, and
// the set is the same whichever of them works the coefficients out
int test1() {
  const std::string datafile = "par2creator_test1.data";
  const u64 blocksize = 262144;
  const u32 recoveryblocks = 6;
  WriteTestFile(datafile, 5 * blocksize + 777);

  struct Case {
    const char        *name;
    std::vector<bool>  takes;   // By chunk, or empty for the built in processor
    std::vector<Phase> phases;
  };
  const std::vector<Case> cases = {
    {"the built in processor", {}, {phHashing, phConstructing, phProcessing}},
    {"a processor which declines", {false}, {phHashing, phConstructing, phProcessing}},
    {"a processor which takes the offer", {true}, {phHashing, phProcessing}},
    {"a processor which declines after the first chunk", {true, false}, {phHashing, phProcessing, phConstructing}},
    {"a processor which declines only the first chunk", {false, true}, {phHashing, phConstructing, phProcessing}},
  };

  int failed = 0;
  std::vector<std::string> expected;

  for (const Case &testcase : cases) {
    std::atomic<u32> mistakes(0);
    Backends backends;
    if (!testcase.takes.empty()) {
      backends.processor = [&](const ProcessorConfig &config) {
        return std::unique_ptr<Processor>(new OfferedProcessor(config.numthreads, testcase.takes, &mistakes));
      };
    }

    PhaseRecorder recorder;
    Par2Creator creator("", backends);
    creator.SetObserver(&recorder);
    creator.SetSourceFiles({datafile});
    creator.SetBlockSize(blocksize);
    creator.SetRecoveryBlockCount(recoveryblocks);
    creator.SetRecoveryFileScheme(scUniform, 1);
    creator.SetMemoryLimit(smallestlimit);

    const Result result = creator.Create("par2creator_test1");
    const std::vector<std::string> set = TakeSet("par2creator_test1", recoveryblocks);
    if (expected.empty())
      expected = set;

    recorder.phases.erase(std::remove(recorder.phases.begin(), recorder.phases.end(), phWriting), recorder.phases.end());

    if (result != eSuccess) {
      std::cerr << "creating with " << testcase.name << " returned " << result << std::endl;
      failed = 1;
    } else if (set != expected || set[1].size() < recoveryblocks * blocksize) {
      std::cerr << "creating with " << testcase.name << " wrote a different set" << std::endl;
      failed = 1;
    } else if (mistakes != 0) {
      std::cerr << testcase.name << " was given factors it had no use for, or none where it needed them" << std::endl;
      failed = 1;
    } else if (recorder.phases != testcase.phases) {
      std::cerr << "creating with " << testcase.name << " reported the phases";
      for (Phase phase : recorder.phases)
        std::cerr << " " << phase;
      std::cerr << std::endl;
      failed = 1;
    }
  }

  remove(datafile.c_str());

  return failed;
}

// Counts the blocks submitted to it, and once cancelling is set asks the
// create to stop at the first of them
class CountingHasher : public ReferenceHasher
{
public:
  CountingHasher(std::atomic<u32> *_submitted, Par2Creator *_cancelling)
    : submitted(_submitted), cancelling(_cancelling) {}

  void SubmitBlocks(const void *data, u32 count, size_t filelength) override
  {
    *submitted += count;
    if (cancelling)
      cancelling->Cancel();
    ReferenceHasher::SubmitBlocks(data, count, filelength);
  }

private:
  std::atomic<u32> *submitted;
  Par2Creator *cancelling;
};

// The blocks of a create are hashed by the hasher it is given whenever a block
// of each file hashed at once fits the memory limit, and the set is the same
// when they are not
int test2() {
  struct Case {
    const char *name;
    u64         blocksize;
    u32         recoveryblocks;
    size_t      memorylimit;
    u32         filethreads;
    bool        given;
  };
  const Case cases[] = {
    {"recovery data which fits the memory limit", 524288, 3, 16 * smallestlimit, 2, true},
    {"recovery data which does not fit", 524288, 3, smallestlimit, 2, true},
    {"no recovery data", 524288, 0, smallestlimit, 2, true},
    {"a block for one file at once", 1048576, 3, smallestlimit, 1, true},
    {"no room for a block of each of two files", 1048576, 3, smallestlimit, 2, false},
    {"no room for a block", 1048580, 3, smallestlimit, 1, false},
  };

  int failed = 0;

  for (const Case &testcase : cases) {
    const u64 blocksize = testcase.blocksize;
    const std::vector<size_t> sizes = {1, 16383, 16384, 16385, (size_t)blocksize, (size_t)(2 * blocksize + 777)};

    std::vector<std::string> files;
    u32 blocks = 0;
    for (size_t size : sizes) {
      files.push_back("par2creator_test2." + std::to_string(files.size()) + ".data");
      WriteTestFile(files.back(), size);
      blocks += (u32)((size + blocksize - 1) / blocksize);
    }

    std::vector<std::string> sets[2];
    std::atomic<u32> hashers(0);
    std::atomic<u32> submitted(0);

    for (int counted = 0; counted < 2; ++counted) {
      Backends backends;
      if (counted) {
        backends.hasher = [&](const HasherConfig &) {
          ++hashers;
          return std::unique_ptr<Hasher>(new CountingHasher(&submitted, 0));
        };
      }

      Par2Creator creator("", backends);
      creator.SetSourceFiles(files);
      creator.SetBlockSize(blocksize);
      creator.SetRecoveryBlockCount(testcase.recoveryblocks);
      if (testcase.recoveryblocks > 0)
        creator.SetRecoveryFileScheme(scUniform, 1);
      creator.SetMemoryLimit(counted ? testcase.memorylimit : 64 * smallestlimit);
      creator.SetThreadCounts(2, testcase.filethreads);

      const Result result = creator.Create("par2creator_test2");
      sets[counted] = TakeSet("par2creator_test2", testcase.recoveryblocks);
      if (result != eSuccess) {
        std::cerr << "creating with " << testcase.name << " returned " << result << std::endl;
        failed = 1;
      }
    }

    if (sets[0] != sets[1] || sets[1][0].empty()) {
      std::cerr << "creating with " << testcase.name << " wrote a different set" << std::endl;
      failed = 1;
    }

    if (hashers != (testcase.given ? files.size() : 0) || submitted != (testcase.given ? blocks : 0)) {
      std::cerr << "creating with " << testcase.name << " built " << hashers << " hashers for "
                << files.size() << " files, and gave them " << submitted << " of " << blocks << " blocks" << std::endl;
      failed = 1;
    }

    for (const std::string &file : files)
      remove(file.c_str());
  }

  return failed;
}

// A cancel stops the hashing between two blocks of a file, and a hasher which
// does not take the file on fails the create and is named as the cause, whether
// the file is hashed first or along with the recovery data. Either leaves
// nothing of the set.
int test3() {
  const std::string datafile = "par2creator_test3.data";
  const u64 blocksize = 524288;
  WriteTestFile(datafile, 4 * blocksize);

  class RefusingHasher : public ReferenceHasher
  {
  public:
    bool Init(u64, size_t, bool) override {return false;}
  };

  int failed = 0;

  for (int run = 0; run < 3; ++run) {
    const bool cancels = run == 0;
    std::atomic<u32> submitted(0);
    Par2Creator *cancelling = 0;
    Backends backends;
    backends.hasher = [&](const HasherConfig &) {
      return cancels ? std::unique_ptr<Hasher>(new CountingHasher(&submitted, cancelling))
                     : std::unique_ptr<Hasher>(new RefusingHasher);
    };

    Par2Creator creator("", backends);
    cancelling = &creator;
    creator.SetSourceFiles({datafile});
    creator.SetBlockSize(blocksize);
    creator.SetRecoveryBlockCount(3);
    creator.SetRecoveryFileScheme(scUniform, 1);
    if (run < 2)
      creator.SetMemoryLimit(smallestlimit);

    const Result result = creator.Create("par2creator_test3");
    const std::vector<std::string> set = TakeSet("par2creator_test3", 3);

    if (result != (cancels ? eCancelled : eFileIOError) || submitted != (cancels ? 1 : 0)) {
      std::cerr << "creating with a hasher which " << (cancels ? "cancels" : "refuses the file")
                << " returned " << result << " after " << submitted << " blocks" << std::endl;
      failed = 1;
    }

    Par2Error error;
    if (!cancels && (!creator.GetLastError(&error) || error.code != ecFileReadFailed
                     || error.message != "The hasher the application supplied could not take the file on")) {
      std::cerr << "creating with a hasher which refuses the file said: " << error.message << std::endl;
      failed = 1;
    }

    if (!set[0].empty() || !set[1].empty()) {
      std::cerr << "a create which stopped while hashing left some of the set" << std::endl;
      failed = 1;
    }
  }

  remove(datafile.c_str());

  return failed;
}

// Multiplies nothing, and takes or declines every offer
class IdleProcessor : public Processor
{
public:
  explicit IdleProcessor(bool _takes) : takes(_takes) {}

  bool Init(size_t, u32) override {return true;}
  void SetChunkLength(size_t length) override {chunklength = length;}
  void ResetOutput(void) override {}
  bool OfferRecoveryExponents(u32, const u16 *, u32) override {return takes;}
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
  const bool takes;
  size_t     chunklength = 0;
};

// The matrix is solved once however many chunks need it, and only the built in
// processor needs the multiply table
int test4() {
  const std::string datafile = "par2creator_test4.data";
  const u64 blocksize = 262144;
  const u32 recoveryblocks = 9;
  WriteTestFile(datafile, 5 * blocksize);

  class SolveCounter : public Par2Observer
  {
  public:
    void OnProgress(Phase phase, u32 thousandths) override
    {
      if (phase == phConstructing && thousandths == 1000)
        ++solved;
    }
    std::atomic<u32> solved{0};
  };

  struct Case {
    const char *name;
    bool        supplied;
    bool        takes;
    u32         matrices;
    u32         tables;
  };
  const Case cases[] = {
    {"the built in processor", false, false, 1, 1},
    {"a processor which declines", true, false, 1, 0},
    {"a processor which takes every offer", true, true, 0, 0},
  };

  int failed = 0;
  countedsize = sizeof(GaloisLongMultiplyTable<Galois16>);

  for (const Case &testcase : cases) {
    Backends backends;
    if (testcase.supplied) {
      backends.processor = [&](const ProcessorConfig &) {
        return std::unique_ptr<Processor>(new IdleProcessor(testcase.takes));
      };
    }

    countedallocations = 0;
    SolveCounter counter;
    Par2Creator creator("", backends);
    creator.SetObserver(&counter);
    creator.SetSourceFiles({datafile});
    creator.SetBlockSize(blocksize);
    creator.SetRecoveryBlockCount(recoveryblocks);
    creator.SetRecoveryFileScheme(scUniform, 1);
    creator.SetMemoryLimit(smallestlimit);

    const Result result = creator.Create("par2creator_test4");
    const u32 tables = countedallocations;
    TakeSet("par2creator_test4", recoveryblocks);

    if (result != eSuccess || counter.solved != testcase.matrices || tables != testcase.tables) {
      std::cerr << "creating with " << testcase.name << " returned " << result << ", having solved "
                << counter.solved << " matrices and built " << tables << " multiply tables" << std::endl;
      failed = 1;
    }
  }

  countedsize = 0;
  remove(datafile.c_str());

  return failed;
}

// What a create says of a processor which cannot allocate, or cannot return its
// output
int test5() {
  const std::string datafile = "par2creator_test5.data";
  WriteTestFile(datafile, 10000);

  class FailingProcessor : public IdleProcessor
  {
  public:
    explicit FailingProcessor(bool _allocates) : IdleProcessor(true), allocates(_allocates) {}
    bool Init(size_t, u32) override {return allocates;}
    bool GetOutput(u32, void *) override {return false;}

  private:
    const bool allocates;
  };

  int failed = 0;

  for (bool allocates : {false, true}) {
    Backends backends;
    backends.processor = [&](const ProcessorConfig &) {
      return std::unique_ptr<Processor>(new FailingProcessor(allocates));
    };

    Par2Creator creator("", backends);
    creator.SetSourceFiles({datafile});
    creator.SetBlockSize(4096);
    creator.SetRecoveryBlockCount(2);
    creator.SetRecoveryFileScheme(scUniform, 1);

    const Result result = creator.Create("par2creator_test5");
    TakeSet("par2creator_test5", 2);

    Par2Error error;
    if (result != (allocates ? eFileIOError : eMemoryError) || !creator.GetLastError(&error)
        || error.code != (allocates ? ecProcessorFailed : ecOutOfMemory)
        || error.message != (allocates ? "The processor could not return the recovery data"
                                       : "The processor could not allocate its buffers")) {
      std::cerr << "creating with a processor which cannot " << (allocates ? "return its output" : "allocate")
                << " returned " << result << ": " << error.message << std::endl;
      failed = 1;
    }
  }

  remove(datafile.c_str());

  return failed;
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

  std::cout << "SUCCESS: par2creator_test complete." << std::endl;

  return 0;
}
