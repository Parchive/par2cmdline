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

// Uses the library as an application which supplies the backends left out of it

#include <fstream>
#include <functional>
#include <iostream>

#include "own_backends.h"

using namespace par2;

static const bool withoutprocessor = WITHOUT_PROCESSOR;
static const bool withouthasher = WITHOUT_HASHER;
static const bool withoutmd5 = WITHOUT_MD5;

static const std::string datafile = "embed.data";
static const std::string indexfile = "embed.par2";
static const std::string volumefile = "embed.vol0+4.par2";
static const u64 blocksize = 4096;
static const u32 blockcount = 40;

class DecliningProcessor : public OwnProcessor
{
public:
  bool OfferRecoveryExponents(u32, const u16 *, u32) override {return false;}
  bool OfferErasures(const std::vector<bool> &, std::vector<u16> &) override {return false;}
};

class RefusingHasher : public OwnHasher
{
public:
  bool Init(u64, size_t, bool) override {return false;}
};

// The backends the library was built without
static Backends Supplied(bool declines = false, bool refuses = false)
{
  Backends backends;
  if (withoutprocessor)
    backends.processor = [=](const ProcessorConfig &) {return std::unique_ptr<Processor>(declines ? new DecliningProcessor : new OwnProcessor);};
  if (withouthasher)
    backends.hasher = [=](const HasherConfig &) {return std::unique_ptr<Hasher>(refuses ? new RefusingHasher : new OwnHasher);};
  if (withoutmd5)
    backends.md5stream = [] {return std::unique_ptr<MD5Stream>(new ReferenceMD5Stream);};
  return backends;
}

static std::string Contents(const std::string &filename)
{
  std::ifstream file(filename, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

static void Write(const std::string &filename, const std::string &contents)
{
  std::ofstream(filename, std::ios::binary) << contents;
}

static std::string Original(void)
{
  std::string data;
  u32 value = 1;
  while (data.size() < blocksize * blockcount - 100)
  {
    value = value * 1103515245 + 12345;
    data.push_back((char)(value >> 16));
  }
  return data;
}

// The original with two of its blocks damaged
static std::string Damaged(void)
{
  std::string data = Original();
  data[blocksize * 3] ^= 1;
  data[blocksize * 7 + 5] ^= 1;
  return data;
}

struct Outcome
{
  Result    result;
  ErrorCode code;
};

static const Outcome success = {eSuccess, ecNone};
static const Outcome missing = {eLogicError, ecBackendMissing};

template<class Handle>
static Outcome OutcomeOf(const Handle &handle, Result result)
{
  Par2Error error;
  return {result, handle.GetLastError(&error) ? error.code : ecNone};
}

// Counts the files work starts on
class FileCounter : public Par2Observer
{
public:
  void OnFile(Phase, const std::string &) override {files++;}

  std::atomic<u32> files{0};
};

static Outcome Create(const Backends &backends, u32 recoveryblocks = 4, FileCounter *counter = 0)
{
  remove(indexfile.c_str());
  remove(volumefile.c_str());

  Par2Creator creator("", backends);
  creator.SetSourceFiles({datafile});
  creator.SetBlockSize(blocksize);
  creator.SetObserver(counter);
  creator.SetRecoveryBlockCount(recoveryblocks);
  creator.SetRecoveryFileScheme(scUniform, 1);
  const Result result = creator.Create(indexfile);
  return OutcomeOf(creator, result);
}

// Verify the data file, and repair it when that is possible
static Outcome Repair(const Backends &backends, bool inplace = false, u32 threads = 2)
{
  Par2Verifier verifier("", backends);
  verifier.SetThreadCounts(threads, 1);
  verifier.SetInPlaceRepair(inplace);

  Result result = verifier.AddPar2File(indexfile);
  if (result == eSuccess)
    result = verifier.Verify();
  if (result == eRepairPossible)
    result = verifier.Repair();
  return OutcomeOf(verifier, result);
}

static bool Expect(const std::string &what, const Outcome &outcome, const Outcome &wanted)
{
  if (outcome.result == wanted.result && outcome.code == wanted.code)
    return true;

  std::cerr << what << " returned " << outcome.result << " with error " << outcome.code
            << ", not " << wanted.result << " with " << wanted.code << std::endl;
  return false;
}

static bool ExpectNoSet(const std::string &what)
{
  if (!DiskFile::FileExists(indexfile) && !DiskFile::FileExists(volumefile))
    return true;

  std::cerr << what << " left PAR2 files behind" << std::endl;
  return false;
}

static bool ExpectStillDamaged(const std::string &what)
{
  if (Contents(datafile) == Damaged() && !DiskFile::FileExists(datafile + ".1"))
    return true;

  std::cerr << what << " changed the data file or left another behind" << std::endl;
  return false;
}

// A set is created, verified and repaired
static int test1(void)
{
  Write(datafile, Original());
  if (!Expect("create", Create(Supplied()), success))
    return 1;

  Write(datafile, Damaged());
  if (!Expect("repair", Repair(Supplied(), true), success))
    return 1;
  if (Contents(datafile) != Original())
  {
    std::cerr << "the repaired file is not the original" << std::endl;
    return 1;
  }

  return 0;
}

// Each backend left out of the library has to be supplied for what uses it
static int test2(void)
{
  struct Case
  {
    std::string                     name;
    bool                            leftout;
    std::function<void(Backends &)> takeaway;
    Outcome                         verified;  // What verifying an intact file comes to
  };
  const std::vector<Case> cases = {
    {"no processor", withoutprocessor, [](Backends &backends) {backends.processor = nullptr;}, success},
    {"no hasher", withouthasher, [](Backends &backends) {backends.hasher = nullptr;}, missing},
    {"no MD5 stream", withoutmd5, [](Backends &backends) {backends.md5stream = nullptr;}, missing},
    {"a hasher factory which builds nothing", withouthasher, [](Backends &backends) {
      backends.hasher = [](const HasherConfig &) {return std::unique_ptr<Hasher>();};}, missing},
    {"an MD5 stream factory which builds nothing", withoutmd5, [](Backends &backends) {
      backends.md5stream = [] {return std::unique_ptr<MD5Stream>();};}, missing},
  };

  int failed = 0;
  for (const Case &testcase : cases)
  {
    if (!testcase.leftout)
      continue;

    Backends backends = Supplied();
    testcase.takeaway(backends);

    Write(datafile, Original());
    std::string what = "create with " + testcase.name;
    FileCounter counter;
    if (!Expect(what, Create(backends, 4, &counter), missing) || !ExpectNoSet(what))
      failed = 1;
    if (counter.files != 0)
    {
      std::cerr << what << " read the file first" << std::endl;
      failed = 1;
    }

    if (!Expect("create", Create(Supplied()), success))
      return 1;

    if (!Expect("verify with " + testcase.name, Repair(backends, false, 1), testcase.verified))
      failed = 1;

    Write(datafile, Damaged());
    what = "repair with " + testcase.name;
    if (!Expect(what, Repair(backends), missing) || !ExpectStillDamaged(what))
      failed = 1;
  }

  // Every block of a file which gained a byte is still in it, to be copied
  Backends backends = Supplied();
  backends.processor = nullptr;
  Write(datafile, "x" + Original());
  if (!Expect("repair which only copies blocks", Repair(backends), success))
    failed = 1;
  remove((datafile + ".1").c_str());

  if (!Expect("create without recovery blocks", Create(backends, 0), success))
    failed = 1;

  return failed;
}

// There is no matrix to give a processor its factors from
static int test3(void)
{
  if (!withoutprocessor)
    return 0;

  Write(datafile, Original());
  std::string what = "create with a processor which declines";
  if (!Expect(what, Create(Supplied(true)), {eFileIOError, ecProcessorFailed}) || !ExpectNoSet(what)
      || !Expect("create", Create(Supplied()), success))
    return 1;

  Write(datafile, Damaged());
  what = "repair with a processor which declines";
  return Expect(what, Repair(Supplied(true)), {eRepairNotPossible, ecRecoveryUnsolvable}) && ExpectStillDamaged(what) ? 0 : 1;
}

// A hasher which refuses the file stops a create, and a repair does without it
static int test4(void)
{
  if (!withouthasher)
    return 0;

  Write(datafile, Original());
  std::string what = "create with a hasher which refuses the file";
  if (!Expect(what, Create(Supplied(false, true)), {eFileIOError, ecFileReadFailed}) || !ExpectNoSet(what)
      || !Expect("create", Create(Supplied()), success))
    return 1;

  Write(datafile, Damaged());
  what = "repair with a hasher which refuses the file";
  if (!Expect(what, Repair(Supplied(false, true), true), success))
    return 1;
  if (Contents(datafile) != Original())
  {
    std::cerr << what << " did not give back the original" << std::endl;
    return 1;
  }

  return 0;
}

int main()
{
  int failed = 0;

  const std::vector<int (*)(void)> tests = {test1, test2, test3, test4};
  for (size_t index=0; index<tests.size(); index++)
  {
    if (tests[index]())
    {
      std::cerr << "FAILED: test" << index + 1 << std::endl;
      failed = 1;
    }
  }

  remove(datafile.c_str());
  remove(indexfile.c_str());
  remove(volumefile.c_str());

  if (!failed)
    std::cout << "SUCCESS: embed_test complete." << std::endl;

  return failed;
}
