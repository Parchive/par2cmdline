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

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <par2/libpar2.h>
#include <par2/storage.h>

using namespace par2;

namespace
{

const size_t BLOCKSIZE = 4096;

typedef std::set<u64> Blocks;

// One file a MemoryStorage holds
struct Entry
{
  bool exists = false;
  std::string data;
  u32 holds = 0;
  u32 opens = 0;
  u32 creates = 0;
  std::atomic<u32> reads{0};
  std::mutex mutex;
  Blocks written;         // The blocks written in
};

// Holds the files put in it, in memory, and notes what it is asked. The
// operation named by failing gives reason, or throws when there is none.
class MemoryStorage : public Storage
{
public:
  bool Holds(const std::string &name) override
  {
    std::string reason;
    Fails("Holds", reason);
    auto entry = files.find(name);
    if (entry == files.end())
      return false;
    ++entry->second.holds;
    return true;
  }

  std::unique_ptr<StorageFile> Open(const std::string &name, std::string &reason) override;
  std::unique_ptr<StorageFile> Create(const std::string &name, u64 size, std::string &reason) override;

  bool Fails(const std::string &operation, std::string &reason) const
  {
    if (operation != failing)
      return false;
    if (failure.empty())
      throw std::runtime_error("the storage threw");
    reason = failure;
    return true;
  }

  std::map<std::string, Entry> files;
  std::string failing;
  std::string failure;
};

class MemoryFile : public StorageFile
{
public:
  MemoryFile(const MemoryStorage &storage, Entry &entry) : storage(storage), entry(entry) {}

  u64 Size() const override {return entry.data.size();}

  bool Read(u64 offset, void *buffer, size_t length, std::string &reason) override
  {
    ++entry.reads;
    if (storage.Fails("Read", reason))
      return false;
    memcpy(buffer, &entry.data.at((size_t)(offset + length - 1)) - (length - 1), length);
    return true;
  }

  bool Write(u64 offset, const void *buffer, size_t length, std::string &reason) override
  {
    if (storage.Fails("Write", reason))
      return false;
    memcpy(&entry.data.at((size_t)(offset + length - 1)) - (length - 1), buffer, length);

    std::lock_guard<std::mutex> lock(entry.mutex);
    for (u64 block = offset / BLOCKSIZE; block * BLOCKSIZE < offset + length; ++block)
      entry.written.insert(block);
    return true;
  }

private:
  const MemoryStorage &storage;
  Entry &entry;
};

std::unique_ptr<StorageFile> MemoryStorage::Open(const std::string &name, std::string &reason)
{
  Entry &entry = files.at(name);
  ++entry.opens;
  if (Fails("Open", reason) || !entry.exists)
    return nullptr;
  return std::unique_ptr<StorageFile>(new MemoryFile(*this, entry));
}

std::unique_ptr<StorageFile> MemoryStorage::Create(const std::string &name, u64 size, std::string &reason)
{
  Entry &entry = files.at(name);
  ++entry.creates;
  if (Fails("Create", reason))
    return nullptr;
  entry.exists = true;
  entry.data.assign((size_t)size, '\0');
  return std::unique_ptr<StorageFile>(new MemoryFile(*this, entry));
}

void WriteFile(const std::string &name, const std::string &content)
{
  std::ofstream file(name.c_str(), std::ofstream::out | std::ofstream::binary);
  file << content;
}

bool EndsWith(const std::string &text, const std::string &end)
{
  return text.size() >= end.size() && 0 == text.compare(text.size() - end.size(), end.size(), end);
}

// A set of data files, held in storage and not on disk, and a verifier for it
class TestSet
{
public:
  TestSet(const std::vector<size_t> &sizes, const u32 recovery, const u32 threads)
    : par2file("storage.par2"), extra("storage_extra.data"), storage(std::make_shared<MemoryStorage>())
  {
    disk = {par2file, "storage.vol0+" + std::to_string(recovery) + ".par2", extra};
    for (size_t i = 0; i < sizes.size(); ++i)
    {
      names.push_back("storage_" + std::to_string(i) + ".data");
      disk.push_back(names[i]);
      disk.push_back(names[i] + ".1");

      std::string content;
      for (size_t j = 0; j < sizes[i]; ++j)
        content.push_back((char)(j * (32 + i) + j / 256 + j / 4099 + i * 7));
      contents.push_back(content);
    }
    Clean();

    for (size_t i = 0; i < names.size(); ++i)
      WriteFile(names[i], contents[i]);

    Par2Creator creator("");
    creator.SetSourceFiles(names);
    creator.SetBlockSize(BLOCKSIZE);
    creator.SetRecoveryBlockCount(recovery);
    creator.SetRecoveryFileScheme(scUniform, 1);
    if (eSuccess != creator.Create("storage"))
      throw std::runtime_error("the set could not be created");

    for (size_t i = 0; i < names.size(); ++i)
    {
      std::remove(names[i].c_str());
      Put(i, contents[i]);
    }

    Backends backends;
    backends.storage = storage;
    verifier.reset(new Par2Verifier("", backends));
    verifier->SetThreadCounts(threads, threads);
  }

  ~TestSet() {Clean();}

  Entry &Stored(size_t i) {return storage->files[names[i]];}

  void Put(size_t i, const std::string &content)
  {
    Stored(i).exists = true;
    Stored(i).data = content;
  }

  void Lose(size_t i) {Stored(i).exists = false;}
  void Damage(size_t i, size_t offset) {Stored(i).data[offset] ^= 0x5a;}

  bool Untouched(void) const
  {
    for (const auto &file : storage->files)
      if (file.second.creates != 0 || !file.second.written.empty())
        return false;
    return true;
  }

  // Whether the last call failed with that code, naming that file
  bool Failed(ErrorCode code, size_t i, const std::string &reason) const
  {
    Par2Error error;
    return verifier->GetLastError(&error) && error.code == code && EndsWith(error.filename, names[i])
           && error.message.find(reason) != std::string::npos;
  }

  Par2VerifyResult Numbers(void) const
  {
    Par2VerifyResult numbers;
    verifier->GetVerifyResult(&numbers);
    return numbers;
  }

  const std::string par2file;
  const std::string extra;    // Somewhere to put an extra file
  std::vector<std::string> names;
  std::vector<std::string> contents;
  std::shared_ptr<MemoryStorage> storage;
  std::unique_ptr<Par2Verifier> verifier;

private:
  void Clean(void) const
  {
    for (const auto &name : disk)
      std::remove(name.c_str());
  }

  std::vector<std::string> disk;
};

#define CHECK(condition)                                                \
  do {                                                                  \
    if (!(condition)) {                                                 \
      std::cerr << "line " << __LINE__ << ": " << #condition << std::endl; \
      return 1;                                                         \
    }                                                                   \
  } while (0)

#define CHECK_RESULT(call, expected)                                    \
  do {                                                                  \
    const Result result = (call);                                       \
    if (result != (expected)) {                                         \
      std::cerr << "line " << __LINE__ << ": " << #call << " returned " << result << std::endl; \
      return 1;                                                         \
    }                                                                   \
  } while (0)

// The files the observer was told of during a scan
class Reports : public Par2Observer
{
public:
  void OnFileDone(Phase phase, const Par2FileResult &result) override
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (phase == phScanning)
      files.push_back(result);
  }

  std::mutex mutex;
  std::vector<Par2FileResult> files;
};

// Whole files verify through storage, and unread when their blocks are known
int test1(const u32 threads)
{
  TestSet set({5 * BLOCKSIZE + 100, 3 * BLOCKSIZE}, 2, threads);
  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK(set.verifier->SetKnownBlocks(set.names[0], std::vector<KnownBlock>(6, kbPresent)));

  Reports reports;
  set.verifier->SetObserver(&reports);
  CHECK_RESULT(set.verifier->Verify(), eSuccess);
  CHECK(set.Stored(0).reads == 0 && set.Stored(1).reads > 0);

  CHECK(reports.files.size() == 2);
  for (const auto &file : reports.files)
    CHECK(file.target && file.complete && EndsWith(file.localfilename, file.filename));
  for (size_t i = 0; i < 2; ++i)
    CHECK(set.Stored(i).holds == 1 && set.Stored(i).opens == 1);

  return 0;
}

// A stored file is found only by its own name in the storage, though a copy of
// it on disk supplies its blocks
int test2(const u32 threads)
{
  TestSet set({6 * BLOCKSIZE, 3 * BLOCKSIZE}, 1, threads);
  set.Damage(0, 2 * BLOCKSIZE + 17);
  set.Lose(1);
  WriteFile(set.names[1], set.contents[1]);

  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK_RESULT(set.verifier->Verify({"./" + set.names[1]}), eRepairNotPossible);
  CHECK(set.Numbers().damagedfilecount == 1 && set.Numbers().missingfilecount == 1);
  CHECK(set.Numbers().availableblockcount == 5);

  std::vector<bool> found;
  CHECK(set.verifier->GetFoundBlocks(set.names[0], &found));
  CHECK(found == std::vector<bool>({true, true, false, true, true, true}));

  WriteFile(set.extra, set.contents[1]);
  CHECK_RESULT(set.verifier->Verify({set.extra}), eRepairPossible);
  CHECK(set.Numbers().renamedfilecount == 0 && set.Numbers().missingfilecount == 1);
  CHECK(set.Numbers().availableblockcount == 8);

  return 0;
}

// Files fed one at a time are scanned through storage
int test3(const u32 threads)
{
  TestSet set({4 * BLOCKSIZE, 2 * BLOCKSIZE}, 2, threads);
  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);

  CHECK_RESULT(set.verifier->VerifyFile(set.names[0]), eRepairPossible);
  CHECK_RESULT(set.verifier->VerifyFile(set.names[1]), eSuccess);

  return 0;
}

// Data skipping and rename-only matching are refused before anything is read
int test4(const u32 threads)
{
  for (const bool skipping : {true, false})
  {
    TestSet set({4 * BLOCKSIZE}, 1, threads);
    set.verifier->SetDataSkipping(skipping);
    set.verifier->SetRenameOnly(!skipping);
    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);

    CHECK_RESULT(set.verifier->Verify(), eInvalidCommandLineArguments);
    CHECK(set.Failed(ecStorageUnsupported, 0, skipping ? "Data skipping" : "Rename-only"));
    if (skipping)
      CHECK_RESULT(set.verifier->VerifyFile(set.names[0]), eInvalidCommandLineArguments);
    CHECK(set.Stored(0).opens == 0);
  }

  return 0;
}

// What the storage fails to do is reported with its reason and the file's name
int test5(const u32 threads)
{
  const std::string reason = "the volume is offline";
  const struct
  {
    const char *operation;
    std::string failure;    // Empty to throw
    Result result;
    ErrorCode code;
  } cases[] = {
    {"Holds",  "",     eLogicError,     ecInternalError},
    {"Open",   reason, eRepairPossible, ecFileOpenFailed},
    {"Read",   reason, eFileIOError,    ecFileReadFailed},
    {"Read",   "",     eLogicError,     ecInternalError},
  };

  for (const auto &c : cases)
  {
    TestSet set({4 * BLOCKSIZE}, 4, threads);
    set.Damage(0, 0);
    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);

    set.storage->failing = c.operation;
    set.storage->failure = c.failure;
    CHECK_RESULT(set.verifier->Verify(), c.result);

    Par2Error error;
    CHECK(set.verifier->GetLastError(&error) && error.code == c.code);
    CHECK(c.failure.empty() || (set.Failed(c.code, 0, reason) && set.Failed(c.code, 0, set.names[0])));
  }

  return 0;
}

// A repair which would have to write a stored file is refused
int test6(const u32 threads)
{
  TestSet set({4 * BLOCKSIZE}, 1, threads);
  set.Damage(0, 0);
  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK_RESULT(set.verifier->Verify(), eRepairPossible);
  CHECK_RESULT(set.verifier->Repair(), eLogicError);
  CHECK(set.Failed(ecStorageUnsupported, 0, "Repairing") && set.Untouched());

  return 0;
}

} // namespace

int main()
{
  int (*const tests[])(u32) = {test1, test2, test3, test4, test5, test6};

  for (const u32 threads : {1u, 2u, 0u})
  {
    int number = 0;
    for (const auto test : tests)
    {
      ++number;
      if (test(threads))
      {
        std::cerr << "FAILED: test" << number << " at " << threads << " threads" << std::endl;
        return 1;
      }
    }
  }

  std::cout << "SUCCESS: storage_test complete." << std::endl;

  return 0;
}
